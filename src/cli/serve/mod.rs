// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! `wavo serve`: OpenAI's transcription API over HTTP, on `std::net` with a thread per
//! connection. The models given on the command line stay loaded, the first one answering model
//! names wavo doesn't know (OpenAI's `whisper-1`); another downloaded model loads on first use,
//! one at a time. Requests share each model, and their calls take turns on the GPU. `POST /asr`,
//! `POST /detect-language` and `GET /status` answer as whisper-asr-webservice does, for Bazarr's
//! subtitles. `response_format=diarized_json` or `diarize=true` tells who speaks with the
//! diarization model (or native speakers on MOSS), given on the command line or loaded from the
//! cache on first use. With `--unload-after`, a model idle that long is freed, and its next
//! request loads it again from the cache. Every model runs on the device `--backend` and `--device`
//! chose at start unless the host opts into GPU reservations.
//! On Linux, set `WAVO_GPU_RESERVATION_DIR` to a cgroup v2 directory to use the integrated GPU
//! while any child is populated and for 60s afterward. An explicit GPU selection takes precedence.
//! To leave launcher-only sessions idle, set `WAVO_GPU_RESERVATION_IGNORE` to a colon-separated
//! list of exact executable basenames. Each process in the session is checked independently.
//! `--hotwords`, `--clean` and `--vad` set defaults for requests that omit
//! `hotwords`, `clean` or `vad`; `window_ms` (or `segment` in seconds; `0` for one pass) overrides
//! the window length. `POST /asr` also accepts `output=verbose_json|diarized_json` and query
//! params `model`, `hotwords`, `clean`, `vad`, `diarize`, `window_ms` and `segment`.
//! `WAVO_BATCH_SHORT` lets short requests that queue behind a running one run as one batch;
//! without it they run one at a time.

mod align;
mod batch;
mod options;
mod recovery;
mod reply;
mod reservation;
mod route;
mod slots;
mod speaker_context;
mod transcribe;
mod translate;
mod upload;

use std::any::Any;
use std::borrow::Cow;
use std::collections::HashSet;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::ops::ControlFlow;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use wavo::Backend;
use wavo::hub::{self, Hub};

use self::batch::{SHORT_BATCH, ShortBatcher, batch_short};
use self::options::{Window, duration, extension};
use self::route::{is_speech_model, openai_models_json, translate_name, wavo_models_json};
use self::slots::{
  Extra, Given, Loaded, Slot, aligner_display_name, free_entry, load, load_diarizer,
  separator_display_name, validate_aligner_path, validate_separator_path,
};
use self::upload::{stream_audio_into, stream_form_audio};
use crate::http::{self, Fail, Head, Res, fail};
use crate::output::quote;
use crate::{Download, audio, lid, models};

const USAGE: &str = "usage: wavo serve [MODEL...] [--host ADDR] [--port PORT] [--api-key KEY] \
                     [--hotwords TERMS|@FILE] [--clean] [--vad] [--separator PATH] \
                     [--aligner PATH] [--translate-model MODEL] [--backend B] [--device D] \
                     [--unload-after DURATION] [-y]";
/// The form field of a request's hotwords.
pub const HOTWORDS_FIELD: &str = "hotwords";
/// The longest hotwords field, in bytes: thousands of terms.
const MAX_HOTWORDS: usize = 64 << 10;
/// The form field of a request's caller-supplied voice dictionary.
pub const SPEAKER_CONTEXT_FIELD: &str = "speaker_context";
/// Dedicated size bound for `speaker_context`, in bytes (1 MiB).
const MAX_SPEAKER_CONTEXT: usize = 1 << 20;

/// Connections served at once; as many more get 503, and past that they are dropped.
const MAX_CONNECTIONS: usize = 16;
/// Inference requests executed at once per GPU/model until GPU batching lands.
const MAX_CONCURRENCY: usize = 1;

/// The largest request body: some 4.5 hours of 16 kHz 16-bit WAV.
const MAX_BODY: usize = 512 << 20;
/// The longest audio, in seconds, whatever its compression.
const MAX_AUDIO: usize = 3 * 3600;
/// How long one read from or write to a client may wait, and the request head may take.
const TIMEOUT: Duration = Duration::from_secs(30);
/// How long a whole request may take to arrive: 512 MB at some 300 KB/s.
const MAX_UPLOAD: Duration = Duration::from_secs(1800);
/// How long a response may take to send: the `verbose_json` of 3 hours, some 10 MB, at 35 KB/s.
const MAX_SEND: Duration = Duration::from_secs(300);
/// The longest form field other than the file, such as `model`, in bytes.
const MAX_FIELD: usize = 256;
/// How long the part of a request nobody reads is drained after the response; also the timeout
/// for a request answered with 503.
const LINGER: Duration = Duration::from_secs(1);
const FORMATS: &[&str] = &["json", "text", "srt", "vtt", "verbose_json", "diarized_json"];
/// whisper-asr-webservice's `output` formats, and the `FORMATS` that render them: its JSON, the
/// result of Whisper's `transcribe`, has the text, segments and language as `verbose_json` does.
const ASR_FORMATS: &[(&str, &str)] = &[
  ("txt", "text"),
  ("srt", "srt"),
  ("vtt", "vtt"),
  ("json", "verbose_json"),
  ("verbose_json", "verbose_json"),
  ("diarized_json", "diarized_json"),
];
const JSON: &str = "application/json";
const TEXT: &str = "text/plain; charset=utf-8";

struct Server {
  /// The models given on the command line; the first is the default.
  models: Vec<Given>,
  /// The other models requests asked for; locked while one loads.
  extra: Mutex<Extra<Loaded>>,
  /// The diarization model, `None` until a request needs it and while freed.
  speakers: Slot<wavo::Diarizer>,
  /// The voice activity detector, loaded at start with `--vad` or on demand for `vad=true`.
  detector: Slot<wavo::Vad>,
  /// The speaker-embedding model for `--cluster-speakers`.
  clusterer: Slot<wavo::SpeakerEmbedder>,
  /// The translation model, loaded on demand for `POST /asr?task=translate`.
  translator: Arc<Slot<wavo::Translator>>,
  /// Model name or `.gguf` path for `translator`.
  translate_model: String,
  /// The soundtrack separator, loaded lazily on first `separate=true` request.
  separator: Slot<wavo::Separator>,
  /// Validated path to `--separator`, if configured.
  separator_path: Option<PathBuf>,
  /// The forced aligner, loaded lazily on first `POST /v1/audio/alignments` request.
  aligner: Slot<wavo::Aligner>,
  /// Validated path to `--aligner`, if configured.
  aligner_path: Option<PathBuf>,
  /// `--vad`: default VAD setting for requests without a `vad` field.
  vad_default: bool,
  /// `--cluster-speakers`: merge returning speaker IDs across scenes on diarized requests.
  cluster_default: bool,
  /// Where every model runs.
  backend: Backend,
  /// The first model's device, for `/health` also while it is freed.
  device: wavo::Device,
  /// `--hotwords`: those of a request without its own.
  hotwords: Vec<String>,
  /// `--clean`: for a request without a `clean` field.
  clean: bool,
  key: Option<String>,
  /// Open connections.
  open: AtomicUsize,
  /// Active transcription uploads/requests (capped so concurrent uploads cannot pile up huge
  /// staging buffers behind the single GPU and reset on client timeout).
  uploads: AtomicUsize,
  /// The short-clip batching of `WAVO_BATCH_SHORT`, always off unless asked for.
  batch: Arc<ShortBatcher>,
}

/// A successful response, and a note for the log.
struct Reply {
  content_type: &'static str,
  body: String,
  note: String,
}

/// What a rolling transcription was started with, to reject trailing form fields that would
/// change it.
#[derive(Debug, PartialEq, Eq)]
struct Used {
  model_name: String,
  language: Option<String>,
  /// The raw `hotwords` field, `None` when it wasn't sent.
  hotwords: Option<String>,
  parakeet_recovery: bool,
  window: Window,
  clean: bool,
  diarize: bool,
}

/// Returns the standard 404 response when a model is not present locally.
fn not_downloaded(name: &str) -> Fail {
  fail(404, format!("{name} is not downloaded; run: wavo pull {name}"))
}

/// Exit after a caught GPU loss so systemd's existing `Restart=on-failure` creates a fresh device.
pub(super) fn restart_after_device_loss(panic: &(dyn Any + Send)) {
  if is_device_lost_panic(panic) {
    eprintln!("fatal: GPU device was lost; exiting for service recovery");
    std::process::exit(1);
  }
}

fn is_device_lost_panic(panic: &(dyn Any + Send)) -> bool {
  panic
    .downcast_ref::<String>()
    .map(String::as_str)
    .or_else(|| panic.downcast_ref::<&'static str>().copied())
    .is_some_and(|message| message.contains("Parent device is lost"))
}

#[cfg(test)]
#[test]
fn identifies_lost_wgpu_device_panic() {
  let lost = std::panic::catch_unwind(|| {
    panic!("Error in Device::poll: Validation Error: Parent device is lost")
  })
  .unwrap_err();
  assert!(is_device_lost_panic(&*lost));

  let ordinary = std::panic::catch_unwind(|| panic!("transcription failed")).unwrap_err();
  assert!(!is_device_lost_panic(&*ordinary));
}

pub fn serve(args: &[&str]) -> Result<()> {
  wavo::cli_user_initiated_qos();
  wavo::_set_background_gpu_priority(true);
  let (mut host, mut port, mut key, mut download) = ("127.0.0.1", 8000, None, Download::Ask);
  let (mut on, mut gpu, mut unload) = (Backend::Auto, None, None);
  let (mut given, mut hotwords, mut vad, mut cluster_speakers, mut clean) =
    (Vec::new(), Vec::new(), false, false, false);
  let mut translate_model = models::DEFAULT_TRANSLATOR.to_string();
  let mut separator_path: Option<PathBuf> = None;
  let mut aligner_path: Option<PathBuf> = None;

  let mut args = args.iter().copied();
  while let Some(arg) = args.next() {
    match arg {
      crate::HOTWORDS => crate::hotwords(args.next().as_ref(), &mut hotwords)?,
      "--separator" => {
        let p = args.next().context("--separator takes a path to a dbs_tiger .gguf file")?;
        if p.is_empty() {
          bail!("--separator takes a path to a dbs_tiger .gguf file");
        }
        separator_path = Some(PathBuf::from(p));
      }
      "--aligner" => {
        let p =
          args.next().context("--aligner takes a path to a qwen3_forced_aligner .gguf file")?;
        if p.is_empty() {
          bail!("--aligner takes a path to a qwen3_forced_aligner .gguf file");
        }
        aligner_path = Some(PathBuf::from(p));
      }
      "--translate-model" => {
        translate_model =
          args.next().context("--translate-model takes a model name or .gguf path")?.to_string();
      }
      "--host" => host = args.next().context("--host takes an address, such as 0.0.0.0")?,
      "--port" => port = args.next().and_then(|p| p.parse().ok()).context("--port takes a port")?,
      "--api-key" => key = Some(args.next().context("--api-key takes a key")?.to_string()),
      "--backend" => on = crate::backend(args.next().as_ref())?,
      "--device" => gpu = Some(crate::device(args.next().as_ref())?),
      "--unload-after" => {
        let after = args.next().and_then(duration);
        unload = Some(after.context("--unload-after takes a duration such as 30s, 10m or 1h")?);
      }
      "-y" | "--yes" => download = Download::Yes,
      "--vad" => vad = true,
      "--cluster-speakers" => cluster_speakers = true,
      "--clean" => clean = true,
      _ if arg.starts_with('-') => bail!("unknown option {arg}\n{USAGE}"),
      _ => given.push(arg),
    }
  }

  if let Some(path) = separator_path.as_deref() {
    validate_separator_path(path)?;
  }
  if let Some(path) = aligner_path.as_deref() {
    validate_aligner_path(path)?;
  }

  // A link not downloaded yet is read from the Hub when it may be downloaded.
  let hub = Hub::new();
  let read = download == Download::Yes || download == Download::Ask && crate::interactive();
  let mut names = Vec::new();
  for arg in given {
    names.push(crate::named(arg, read.then_some(&hub))?);
  }

  // The diarization model given loads with the others, for `diarized_json`.
  let mut diarize = false;
  for (m, _) in &names {
    match m._role() {
      models::ModelRole::Speech => {}
      models::ModelRole::Diarization => diarize = true,
      models::ModelRole::Vad => {
        bail!("{} is a voice activity detector, used by --vad: wavo serve --vad", m.name);
      }
      models::ModelRole::SpeakerEmbedding => bail!(
        "{} is a speaker embedding model, used by --cluster-speakers: wavo serve --cluster-speakers",
        m.name
      ),
      models::ModelRole::Translation => {
        bail!("{} is a text translation model: pass it with --translate-model {}", m.name, m.name);
      }
      models::ModelRole::Separation => {
        bail!("{} is a soundtrack separation model, used by wavo run --separate", m.name);
      }
    }
  }
  names.retain(|(m, _)| is_speech_model(m));
  let on = crate::target(on, gpu)?;
  let mut reservation = reservation::Reservation::configured(on)?;
  let on = reservation.as_mut().map_or(on, reservation::Reservation::target);
  let key = key.or_else(|| std::env::var("WAVO_API_KEY").ok()).filter(|k| !k.is_empty());
  if names.is_empty() {
    names.push((hub::lookup(models::DEFAULT)?, models::DEFAULT.into()));
  }

  let mut seen = HashSet::new();
  names.retain(|(m, _)| seen.insert(m.name));
  // Before the models load: a port in use fails at once.
  let listener =
    TcpListener::bind((host, port)).with_context(|| format!("listening on {host}:{port}"))?;
  // By the key `named` gave: a link's custom model at the commit read, without reading it again.
  let hub = crate::hub_for(on);
  let paths = names.iter().map(|(m, key)| crate::model_file(&hub, m, key, download));
  let paths = paths.collect::<Result<Vec<_>>>()?;
  // As a request's name finds them: without symlinks the cache doesn't know the hash of a file
  // read from the Hub.
  let infos = names.iter().map(|(m, key)| hub.lookup(key).unwrap_or(m));
  let models = infos.zip(&paths).map(|(m, path)| load(m, path, on));
  let models = models.collect::<Result<Vec<_>>>()?;
  let speakers = match diarize {
    true => Some(Arc::new(load_diarizer(
      &crate::model_path(crate::DIARIZER, download, Backend::Gpu)?,
      on,
    )?)),
    false => None,
  };
  let detector = match vad {
    true => Some(Arc::new(crate::load_vad(
      &crate::model_path(crate::DETECTOR, download, Backend::Gpu)?,
      on,
    )?)),
    false => None,
  };
  let clusterer = match cluster_speakers {
    true => Some(Arc::new(crate::load_clusterer(
      &crate::model_path(crate::CLUSTERER, download, Backend::Gpu)?,
      on,
    )?)),
    false => None,
  };
  let device = models[0].model.device().clone();
  if let Some(warning) = device.warning() {
    eprintln!("warning: {warning}");
  }

  let addr = listener.local_addr()?;
  if !addr.ip().is_loopback() && key.is_none() {
    eprintln!("warning: no --api-key: anyone who reaches {addr} can use it");
  }

  let mut names: Vec<&str> = models.iter().map(|m| m.info.name).collect();
  if speakers.is_some() {
    names.push(crate::DIARIZER);
  }
  if detector.is_some() {
    names.push(crate::DETECTOR);
  }
  if clusterer.is_some() {
    names.push(crate::CLUSTERER);
  }
  let sep_name: Cow<'static, str> = match separator_path.as_deref() {
    Some(path) => Cow::Owned(separator_display_name(path)),
    None => Cow::Borrowed("dbs-tiger"),
  };
  let sep_note =
    if separator_path.is_some() { format!(", separator {sep_name} (lazy)") } else { String::new() };
  let separator = Slot::new(sep_name, None);
  let aln_name: Cow<'static, str> = match aligner_path.as_deref() {
    Some(path) => Cow::Owned(aligner_display_name(path)),
    None => Cow::Borrowed("qwen3-forced-aligner"),
  };
  let aln_note =
    if aligner_path.is_some() { format!(", aligner {aln_name} (lazy)") } else { String::new() };
  let aligner = Slot::new(aln_name, None);
  eprintln!("{} on {device}{sep_note}{aln_note}\nlistening on http://{addr}", names.join(", "));

  let models = models.into_iter().zip(paths).map(|(m, path)| {
    let info = m.info;
    let langs = m.model.languages().to_vec();
    Given { info, path, langs, slot: Slot::new(info.name, Some(m)) }
  });
  let models = models.collect();
  let extra = Mutex::new(Extra { last: None, used: Vec::new() });
  let speakers = Slot::new(crate::DIARIZER, speakers);
  let detector = Slot::new(crate::DETECTOR, detector);
  let clusterer = Slot::new(crate::CLUSTERER, clusterer);
  let tr_name: Cow<'static, str> = match hub::lookup(&translate_model) {
    Ok(m) => Cow::Borrowed(m.name),
    Err(_) => Cow::Owned(translate_model.clone()),
  };
  let translator = Arc::new(Slot::new(tr_name, None));
  let open = AtomicUsize::new(0);
  let uploads = AtomicUsize::new(0);
  // Opt-in and internal until the batched kernels land: an environment variable keeps it out of
  // `wavo --help`.
  let batching = batch_short(std::env::var("WAVO_BATCH_SHORT").ok().as_deref());
  let batch = Arc::new(ShortBatcher::new(batching));
  let server = Server {
    models,
    extra,
    speakers,
    detector,
    clusterer,
    translator,
    translate_model,
    separator,
    separator_path,
    aligner,
    aligner_path,
    vad_default: vad,
    cluster_default: cluster_speakers,
    backend: on,
    device,
    hotwords,
    clean,
    key,
    open,
    uploads,
    batch,
  };

  if let Some(policy) = reservation {
    return policy.run(listener, server, unload);
  }
  server.serve_connections(unload, || Some(listener.accept().map(|(stream, _)| stream)));
  Ok(())
}

impl Server {
  fn free_idle(&self, after: Duration) {
    for g in &self.models {
      g.slot.free_idle(after);
    }

    let mut extra = self.extra.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(name) = extra.last.as_ref().map(|e| e.item.info.name) {
      free_entry(&mut extra.last, name, after);
    }
    drop(extra);
    self.speakers.free_idle(after);
    self.detector.free_idle(after);
    self.clusterer.free_idle(after);
    self.translator.free_idle(after);
    self.separator.free_idle(after);
    self.aligner.free_idle(after);
  }

  /// Closing admission joins the clients, including any streaming upload, before
  /// returning exclusive access to the server to the caller.
  fn serve_connections(
    &self,
    unload: Option<Duration>,
    mut next: impl FnMut() -> Option<io::Result<TcpStream>>,
  ) {
    std::thread::scope(|s| {
      let (_stop, stopped) = std::sync::mpsc::channel::<()>();
      if let Some(after) = unload {
        s.spawn(move || {
          while let Err(std::sync::mpsc::RecvTimeoutError::Timeout) =
            stopped.recv_timeout(Duration::from_secs(1))
          {
            self.free_idle(after);
          }
        });
      }
      while let Some(stream) = next() {
        let Ok(stream) = stream else {
          std::thread::sleep(Duration::from_millis(100)); // out of file handles: let some close
          continue;
        };
        let (open, conn) = (self.open.fetch_add(1, Ordering::Relaxed), Conn(&self.open));
        if open >= 2 * MAX_CONNECTIONS {
          continue;
        }

        let thread = std::thread::Builder::new();
        if let Err(e) = thread.spawn_scoped(s, move || self.connection(stream, open, conn)) {
          eprintln!("starting a thread: {e}");
        }
      }
    });
  }
}

/// A client's socket whose reads and writes wait up to `TIMEOUT` each and fail past `until`
/// (unless `unlimited` is set for a qualifying streaming upload), also when the client sends or
/// reads a byte at a time.
struct Timed<'a> {
  stream: &'a TcpStream,
  until: Instant,
  unlimited: Option<&'a AtomicBool>,
}

impl Timed<'_> {
  /// The time a read or write may wait.
  fn left(&self) -> io::Result<Option<Duration>> {
    if self.unlimited.is_some_and(|u| u.load(Ordering::Relaxed)) {
      return Ok(Some(TIMEOUT));
    }
    let left = self.until.saturating_duration_since(Instant::now()).min(TIMEOUT);
    if left.is_zero() { Err(io::ErrorKind::TimedOut.into()) } else { Ok(Some(left)) }
  }
}

impl Read for Timed<'_> {
  fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
    self.stream.set_read_timeout(self.left()?)?;
    let mut stream = self.stream;
    stream.read(buf)
  }
}

impl Write for Timed<'_> {
  fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
    self.stream.set_write_timeout(self.left()?)?;
    let mut stream = self.stream;
    stream.write(buf)
  }

  fn flush(&mut self) -> io::Result<()> {
    Ok(())
  }
}

/// An open connection, counted until dropped.
struct Conn<'a>(&'a AtomicUsize);

impl Drop for Conn<'_> {
  fn drop(&mut self) {
    self.0.fetch_sub(1, Ordering::Relaxed);
  }
}

/// Atomically takes one slot below `limit`, releasing it when the returned guard drops.
fn try_acquire_slot(counter: &AtomicUsize, limit: usize) -> Option<Conn<'_>> {
  counter.try_update(Ordering::AcqRel, Ordering::Acquire, |n| (n < limit).then_some(n + 1)).ok()?;
  Some(Conn(counter))
}

impl Server {
  /// Serves one request, with `open` others open (503 from `MAX_CONNECTIONS` on), and logs it:
  /// method, path, status, time and a note or the error. Then drains what the client still sends
  /// for a while, so that closing the socket doesn't reset the connection before the client
  /// reads the response.
  fn connection(&self, stream: TcpStream, open: usize, _conn: Conn) {
    let (t, busy) = (Instant::now(), open >= MAX_CONNECTIONS);
    let limit = if busy { LINGER } else { TIMEOUT };
    let unlimited = AtomicBool::new(false);
    // The head must come within `limit`, the body within `MAX_UPLOAD` (or per-I/O `TIMEOUT` once
    // a qualifying multichannel streaming upload lifts the total deadline).
    let mut r = BufReader::with_capacity(
      64 << 10,
      Timed { stream: &stream, until: t + limit, unlimited: Some(&unlimited) },
    );
    let (method, path, reply) = match http::head(&mut r) {
      Ok(None) => return,
      Ok(Some(head)) if busy => {
        let busy = format!("busy with {MAX_CONNECTIONS} requests; retry later");
        (head.method, head.path, Err(fail(503, busy)))
      }
      Ok(Some(head)) => {
        r.get_mut().until = t + MAX_UPLOAD;
        let mut w = Timed { stream: &stream, until: t + MAX_UPLOAD, unlimited: Some(&unlimited) };
        let route =
          AssertUnwindSafe(|| self.route_with_deadline(&head, &mut r, &mut w, Some(&unlimited)));
        let reply = catch_unwind(route).unwrap_or_else(|panic| {
          restart_after_device_loss(&*panic);
          Err(fail(500, "wavo panicked"))
        });
        (head.method, head.path, reply)
      }
      Err(e) => ("-".into(), "-".into(), Err(e)),
    };
    let (status, note) = match &reply {
      Ok(reply) => (200, reply.note.clone()),
      Err(e) => (e.status, e.message.clone()),
    };
    let until = Instant::now() + if busy { LINGER } else { MAX_SEND };
    let _ = send(Timed { stream: &stream, until, unlimited: None }, reply); // fails when the client is gone
    let sep = if note.is_empty() { "" } else { ": " };
    eprintln!("{method} {path} {status} {} ms{sep}{note}", t.elapsed().as_millis());
    let _ = stream.shutdown(Shutdown::Write);
    unlimited.store(false, Ordering::Relaxed);
    r.get_mut().until = Instant::now() + LINGER;
    let _ = io::copy(&mut r, &mut io::sink());
  }

  fn route_with_deadline(
    &self,
    head: &Head,
    r: &mut (impl BufRead + Send + Sync),
    w: &mut impl Write,
    unlimited: Option<&AtomicBool>,
  ) -> Res<Reply> {
    if head.path != "/health" && !authorized(self.key.as_deref(), head.header("authorization")) {
      return Err(fail(401, "a missing or wrong API key: send Authorization: Bearer KEY"));
    }

    match (head.method.as_str(), head.path.as_str()) {
      ("GET", "/health") => Ok(self.health()),
      ("GET", "/status") => Ok(status()),
      ("GET", "/models") => Ok(self.models()),
      ("GET", "/v1/models") => Ok(self.list()),
      ("POST", "/v1/audio/transcriptions") => self.transcribe_with_deadline(head, r, w, unlimited),
      ("POST", "/v1/audio/alignments") => self.align(head, r, w),
      ("POST", "/asr") => self.asr(head, r, w),
      ("POST", "/detect-language") => self.detect(head, r, w),
      ("POST", "/translate") => self.translate_http(head, r, w),
      (method, path) => Err(fail(404, format!("no such endpoint: {method} {path}"))),
    }
  }

  /// The GPU, the loaded models (not one still loading), any warning about the GPU, and the
  /// inference concurrency limit.
  fn health(&self) -> Reply {
    let device = &self.device;
    let given = self.models.iter().filter_map(|g| g.slot.loaded_name());
    let extra = self.extra.try_lock().map(|x| x.used.iter().filter_map(Weak::upgrade).collect());
    let extra: Vec<_> = extra.unwrap_or_default();
    let extra_names = extra.iter().map(|m| m.info.name);
    let speakers = self.speakers.loaded_name();
    let detector = self.detector.loaded_name();
    let clusterer = self.clusterer.loaded_name();
    let translator = self.translator.loaded_name();
    let separator_loaded = self.separator.loaded_name();
    let aligner_loaded = self.aligner.loaded_name();
    let names: Vec<&str> = given
      .chain(extra_names)
      .chain(speakers)
      .chain(detector)
      .chain(clusterer)
      .chain(translator)
      .chain(separator_loaded)
      .chain(aligner_loaded)
      .collect();
    let warning = device.warning();
    let separator = self.separator_path.is_some().then_some(self.separator.name.as_ref());
    let aligner = self.aligner_path.is_some().then_some(self.aligner.name.as_ref());
    health(&device.to_string(), &names, warning.as_deref(), separator, aligner)
  }

  /// The downloaded models in OpenAI's list format, the ones given on the command line first.
  fn list(&self) -> Reply {
    Reply { content_type: JSON, body: openai_models_json(&self.downloaded()), note: String::new() }
  }

  /// The downloaded models with wavo's static capability metadata, the ones given on the command
  /// line first, and the translation pipeline's model when it is available. Loads no models.
  fn models(&self) -> Reply {
    let default = self.models.first().map(|m| m.info.name);
    let available = Hub::new().resolve(&self.translate_model).is_ok();
    let translate = available.then_some(translate_name(&self.translator.name));
    Reply {
      content_type: JSON,
      body: wavo_models_json(&self.downloaded(), default, translate),
      note: String::new(),
    }
  }

  /// Admits one active transcription upload/request (1 running + 1 uploading/prefetching by
  /// default, or a full short batch + 1 when `WAVO_BATCH_SHORT` is enabled).
  fn acquire_upload(&self) -> Res<Conn<'_>> {
    let limit = if self.batch.enabled { SHORT_BATCH + 1 } else { MAX_CONCURRENCY + 1 };
    try_acquire_slot(&self.uploads, limit)
      .ok_or_else(|| fail(503, format!("busy with {limit} transcriptions; retry later")))
  }

  /// `POST /detect-language` of whisper-asr-webservice, as Bazarr calls it: the form field
  /// `audio_file`, and `encode=false` in the query for raw 16 kHz mono 16-bit PCM. The first
  /// model answers: multilingual Whisper from up to 5 windows spread over the audio, a model of
  /// one language with it. Parakeet v3 and ultra, which don't say their language, answer with the
  /// language of their text on up to 5 pieces spread over the audio, `und` when that text has no
  /// letters: on their languages it beats whisper-tiny's and whisper-base's detection at every
  /// length. Whisper, as in whisper-asr-webservice, names a language even for silence.
  fn detect(
    &self,
    head: &Head,
    r: &mut (impl BufRead + Send + Sync),
    w: &mut impl Write,
  ) -> Res<Reply> {
    let raw = http::query(&head.query, "encode") == Some("false");
    let by = self.given(0)?;
    let failed = |e: wavo::Error| fail(500, format!("detecting the language: {e}"));
    let mut fields = Vec::new();

    // A model of one language names it without the audio: read and drop the form.
    if by.model.languages().len() == 1 {
      let file = |_: Option<&str>, _: &mut http::FileReader<'_, '_, _>| -> Res<()> { Ok(()) };
      let audio = http::multipart_stream(r, w, head, MAX_BODY, "audio_file", &mut fields, file)?;
      if audio.is_none() {
        return Err(fail(400, "send the audio in the form field audio_file"));
      }
      let ranked = by.model.detect_language(&[]).map_err(failed)?;
      let top = ranked.first().map(|t| (t.code.as_str(), t.probability as f64));
      return Ok(detected(&by, top));
    }

    if models::family_meta(by.info.family).and_then(|f| f.arch) == Some(models::Arch::Whisper) {
      let (pcm, _) =
        stream_form_audio(r, w, head, "audio_file", raw, audio::ChannelMode::Mix, &mut fields)?;
      let ranked = by.model.detect_language(&pcm).map_err(failed)?;
      let top = ranked.first().map(|t| (t.code.as_str(), t.probability as f64));
      return Ok(detected(&by, top));
    }

    // A model that doesn't name its language: probe the text of 15 s windows, up to 5, stopping
    // once it is sure. Only the window being probed is kept; once done, `multipart_stream` drains
    // the rest of the upload without decoding it.
    let mut detector = Detector::new(&by);
    let audio = http::multipart_stream(
      r,
      w,
      head,
      MAX_BODY,
      "audio_file",
      &mut fields,
      |filename, reader| {
        stream_audio_into(reader, extension(filename), raw, audio::ChannelMode::Mix, &mut |s| {
          detector.push(s)
        })
        .map(|_| ())
      },
    )?;
    if audio.is_none() {
      return Err(fail(400, "send the audio in the form field audio_file"));
    }
    detector.finish()
  }
}

/// Streaming language detector for models without native `detect_language`: probes up to 5
/// consecutive 15 s windows, stopping early once language identification is confident.
struct Detector<'a> {
  model: &'a Loaded,
  window: Vec<f32>,
  text: String,
  found: Option<(String, f64)>,
  probes: usize,
  failure: Option<Fail>,
}

impl<'a> Detector<'a> {
  const PROBE_SAMPLES: usize = 15 * 16_000;
  const MAX_PROBES: usize = 5;

  fn new(model: &'a Loaded) -> Self {
    Self { model, window: Vec::new(), text: String::new(), found: None, probes: 0, failure: None }
  }

  fn push(&mut self, samples: &[f32]) -> ControlFlow<()> {
    if self.failure.is_some() || self.probes >= Self::MAX_PROBES {
      return ControlFlow::Break(());
    }
    self.window.extend_from_slice(samples);
    while self.window.len() >= Self::PROBE_SAMPLES && self.probes < Self::MAX_PROBES {
      if self.probe_window(Self::PROBE_SAMPLES).is_break() {
        return ControlFlow::Break(());
      }
    }
    if self.probes >= Self::MAX_PROBES { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
  }

  fn probe_window(&mut self, len: usize) -> ControlFlow<()> {
    let result = self.model.model.probe_language_window(&self.window[..len]);
    self.window.drain(..len);
    match result {
      Ok(t) => self.text.push_str(&t.text),
      Err(e) => {
        self.failure = Some(fail(500, format!("detecting the language: {e}")));
        return ControlFlow::Break(());
      }
    }
    self.text.push(' ');
    self.probes += 1;
    if let Some((code, c)) = lid::language(&self.text, self.model.model.languages()) {
      self.found = Some((code.to_string(), c));
      if c >= 0.90 && self.text.chars().filter(|ch| ch.is_alphabetic()).count() >= 40 {
        return ControlFlow::Break(());
      }
    }
    if self.probes >= Self::MAX_PROBES { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
  }

  fn finish(mut self) -> Res<Reply> {
    if self.probes == 0 && !self.window.is_empty() && self.failure.is_none() {
      let len = self.window.len();
      let _ = self.probe_window(len);
    }
    if let Some(e) = self.failure {
      return Err(e);
    }
    let top = self.found.as_ref().map(|(code, c)| (code.as_str(), *c));
    Ok(detected(self.model, top))
  }
}

/// The reply of `POST /detect-language` for the top language `top`, if any.
fn detected(by: &Loaded, top: Option<(&str, f64)>) -> Reply {
  let (code, confidence) = top.unwrap_or(("und", 0.0));
  let name = if code == "und" { String::new() } else { lid::name(code) };
  let body = format!(
    "{{\"detected_language\": {}, \"language_code\": {}, \"confidence\": {confidence:.3}}}\n",
    quote(&name),
    quote(code)
  );
  let note = format!("{}: {code} {confidence:.2}", by.info.name);
  Reply { content_type: JSON, body, note }
}

/// wavo's version, for Bazarr's Test Connection (whisper-asr-webservice's `GET /status`).
fn status() -> Reply {
  let body = format!("{{\"version\": \"wavo {}\"}}\n", env!("CARGO_PKG_VERSION"));
  Reply { content_type: JSON, body, note: String::new() }
}

/// Whether the `Authorization` header holds `key` as a Bearer token; without a key, any request
/// is. The comparison takes as long wherever the first difference is.
fn authorized(key: Option<&str>, header: Option<&str>) -> bool {
  let Some(key) = key else { return true };
  let token = header.and_then(|h| h.trim().split_once(' '));
  let token = token.filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"));
  let token = token.map_or("", |(_, token)| token.trim());
  let diff = token.bytes().zip(key.bytes()).fold(0, |acc, (a, b)| acc | (a ^ b));
  token.len() == key.len() && diff == 0
}

/// Formats the `GET /health` response.
fn health(
  device: &str,
  models: &[&str],
  warning: Option<&str>,
  separator: Option<&str>,
  aligner: Option<&str>,
) -> Reply {
  let names: Vec<String> = models.iter().copied().map(quote).collect();
  let warning = warning.map(quote).unwrap_or_default();
  let (device, names) = (quote(device), names.join(", "));
  let sep = separator.map(|s| format!(", \"separator\": {}", quote(s))).unwrap_or_default();
  let aln = aligner.map(|a| format!(", \"aligner\": {}", quote(a))).unwrap_or_default();
  let fields = format!("\"device\": {device}, \"models\": [{names}], \"warnings\": [{warning}]");
  let body = format!(
    "{{\"status\": \"ok\", {fields}, \"max_concurrency\": {MAX_CONCURRENCY}, \"streaming_multichannel\": true{sep}{aln}}}\n"
  );
  Reply { content_type: JSON, body, note: String::new() }
}

/// Writes `reply`, or the error in OpenAI's format: `{"error": {"message", "type"}}`.
fn send(mut w: impl Write, reply: Res<Reply>) -> io::Result<()> {
  let e = match reply {
    Ok(reply) => return http::respond(&mut w, 200, reply.content_type, reply.body.as_bytes()),
    Err(e) => e,
  };
  let kind = if e.status >= 500 { "server_error" } else { "invalid_request_error" };
  let message = quote(&e.message);
  let body = format!("{{\"error\": {{\"message\": {message}, \"type\": \"{kind}\"}}}}\n");
  http::respond(&mut w, e.status, JSON, body.as_bytes())
}

#[cfg(test)]
mod tests;
