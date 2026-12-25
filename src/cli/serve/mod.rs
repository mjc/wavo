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
//! chose at start. `--hotwords`, `--clean` and `--vad` set defaults for requests that omit
//! `hotwords`, `clean` or `vad`; `window_ms` (or `segment` in seconds; `0` for one pass) overrides
//! the window length. `POST /asr` also accepts `output=verbose_json|diarized_json` and query
//! params `model`, `hotwords`, `clean`, `vad`, `diarize`, `window_ms` and `segment`.
//! `WAVO_BATCH_SHORT` lets short requests that queue behind a running one run as one batch;
//! without it they run one at a time.

mod batch;
mod options;
mod reply;
mod route;
mod slots;
mod speaker_context;
mod transcribe;
mod translate;
mod upload;

use std::borrow::Cow;
use std::collections::HashSet;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::ops::ControlFlow;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use wavo::Backend;
use wavo::hub::{self, Hub};

use self::batch::{SHORT_BATCH, ShortBatcher, batch_short};
use self::options::{Window, duration, extension};
use self::route::{is_speech_model, openai_models_json, translate_name, wavo_models_json};
use self::slots::{
  Extra, Given, Loaded, Slot, free_entry, load, load_diarizer, separator_display_name,
  validate_separator_path,
};
use self::upload::{stream_audio_into, stream_form_audio};
use crate::http::{self, Fail, Head, Res, fail};
use crate::output::quote;
use crate::{Download, audio, lid, models};

const USAGE: &str = "usage: wavo serve [MODEL...] [--host ADDR] [--port PORT] [--api-key KEY] \
                     [--hotwords TERMS|@FILE] [--clean] [--vad] [--separator PATH] \
                     [--translate-model MODEL] [--backend B] [--device D] \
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
  /// The speaker-embedding model for `--cluster-speakers` (CPU only, zero GPU VRAM).
  clusterer: Slot<wavo::SpeakerEmbedder>,
  /// The translation model, loaded on demand for `POST /asr?task=translate`.
  translator: Arc<Slot<wavo::Translator>>,
  /// Model name or `.gguf` path for `translator`.
  translate_model: String,
  /// The soundtrack separator, loaded lazily on first `separate=true` request.
  separator: Slot<wavo::Separator>,
  /// Validated path to `--separator`, if configured.
  separator_path: Option<PathBuf>,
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
  window: Window,
  clean: bool,
  diarize: bool,
}

/// Returns the standard 404 response when a model is not present locally.
fn not_downloaded(name: &str) -> Fail {
  fail(404, format!("{name} is not downloaded; run: wavo pull {name}"))
}

pub fn serve(args: &[&str]) -> Result<()> {
  wavo::cli_user_initiated_qos();
  let (mut host, mut port, mut key, mut download) = ("127.0.0.1", 8000, None, Download::Ask);
  let (mut on, mut gpu, mut unload) = (Backend::Auto, None, None);
  let (mut given, mut hotwords, mut vad, mut cluster_speakers, mut clean) =
    (Vec::new(), Vec::new(), false, false, false);
  let mut translate_model = models::DEFAULT_TRANSLATOR.to_string();
  let mut separator_path: Option<PathBuf> = None;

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
    true => Some(Arc::new(crate::load_clusterer(&crate::model_path(
      crate::CLUSTERER,
      download,
      Backend::Cpu,
    )?)?)),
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
  eprintln!("{} on {device}{sep_note}\nlistening on http://{addr}", names.join(", "));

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

  std::thread::scope(|s| {
    if let Some(after) = unload {
      let server = &server;
      s.spawn(move || {
        loop {
          std::thread::sleep(Duration::from_secs(1));
          for g in &server.models {
            g.slot.free_idle(after);
          }

          let mut extra = server.extra.lock().unwrap_or_else(PoisonError::into_inner);
          if let Some(name) = extra.last.as_ref().map(|e| e.item.info.name) {
            free_entry(&mut extra.last, name, after);
          }
          drop(extra);
          server.speakers.free_idle(after);
          server.detector.free_idle(after);
          server.clusterer.free_idle(after);
          server.translator.free_idle(after);
          server.separator.free_idle(after);
        }
      });
    }

    for stream in listener.incoming() {
      let Ok(stream) = stream else {
        std::thread::sleep(Duration::from_millis(100)); // out of file handles: let some close
        continue;
      };
      let (open, conn) = (server.open.fetch_add(1, Ordering::Relaxed), Conn(&server.open));
      if open >= 2 * MAX_CONNECTIONS {
        continue;
      }

      let server = &server;
      let thread = std::thread::Builder::new();
      if let Err(e) = thread.spawn_scoped(s, move || server.connection(stream, open, conn)) {
        eprintln!("starting a thread: {e}");
      }
    }
  });
  Ok(())
}

/// A client's socket whose reads and writes wait up to `TIMEOUT` each and fail past `until`, also
/// when the client sends or reads a byte at a time.
struct Timed<'a> {
  stream: &'a TcpStream,
  until: Instant,
}

impl Timed<'_> {
  /// The time a read or write may wait.
  fn left(&self) -> io::Result<Option<Duration>> {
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
    // The head must come within `limit`, the body within `MAX_UPLOAD`.
    let mut r = BufReader::with_capacity(64 << 10, Timed { stream: &stream, until: t + limit });
    let (method, path, reply) = match http::head(&mut r) {
      Ok(None) => return,
      Ok(Some(head)) if busy => {
        let busy = format!("busy with {MAX_CONNECTIONS} requests; retry later");
        (head.method, head.path, Err(fail(503, busy)))
      }
      Ok(Some(head)) => {
        r.get_mut().until = t + MAX_UPLOAD;
        let mut w = Timed { stream: &stream, until: t + MAX_UPLOAD }; // for 100 Continue
        let route = AssertUnwindSafe(|| self.route(&head, &mut r, &mut w));
        let reply = catch_unwind(route).unwrap_or_else(|_| Err(fail(500, "wavo panicked")));
        (head.method, head.path, reply)
      }
      Err(e) => ("-".into(), "-".into(), Err(e)),
    };
    let (status, note) = match &reply {
      Ok(reply) => (200, reply.note.clone()),
      Err(e) => (e.status, e.message.clone()),
    };
    let until = Instant::now() + if busy { LINGER } else { MAX_SEND };
    let _ = send(Timed { stream: &stream, until }, reply); // fails when the client is gone
    let sep = if note.is_empty() { "" } else { ": " };
    eprintln!("{method} {path} {status} {} ms{sep}{note}", t.elapsed().as_millis());
    let _ = stream.shutdown(Shutdown::Write);
    r.get_mut().until = Instant::now() + LINGER;
    let _ = io::copy(&mut r, &mut io::sink());
  }

  fn route(
    &self,
    head: &Head,
    r: &mut (impl BufRead + Send + Sync),
    w: &mut impl Write,
  ) -> Res<Reply> {
    if head.path != "/health" && !authorized(self.key.as_deref(), head.header("authorization")) {
      return Err(fail(401, "a missing or wrong API key: send Authorization: Bearer KEY"));
    }

    match (head.method.as_str(), head.path.as_str()) {
      ("GET", "/health") => Ok(self.health()),
      ("GET", "/status") => Ok(status()),
      ("GET", "/models") => Ok(self.models()),
      ("GET", "/v1/models") => Ok(self.list()),
      ("POST", "/v1/audio/transcriptions") => self.transcribe(head, r, w),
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
    let names: Vec<&str> = given
      .chain(extra_names)
      .chain(speakers)
      .chain(detector)
      .chain(clusterer)
      .chain(translator)
      .chain(separator_loaded)
      .collect();
    let warning = device.warning();
    let separator = self.separator_path.is_some().then_some(self.separator.name.as_ref());
    health(&device.to_string(), &names, warning.as_deref(), separator)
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
fn health(device: &str, models: &[&str], warning: Option<&str>, separator: Option<&str>) -> Reply {
  let names: Vec<String> = models.iter().copied().map(quote).collect();
  let warning = warning.map(quote).unwrap_or_default();
  let (device, names) = (quote(device), names.join(", "));
  let sep = separator.map(|s| format!(", \"separator\": {}", quote(s))).unwrap_or_default();
  let fields = format!("\"device\": {device}, \"models\": [{names}], \"warnings\": [{warning}]");
  let body =
    format!("{{\"status\": \"ok\", {fields}, \"max_concurrency\": {MAX_CONCURRENCY}{sep}}}\n");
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
mod tests {
  use std::collections::VecDeque;
  use std::sync::mpsc;

  use wavo::hub::ModelInfo;

  use super::batch::*;
  use super::options::*;
  use super::route::*;
  use super::slots::*;
  use super::speaker_context::*;
  use super::transcribe::*;
  use super::translate::*;
  use super::upload::*;
  use super::*;
  use crate::output;

  #[test]
  fn model_names() {
    for name in ["", "whisper-1", "gpt-4o-transcribe", "gpt-4o-mini-transcribe", "Whisper-Tiny"] {
      assert_eq!(wanted(name), None, "{name}");
    }
    assert_eq!(wanted("gigaam-v3").unwrap().name, "gigaam-v3");
    assert_eq!(wanted("gigaam-v3-e2e-rnnt").unwrap().name, "gigaam-v3", "a full name");
    assert_eq!(wanted("whisper-tiny").unwrap().name, "whisper-tiny");
    assert_eq!(wanted("whisper-tin"), None, "no typo suggestions");
    assert_eq!(wanted("gigaam-vad"), None, "not a speech-to-text model");
    assert_eq!(wanted("index-translate-2b"), None, "not a speech-to-text model");
    assert_eq!(wanted("redimnet2-plus"), None, "not a speech-to-text model");
    assert!(!is_speech_model(hub::lookup("redimnet2-plus").unwrap()));
    assert!(!is_speech_model(hub::lookup("gigaam-vad").unwrap()));
    assert!(!is_speech_model(hub::lookup("index-translate-2b").unwrap()));
    assert!(
      hub::MODELS
        .iter()
        .filter(|m| m._role() == models::ModelRole::Separation)
        .all(|m| !is_speech_model(m))
    );
    assert!(is_speech_model(hub::lookup("moss-transcribe").unwrap()));
  }

  #[test]
  fn route_covers_explicit_language_missing_roles_and_diarize() {
    let whisper = hub::lookup("whisper-tiny").unwrap();
    let parakeet = hub::lookup("parakeet-v3").unwrap();
    let gigaam = hub::lookup("gigaam-v3").unwrap();
    let cohere = hub::lookup("cohere-v2").unwrap();
    let vad = hub::lookup("gigaam-vad").unwrap();
    let embed = hub::lookup("redimnet2-plus").unwrap();
    let translator = hub::lookup("index-translate-2b").unwrap();

    let empty: [String; 0] = [];
    let he_langs = vec!["en".to_string(), "he".to_string()];
    let given_whisper = [GivenModel { info: whisper, langs: &empty }];
    let given_cohere = [GivenModel { info: cohere, langs: &empty }];
    let given_finetune = [GivenModel { info: gigaam, langs: &he_langs }];
    let catalog: Vec<&'static ModelInfo> = hub::MODELS.iter().collect();

    // Explicit speech model: in `given` returns `Given`, otherwise `Model` with its request name.
    assert_eq!(
      route(&given_whisper, &[], &[], Some(whisper), "whisper-tiny", Some("en"), false),
      Route::Given { index: 0, info: whisper, check_language: true }
    );
    assert_eq!(
      route(&given_whisper, &[], &[], Some(gigaam), "gigaam-v3-e2e-rnnt", Some("ru"), false),
      Route::Model { info: gigaam, name: "gigaam-v3-e2e-rnnt", check_language: true }
    );
    // Explicit model incompatible with diarization returns `NeedsDiarize` (and `info()` is `None`).
    let needs_diarize =
      route(&given_whisper, &[], &[], Some(cohere), "cohere-v2", Some("en"), true);
    assert_eq!(needs_diarize, Route::NeedsDiarize(cohere));
    assert_eq!(needs_diarize.info(), None);

    // Non-speech roles are excluded both as explicit targets and from language candidate pools.
    for non_speech in [vad, embed, translator] {
      assert_eq!(
        route(
          &given_whisper,
          &[non_speech],
          &[non_speech],
          Some(non_speech),
          non_speech.name,
          None,
          false,
        ),
        Route::Given { index: 0, info: whisper, check_language: false }
      );
      assert_eq!(
        route(
          &[],
          &[non_speech],
          &[non_speech],
          Some(non_speech),
          non_speech.name,
          Some("en"),
          false
        ),
        Route::UnsupportedLanguage { code: "en" }
      );
    }

    // Default with no language selects `given[0]`, enforces diarization, and handles empty `given`.
    assert_eq!(
      route(&given_whisper, &[], &[], None, "", None, false),
      Route::Given { index: 0, info: whisper, check_language: false }
    );
    assert_eq!(
      route(&given_cohere, &[], &[], None, "whisper-1", None, true),
      Route::NeedsDiarize(cohere)
    );
    assert_eq!(route(&[], &[], &[], None, "", None, false), Route::NoModels);

    // Language routing: default/alias prefers `given`; `auto` picks lowest-WER downloaded model.
    assert_eq!(
      route(&given_whisper, &[parakeet], &catalog, None, "whisper-1", Some("en"), false),
      Route::Given { index: 0, info: whisper, check_language: true }
    );
    assert_eq!(
      route(&given_whisper, &[parakeet], &catalog, None, "auto", Some("en"), false),
      Route::Model { info: parakeet, name: parakeet.name, check_language: true }
    );
    // Fine-tune GGUF language cache allows routing without re-checking language.
    assert_eq!(
      route(&given_finetune, &[], &catalog, None, "", Some("he"), false),
      Route::Given { index: 0, info: gigaam, check_language: false }
    );

    // Diarization falls back to a compatible model, or reports `NeedsDiarize` when only an
    // incompatible model supports the language.
    assert_eq!(
      route(&given_cohere, &[whisper], &catalog, None, "", Some("en"), true),
      Route::Model { info: whisper, name: whisper.name, check_language: true }
    );
    assert_eq!(
      route(&given_cohere, &[], &catalog, None, "", Some("en"), true),
      Route::NeedsDiarize(cohere)
    );

    // Missing downloaded model suggests pulling from the catalog; unknown language is unsupported.
    let missing = route(&[], &[], &[parakeet, whisper], None, "auto", Some("en"), false);
    assert!(matches!(missing, Route::NotDownloaded { code: "en", .. }));
    assert_eq!(
      route(&given_whisper, &[parakeet], &[whisper], None, "", Some("zz"), false),
      Route::UnsupportedLanguage { code: "zz" }
    );
  }

  #[test]
  fn upload_state_transitions_and_late_fields() {
    let used = Used {
      model_name: "whisper-tiny".into(),
      language: Some("en".into()),
      hotwords: None,
      window: Window::Auto,
      clean: false,
      diarize: false,
    };
    let make_used = || Used {
      model_name: used.model_name.clone(),
      language: used.language.clone(),
      hotwords: used.hotwords.clone(),
      window: used.window,
      clean: used.clean,
      diarize: used.diarize,
    };

    // Buffering stays under cap, transitions atomically into Rolling once exceeded, preserves
    // chunk order without duplicating `pending`, and finishes with model + Used settings.
    let mut upload: Upload<&'static str, Vec<f32>> = Upload::buffering(Some(4));
    let mut started = 0usize;
    let cf = upload.push(
      &[1.0, 2.0, 3.0],
      || {
        started += 1;
        Ok(UploadStart::Stream {
          model: "m",
          stream: Vec::new(),
          used: make_used(),
          stream_context: None,
        })
      },
      |_, st, owned| {
        st.extend(owned);
        Ok(())
      },
      |_, st, chunk| {
        st.extend_from_slice(chunk);
        Ok(())
      },
    );
    assert!(cf.is_continue());
    assert_eq!(started, 0);
    assert!(
      matches!(upload, Upload::Buffering { ref pending, cap: Some(4), .. } if pending.len() == 3)
    );

    let cf = upload.push(
      &[4.0, 5.0],
      || {
        started += 1;
        Ok(UploadStart::Stream {
          model: "m",
          stream: Vec::new(),
          used: make_used(),
          stream_context: None,
        })
      },
      |_, st, owned| {
        st.extend(owned);
        Ok(())
      },
      |_, st, chunk| {
        st.extend_from_slice(chunk);
        Ok(())
      },
    );
    assert!(cf.is_continue());
    assert_eq!(started, 1);
    assert!(matches!(upload, Upload::Rolling { model: "m", .. }));

    let cf = upload.push(
      &[6.0],
      || unreachable!("already rolling"),
      |_, _, _| unreachable!("already rolling"),
      |_, st, chunk| {
        st.extend_from_slice(chunk);
        Ok(())
      },
    );
    assert!(cf.is_continue());
    let finished = upload
      .finish(|model, stream| {
        assert_eq!(*model, "m");
        assert_eq!(stream, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        Ok((wavo::Transcript::default(), vec![0], stream.len(), None))
      })
      .unwrap();
    match finished {
      FinishedUpload::Rolled(r) => {
        assert_eq!(r.model, "m");
        assert_eq!(r.total, 6);
        assert_eq!(r.used, used);
      }
      FinishedUpload::Buffered { .. } => panic!("expected rolled upload"),
    }

    // Start returning Buffer disables the cap and keeps accumulating into Buffered.
    let mut upload: Upload<&'static str, Vec<f32>> = Upload::buffering(Some(2));
    let _ = upload.push(
      &[1.0, 2.0, 3.0],
      || Ok(UploadStart::Buffer(None)),
      |_, _, _| unreachable!(),
      |_, _, _| unreachable!(),
    );
    assert!(matches!(upload, Upload::Buffering { cap: None, .. }));
    let _ = upload.push(
      &[4.0, 5.0],
      || unreachable!("cap cleared after Buffer decision"),
      |_, _, _| unreachable!(),
      |_, _, _| unreachable!(),
    );
    match upload.finish(|_, _| unreachable!("buffered upload never finishes a stream")).unwrap() {
      FinishedUpload::Buffered { pcm, stream_context, channel_selection } => {
        assert_eq!(pcm, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        assert!(stream_context.is_none());
        assert!(channel_selection.is_none());
      }
      FinishedUpload::Rolled(_) => panic!("expected buffered upload"),
    }

    // Failure during `push_owned` in Buffering->Rolling drops model and stream immediately.
    let model = Arc::new("m");
    let weak = Arc::downgrade(&model);
    let mut upload: Upload<Arc<&'static str>, Vec<f32>> = Upload::buffering(Some(1));
    let cf = upload.push(
      &[1.0, 2.0],
      || {
        Ok(UploadStart::Stream {
          model,
          stream: Vec::new(),
          used: make_used(),
          stream_context: None,
        })
      },
      |_, _, _| Err(fail(500, "owned push failed")),
      |_, _, _| unreachable!(),
    );
    assert!(cf.is_break());
    assert!(weak.upgrade().is_none(), "failed start must drop model immediately");
    assert!(matches!(upload, Upload::Failed(ref e) if e.status == 500));

    // Failure during Rolling transitions to Failed, drops model/stream, and skips finish_stream.
    let mut upload: Upload<&'static str, Vec<f32>> = Upload::buffering(Some(1));
    let _ = upload.push(
      &[1.0, 2.0],
      || {
        Ok(UploadStart::Stream {
          model: "m",
          stream: Vec::new(),
          used: make_used(),
          stream_context: None,
        })
      },
      |_, st, owned| {
        st.extend(owned);
        Ok(())
      },
      |_, st, chunk| {
        st.extend_from_slice(chunk);
        Ok(())
      },
    );
    let cf = upload.push(
      &[3.0],
      || unreachable!(),
      |_, _, _| unreachable!(),
      |_, _, _| Err(fail(500, "stream push failed")),
    );
    assert!(cf.is_break());
    assert!(matches!(upload, Upload::Failed(ref e) if e.status == 500));
    let cf = upload.push(
      &[4.0],
      || unreachable!("failed upload must ignore chunks"),
      |_, _, _| unreachable!(),
      |_, _, _| unreachable!(),
    );
    assert!(cf.is_break());
    let err = match upload.finish(|_, _| unreachable!("failed upload never finishes a stream")) {
      Ok(_) => panic!("expected upload error"),
      Err(e) => e,
    };
    assert_eq!((err.status, err.message), (500, "stream push failed".into()));

    // Start error and WholeFile finish cleanly without panics.
    let mut upload: Upload<&'static str, Vec<f32>> = Upload::buffering(Some(1));
    let cf = upload.push(
      &[1.0, 2.0],
      || Err(fail(400, "bad speaker_context")),
      |_, _, _| unreachable!(),
      |_, _, _| unreachable!(),
    );
    assert!(cf.is_break());
    let err = match upload.finish(|_, _| unreachable!()) {
      Ok(_) => panic!("expected start error"),
      Err(e) => e,
    };
    assert_eq!((err.status, err.message), (400, "bad speaker_context".into()));

    let whole: Upload<&'static str, Vec<f32>> = Upload::whole_file(vec![7.0, 8.0], None);
    match whole.finish(|_, _| unreachable!()).unwrap() {
      FinishedUpload::Buffered { pcm, stream_context, channel_selection } => {
        assert_eq!(pcm, vec![7.0, 8.0]);
        assert!(stream_context.is_none());
        assert!(channel_selection.is_none());
      }
      FinishedUpload::Rolled(_) => panic!("expected buffered upload from whole file"),
    }
    let sel = audio::ChannelSelection {
      mode: audio::ChannelMode::AutoCenter,
      selected_source: audio::SelectedSource::Mix,
      fallback_reason: Some(audio::FallbackReason::NoFrontCenter),
      layout: "[FL,FR]".into(),
      channel_count: 2,
      sample_rate: 16_000,
      fallback_windows: 0,
      fallback_spans: 0,
      whole_track_fallback: true,
    };
    let whole_sel: Upload<&'static str, Vec<f32>> =
      Upload::whole_file(vec![7.0], Some(sel.clone()));
    match whole_sel.finish(|_, _| unreachable!()).unwrap() {
      FinishedUpload::Buffered { pcm, channel_selection, .. } => {
        assert_eq!(pcm, vec![7.0]);
        assert_eq!(channel_selection, Some(sel));
      }
      FinishedUpload::Rolled(_) => panic!("expected buffered upload from whole file"),
    }

    // Early/late multipart fields: fields matching the stream succeed; late conflicting fields
    // fail.
    let whisper = hub::lookup("whisper-tiny").unwrap();
    let whisper_langs: Vec<String> = whisper.langs.iter().map(|&s| s.to_string()).collect();
    let early = TranscribeRequest::from_form_pre_file(
      &[("model".into(), b"whisper-tiny".to_vec()), ("language".into(), b"en".to_vec())],
      RequestDefaults::default(),
    )
    .unwrap();
    let mut early_with_late_match = TranscribeRequest::from_form(
      &[
        ("model".into(), b"whisper-tiny".to_vec()),
        ("language".into(), b"en".to_vec()),
        ("response_format".into(), b"text".to_vec()),
      ],
      RequestDefaults::default(),
      false,
      false,
    )
    .unwrap();
    assert_eq!(early.model, "whisper-tiny");
    assert_eq!(early_with_late_match.format, ResponseFormat::Text);
    let routed = route(
      &[GivenModel { info: whisper, langs: &[] }],
      &[],
      &[],
      Some(whisper),
      &early_with_late_match.model,
      early_with_late_match.language.as_deref(),
      false,
    );
    assert!(
      check_streamed_effective(
        &used,
        whisper,
        false,
        true,
        &whisper_langs,
        &early_with_late_match,
        routed.info()
      )
      .is_ok()
    );

    early_with_late_match.language = Some("fr".into());
    let err = check_streamed_effective(
      &used,
      whisper,
      false,
      true,
      &whisper_langs,
      &early_with_late_match,
      Some(whisper),
    )
    .unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("after the audio"));
  }

  #[test]
  #[ignore = "requires the cached redimnet2-plus model"]
  fn profiles_include_event_only_speakers() {
    let embedder = load_cached(crate::CLUSTERER, crate::load_clusterer).unwrap();
    let mut t = wavo::Transcript::default();
    let mut event = wavo::AcousticEvent::default();
    (event.speaker, event.label) = (Some(7), "laughter".into());
    t.events.push(event);

    let (_, profiles) = cluster_transcript(&mut t, &[], None, Some(&embedder), true).unwrap();
    let profiles = profiles.unwrap();
    assert_eq!(profiles.len(), 1);
    assert_eq!(Some(profiles[0].id), t.events[0].speaker);
    assert_eq!(profiles[0].speech_ms, 0);
    assert!(profiles[0].embedding.is_none());
  }

  #[test]
  fn upload_needs_full_audio_buffers_when_required() {
    let needs = |pairs: &[(&str, &str)], vad_default: bool| -> bool {
      let fields: Vec<(String, Vec<u8>)> =
        pairs.iter().map(|&(k, v)| (k.to_string(), v.as_bytes().to_vec())).collect();
      let req = TranscribeRequest::from_form_pre_file(
        &fields,
        RequestDefaults { vad: vad_default, clean: false },
      )
      .unwrap();
      upload_needs_full_audio(&req)
    };
    assert!(!needs(&[], false));
    // Native-speaker models stream with `--cluster-speakers`, `include_embeddings`, and
    // `speaker_context` via a bounded clean-span reservoir; `stream_start` still buffers
    // models without native speakers.
    assert!(!needs(&[("model", "moss-transcribe")], false));
    assert!(needs(&[], true));
    assert!(!needs(&[("vad", "false")], true));
    assert!(needs(&[("window_ms", "0")], false));
    assert!(needs(&[("window_ms", "4294967295")], false));
    assert!(needs(&[("channel", "center")], false));
    assert!(needs(&[("separate", "true")], false));
    assert!(!needs(&[("separate", "false")], false));
    assert!(!needs(&[("include_embeddings", "true")], false));
    assert!(!needs(&[("include_embeddings", "false")], false));
    assert!(!needs(&[("speaker_context", "{}")], false));
  }

  #[test]
  fn parse_speaker_context_validates_bootstrap_v1_and_errors() {
    let pin = output::clusterer_pin();
    let empty = parse_speaker_context("{}").unwrap();
    assert!(empty.voices.is_empty());
    empty.validate(pin.model, pin.revision).unwrap();

    let v1 = format!(
      "{{\"version\": 1, \"embedding_model\": {:?}, \"embedding_revision\": {:?}, \
       \"voices\": [{{\"id\": \"v1\", \"embedding\": [1.0, 0.0, 0.0]}}], \
       \"characters\": [{{\"id\": \"c1\", \"name\": \"Alice\", \"aliases\": [\"Al\"]}}, \
       {{\"id\": \"cG\", \"name\": \"Guest\"}}], \
       \"associations\": [{{\"voice_id\": \"v1\", \"character_id\": \"c1\", \"status\": \"confirmed\"}}]}}",
      pin.model, pin.revision
    );
    let dict = parse_speaker_context(&v1).unwrap();
    dict.validate(pin.model, pin.revision).unwrap();
    assert_eq!(dict.voices.len(), 1);
    assert_eq!(dict.characters.len(), 2);
    assert_eq!(dict.associations[0].status, wavo::AssociationStatus::Confirmed);

    for bad in [
      "not-json",
      "[]",
      "{\"version\": 2}",
      "{\"voices\": []}",
      "{\"version\": 1, \"voices\": \"nope\"}",
      "{\"version\": 1, \"voices\": [{\"id\": \"v1\", \"embedding\": [\"bad\"]}]}",
      "{\"version\": 1, \"associations\": [{\"voice_id\": \"v1\", \"character_id\": \"c1\", \"status\": \"bogus\"}]}",
    ] {
      assert!(parse_speaker_context(bad).is_err(), "expected error for {bad}");
    }

    let too_many_voices = format!(
      "{{\"version\": 1, \"voices\": [{}]}}",
      (0..=MAX_CONTEXT_VOICES)
        .map(|i| format!("{{\"id\": \"v{i}\", \"embedding\": [1.0, 0.0]}}"))
        .collect::<Vec<_>>()
        .join(",")
    );
    assert!(parse_speaker_context(&too_many_voices).is_err());

    let bad_pin = parse_speaker_context(
      "{\"version\": 1, \"embedding_model\": \"redimnet2-plus\", \"embedding_revision\": \"wrong\", \
       \"voices\": [{\"id\": \"v1\", \"embedding\": [1.0, 0.0]}]}",
    )
    .unwrap();
    assert_eq!(
      bad_pin.validate(pin.model, pin.revision).unwrap_err().to_string(),
      format!(
        "invalid model: incompatible embedding pin: dictionary has {}@wrong, expected {}@{}",
        pin.model, pin.model, pin.revision
      )
    );
  }

  #[test]
  fn speaker_context_boundary_rejects_bad_dims_and_post_match_errors_are_500() {
    let pin = output::clusterer_pin();
    let bad_dim = format!(
      "{{\"version\": 1, \"embedding_model\": {:?}, \"embedding_revision\": {:?}, \
       \"voices\": [{{\"id\": \"v1\", \"embedding\": [1.0, 0.0, 0.0]}}]}}",
      pin.model, pin.revision
    );
    let err = validate_speaker_context(&bad_dim, pin, wavo::_SPEAKER_EMB_DIM).unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("embedding dimension 3 does not match expected 192"), "{err:?}");

    assert_eq!(
      check_speaker_context_opts(ResponseFormat::Json, None, true).unwrap_err().status,
      400
    );
    assert_eq!(
      check_speaker_context_opts(ResponseFormat::DiarizedJson, Some(false), true)
        .unwrap_err()
        .status,
      400
    );
    assert_eq!(
      check_speaker_context_opts(ResponseFormat::DiarizedJson, None, false).unwrap_err().status,
      400
    );

    // Bootstrap empty dictionary passes boundary validation with the server embedding dimension.
    let validated = validate_speaker_context("{}", pin, wavo::_SPEAKER_EMB_DIM).unwrap();
    let mut bad_server_profile = wavo::SpeakerProfile::default();
    bad_server_profile.id = 0;
    bad_server_profile.clean_ms = 5_000;
    bad_server_profile.embedding = Some(vec![1.0, 0.0, 0.0]);
    let match_err =
      match_validated_profiles(Some(&validated), Some(&[bad_server_profile])).unwrap_err();
    assert_eq!(match_err.status, 500);
  }

  /// Exact HTTP status and message goldens for option validation rejections.
  #[test]
  fn option_errors_golden() {
    let err = |f: Fail| (f.status, f.message);
    assert_eq!(
      err(parse_channel(Some("left")).unwrap_err()),
      (400, "channel \"left\" is not one of mix, center, auto-center".into())
    );
    assert_eq!(
      err(parse_bool("clean", Some("yes")).unwrap_err()),
      (400, "clean \"yes\" is not true or false".into())
    );
    assert_eq!(
      err(parse_bool("diarize", Some("1")).unwrap_err()),
      (400, "diarize \"1\" is not true or false".into())
    );
    assert_eq!(
      err(parse_bool("include_embeddings", Some("maybe")).unwrap_err()),
      (400, "include_embeddings \"maybe\" is not true or false".into())
    );
    assert_eq!(
      err(parse_window(Some("-5"), None).unwrap_err()),
      (400, "window_ms \"-5\" is not a non-negative integer".into())
    );
    assert_eq!(
      err(parse_window(None, Some("abc")).unwrap_err()),
      (400, "segment \"abc\" is not a non-negative integer".into())
    );
    assert_eq!(parse_window(None, Some("5")).unwrap(), Some(5000));
    assert_eq!(parse_window(Some("0"), Some("5")).unwrap(), Some(0));

    let cohere = hub::lookup("cohere-v2").unwrap();
    assert_eq!(
      err(check_diarize(cohere, true).unwrap_err()),
      (
        400,
        "diarization needs the time of each word, which cohere-v2 doesn't give: \
         use Parakeet, GigaAM, Whisper or MOSS"
          .into()
      )
    );
    assert_eq!(
      err(check_language("parakeet-ultra", &["en".into(), "de".into()], Some("ja")).unwrap_err()),
      (400, "parakeet-ultra doesn't transcribe \"ja\": supported languages are en, de".into())
    );
    assert_eq!(
      err(check_language("custom", &[], Some("en")).unwrap_err()),
      (400, "custom doesn't transcribe \"en\": the model lists no languages".into())
    );
    assert_eq!(
      err(parse_speaker_context("{\"version\": 2}").unwrap_err()),
      (400, "unsupported speaker_context version 2".into())
    );
  }

  /// Effective trailing form fields are fine when they match what the stream started with
  /// (including shadowed `segment` or matching duplicates), and a 400 when they would change it.
  #[test]
  fn streamed_fields_match_or_reject() {
    let whisper = hub::lookup("whisper-tiny").unwrap();
    let moonshine = hub::lookup("moonshine-tiny").unwrap();
    let whisper_langs: Vec<String> = whisper.langs.iter().map(|&s| s.to_string()).collect();
    let used = Used {
      model_name: "whisper-tiny".into(),
      language: Some("en".into()),
      hotwords: None,
      window: Window::Auto,
      clean: false,
      diarize: false,
    };
    let parse = |pairs: &[(&str, &str)]| {
      let fields: Vec<(String, Vec<u8>)> =
        pairs.iter().map(|&(k, v)| (k.to_string(), v.as_bytes().to_vec())).collect();
      TranscribeRequest::from_form(&fields, RequestDefaults::default(), true, true).unwrap()
    };
    let check = |pairs: &[(&str, &str)], routed: Option<&'static ModelInfo>, diarize: bool| {
      let mut req = parse(pairs);
      if diarize && !req.speakers.is_diarized() {
        req.speakers = SpeakerRequest::Diarize { include_embeddings: false, speaker_context: None };
      }
      check_streamed_effective(&used, whisper, false, true, &whisper_langs, &req, routed)
    };

    // The same fields, sent before or after the file, are fine.
    assert_eq!(
      check(&[("model", "whisper-tiny"), ("language", "en")], Some(whisper), false),
      Ok(())
    );
    // A default model name or an alias routing to the same model is no contradiction.
    assert_eq!(check(&[("model", "whisper-1"), ("language", "en")], Some(whisper), false), Ok(()));
    // A shadowed `segment` does not contradict `window_ms` when effective `window` matches.
    let used_win = Used {
      window: Window::from_raw_ms(Some(15_000)),
      ..Used {
        model_name: "whisper-tiny".into(),
        language: None,
        hotwords: None,
        window: Window::Auto,
        clean: false,
        diarize: false,
      }
    };
    let win_req = parse(&[("model", "whisper-tiny"), ("window_ms", "15000"), ("segment", "5")]);
    assert_eq!(
      check_streamed_effective(
        &used_win,
        whisper,
        false,
        true,
        &whisper_langs,
        &win_req,
        Some(whisper),
      ),
      Ok(())
    );

    // Changing any effective option—including `clean` or `model=auto` routing elsewhere—is 400.
    for (pairs, routed) in [
      (&[("model", "moonshine-tiny")][..], Some(moonshine)),
      (&[("model", "auto"), ("language", "en")][..], Some(moonshine)),
      (&[("language", "ja")][..], Some(whisper)),
      (&[("window_ms", "15000")][..], Some(whisper)),
      (&[("vad", "true")][..], Some(whisper)),
      (&[("separate", "true")][..], Some(whisper)),
      (&[("clean", "true")][..], Some(whisper)),
      (&[("hotwords", "QuirkQuid")][..], Some(whisper)),
    ] {
      let e = check(pairs, routed, false).unwrap_err();
      assert_eq!(e.status, 400, "{pairs:?}");
      assert!(e.message.contains("after the audio"), "{}", e.message);
    }

    // Diarization after the file needs native speakers.
    assert!(check(&[("language", "en")], Some(whisper), true).is_err());
    let diarize_req = parse(&[("model", "whisper-tiny"), ("language", "en"), ("diarize", "true")]);
    assert_eq!(
      check_streamed_effective(
        &used,
        whisper,
        true,
        true,
        &whisper_langs,
        &diarize_req,
        Some(whisper),
      ),
      Ok(())
    );

    // Self-detecting models (`!takes_language`) allow a supported trailing `language` when routing
    // is unchanged, while still rejecting unsupported languages or rerouting.
    let parakeet = hub::lookup("parakeet-v3").unwrap();
    let parakeet_langs: Vec<String> = parakeet.langs.iter().map(|&s| s.to_string()).collect();
    let used_auto = Used {
      model_name: "parakeet-v3".into(),
      language: None,
      hotwords: None,
      window: Window::Auto,
      clean: false,
      diarize: false,
    };
    let auto_en = parse(&[("model", "parakeet-v3"), ("language", "en")]);
    assert_eq!(
      check_streamed_effective(
        &used_auto,
        parakeet,
        false,
        false,
        &parakeet_langs,
        &auto_en,
        Some(parakeet),
      ),
      Ok(())
    );
    let auto_ja = parse(&[("model", "parakeet-v3"), ("language", "ja")]);
    assert_eq!(
      check_streamed_effective(
        &used_auto,
        parakeet,
        false,
        false,
        &parakeet_langs,
        &auto_ja,
        Some(parakeet),
      )
      .unwrap_err()
      .status,
      400
    );
    let auto_reroute = parse(&[("model", "auto"), ("language", "en")]);
    assert_eq!(
      check_streamed_effective(
        &used_auto,
        parakeet,
        false,
        false,
        &parakeet_langs,
        &auto_reroute,
        Some(moonshine),
      )
      .unwrap_err()
      .status,
      400
    );
  }

  #[test]
  fn response_format_parses_openai_and_asr_strictly() {
    for (raw, expected) in [
      (None, ResponseFormat::Json),
      (Some(""), ResponseFormat::Json),
      (Some("json"), ResponseFormat::Json),
      (Some("text"), ResponseFormat::Text),
      (Some("srt"), ResponseFormat::Srt),
      (Some("vtt"), ResponseFormat::Vtt),
      (Some("verbose_json"), ResponseFormat::VerboseJson),
      (Some("diarized_json"), ResponseFormat::DiarizedJson),
    ] {
      assert_eq!(ResponseFormat::parse_openai(raw).unwrap(), expected, "{raw:?}");
    }
    let err = ResponseFormat::parse_openai(Some("xml")).unwrap_err();
    assert_eq!(
      (err.status, err.message),
      (
        400,
        "response_format \"xml\" is not one of json, text, srt, vtt, verbose_json, diarized_json"
          .into()
      )
    );

    for (raw, expected) in [
      (None, ResponseFormat::Text),
      (Some(""), ResponseFormat::Text),
      (Some("txt"), ResponseFormat::Text),
      (Some("srt"), ResponseFormat::Srt),
      (Some("vtt"), ResponseFormat::Vtt),
      (Some("json"), ResponseFormat::VerboseJson),
      (Some("verbose_json"), ResponseFormat::VerboseJson),
      (Some("diarized_json"), ResponseFormat::DiarizedJson),
    ] {
      assert_eq!(ResponseFormat::parse_asr(raw).unwrap(), expected, "{raw:?}");
    }
    let err = ResponseFormat::parse_asr(Some("text")).unwrap_err();
    assert_eq!(
      (err.status, err.message),
      (
        400,
        "output \"text\" is not one of txt, srt, vtt, json, verbose_json, diarized_json".into()
      )
    );
    assert!(ResponseFormat::DiarizedJson.is_diarized());
    assert!(!ResponseFormat::Json.is_diarized());
  }

  #[test]
  fn window_eliminates_zero_and_max_sentinels() {
    assert_eq!(Window::parse(None, None).unwrap(), Window::Auto);
    assert_eq!(Window::Auto.segment_ms(), None);
    assert_eq!(Window::Auto.stream_ms(), None);
    assert!(!Window::Auto.is_whole());
    assert!(Window::Auto.fits_single(10_000_000));

    for (wms, seg) in
      [(Some("0"), None), (Some("4294967295"), None), (None, Some("0")), (None, Some("4294967295"))]
    {
      let w = Window::parse(wms, seg).unwrap();
      assert_eq!(w, Window::Whole, "{wms:?}/{seg:?}");
      assert!(w.is_whole());
      assert_eq!(w.segment_ms(), Some(0));
      assert_eq!(w.stream_ms(), Some(u32::MAX));
      assert!(w.fits_single(10_000_000));
    }

    let w = Window::parse(None, Some("15")).unwrap();
    assert_eq!(w, Window::Ms(std::num::NonZeroU32::new(15_000).unwrap()));
    assert!(!w.is_whole());
    assert_eq!(w.segment_ms(), Some(15_000));
    assert_eq!(w.stream_ms(), Some(15_000));
    assert!(w.fits_single(15_000 * 16));
    assert!(!w.fits_single(15_000 * 16 + 1));

    // window_ms takes precedence over segment.
    assert_eq!(Window::parse(Some("0"), Some("15")).unwrap(), Window::Whole);
    assert_eq!(Window::parse(Some("8000"), Some("15")).unwrap().segment_ms(), Some(8_000));
  }

  #[test]
  fn transcribe_request_form_and_query_parity() {
    let fields = [
      ("model", "gigaam-v3"),
      ("language", "ru"),
      ("hotwords", "Alpha,Beta"),
      ("clean", "true"),
      ("vad", "false"),
      ("window_ms", "15000"),
      ("channel", "center"),
      ("response_format", "verbose_json"),
      ("diarize", "true"),
    ]
    .map(|(k, v)| (k.to_string(), v.as_bytes().to_vec()));
    let defaults = RequestDefaults { vad: true, clean: false };
    let from_form = TranscribeRequest::from_form(&fields, defaults, true, true).unwrap();
    let from_query = TranscribeRequest::from_query(
      "model=gigaam-v3&language=ru&hotwords=Alpha%2CBeta&clean=true&vad=false&window_ms=15000&channel=center&output=verbose_json&diarize=true",
      defaults,
    )
    .unwrap();
    assert_eq!(from_form, from_query);
    assert_eq!(from_form.window, Window::Ms(std::num::NonZeroU32::new(15_000).unwrap()));
    assert_eq!(from_form.format, ResponseFormat::VerboseJson);
    assert_eq!(from_form.channel, audio::ChannelMode::Center);
    assert!(from_form.speakers.is_diarized());
    assert!(!from_form.speakers.include_embeddings());

    // Explicit empty hotwords overrides server defaults on both form and query.
    let default_hw = vec!["ServerDefault".to_string()];
    let empty_form = TranscribeRequest::from_form(
      &[("hotwords".into(), b"".to_vec())],
      RequestDefaults::default(),
      true,
      true,
    )
    .unwrap();
    let empty_query =
      TranscribeRequest::from_query("hotwords=", RequestDefaults::default()).unwrap();
    assert_eq!(empty_form.hotwords, Some(String::new()));
    assert_eq!(empty_query.hotwords, Some(String::new()));
    assert!(empty_form.to_options(&default_hw).hotwords.is_empty());
    assert!(empty_query.to_options(&default_hw).hotwords.is_empty());
    let omitted = TranscribeRequest::from_query("", RequestDefaults::default()).unwrap();
    assert_eq!(omitted.to_options(&default_hw).hotwords, default_hw);

    // Query rejects vad=true with Window::Whole (0 or u32::MAX).
    for raw in ["vad=true&window_ms=0", "vad=true&window_ms=4294967295"] {
      let err = TranscribeRequest::from_query(raw, RequestDefaults::default()).unwrap_err();
      assert_eq!(
        (err.status, err.message),
        (400, "window_ms=0 runs one pass, and vad=true cuts the audio: drop one of them".into())
      );
    }

    // Form and query reject include_embeddings outside diarized_json with endpoint-specific text.
    let err = TranscribeRequest::from_form(
      &[("include_embeddings".into(), b"true".to_vec())],
      RequestDefaults::default(),
      true,
      true,
    )
    .unwrap_err();
    assert_eq!(
      (err.status, err.message),
      (400, "include_embeddings requires response_format=diarized_json".into())
    );
    let err = TranscribeRequest::from_query("include_embeddings=true", RequestDefaults::default())
      .unwrap_err();
    assert_eq!(
      (err.status, err.message),
      (400, "include_embeddings requires output=diarized_json".into())
    );
  }

  #[test]
  fn speakers_request_variants_and_order_rules() {
    let defaults = RequestDefaults::default();
    let pairs = |p: &[(&str, &str)]| -> Vec<(String, Vec<u8>)> {
      p.iter().map(|&(k, v)| (k.to_string(), v.as_bytes().to_vec())).collect()
    };

    // Pre-file include_embeddings=true without response_format stays pending until full parse.
    let pre =
      TranscribeRequest::from_form_pre_file(&pairs(&[("include_embeddings", "true")]), defaults)
        .unwrap();
    assert_eq!(pre.speakers, SpeakerRequest::PendingEmbeddings);
    assert!(!pre.speakers.is_diarized());
    assert!(pre.speakers.include_embeddings());
    assert_eq!(pre.finalize_form(true, true).unwrap_err().status, 400);

    // Full form with response_format=diarized_json arriving after file resolves cleanly.
    let full = TranscribeRequest::from_form(
      &pairs(&[("include_embeddings", "true"), ("response_format", "diarized_json")]),
      defaults,
      true,
      true,
    )
    .unwrap();
    assert_eq!(
      full.speakers,
      SpeakerRequest::Diarize { include_embeddings: true, speaker_context: None }
    );
    // Same fields with include_embeddings sent after file are rejected.
    let err = TranscribeRequest::from_form(
      &pairs(&[("response_format", "diarized_json"), ("include_embeddings", "true")]),
      defaults,
      false,
      true,
    )
    .unwrap_err();
    assert_eq!(
      (err.status, err.message),
      (400, "include_embeddings must be sent before file".into())
    );

    // speaker_context implies include_embeddings and conflicts with explicit false.
    let ctx = TranscribeRequest::from_form(
      &pairs(&[("response_format", "diarized_json"), ("speaker_context", "{}")]),
      defaults,
      false,
      true,
    )
    .unwrap();
    assert_eq!(
      ctx.speakers,
      SpeakerRequest::Diarize { include_embeddings: true, speaker_context: Some("{}".into()) }
    );
    let err = TranscribeRequest::from_form(
      &pairs(&[
        ("response_format", "diarized_json"),
        ("speaker_context", "{}"),
        ("include_embeddings", "false"),
      ]),
      defaults,
      true,
      true,
    )
    .unwrap_err();
    assert_eq!(
      (err.status, err.message),
      (400, "speaker_context conflicts with include_embeddings=false".into())
    );
    // format != diarized_json still takes precedence over ordering and include_embeddings=false.
    let err = TranscribeRequest::from_form(
      &pairs(&[
        ("response_format", "json"),
        ("speaker_context", "{}"),
        ("include_embeddings", "false"),
      ]),
      defaults,
      true,
      false,
    )
    .unwrap_err();
    assert_eq!(
      (err.status, err.message),
      (400, "speaker_context requires response_format=diarized_json".into())
    );

    // Speakers resolved pipeline batchability and diarizer invariants.
    let none = Speakers::from_parts(false, false, None, None);
    assert!(!none.is_diarized());
    assert!(none.diarizer().is_none());
    assert!(none.cluster().is_none());
    assert!(none.is_batchable());

    let native = Speakers::from_parts(true, true, None, None);
    assert!(native.is_diarized());
    assert!(native.diarizer().is_none());
    assert!(native.cluster().is_none());
    assert!(native.is_batchable());
  }

  #[test]
  fn health_reports_max_concurrency() {
    let reply = health("Test GPU", &["whisper-tiny"], None, None);
    assert_eq!(reply.content_type, JSON);
    assert_eq!(
      reply.body,
      "{\"status\": \"ok\", \"device\": \"Test GPU\", \"models\": [\"whisper-tiny\"], \"warnings\": [], \"max_concurrency\": 1}\n"
    );

    let with_warning = health("llvmpipe", &[], Some("software GPU"), None);
    assert_eq!(
      with_warning.body,
      "{\"status\": \"ok\", \"device\": \"llvmpipe\", \"models\": [], \"warnings\": [\"software GPU\"], \"max_concurrency\": 1}\n"
    );

    let with_sep = health("Test GPU", &["whisper-tiny"], None, Some("dbs-tiger-dnr-F16.gguf"));
    assert_eq!(
      with_sep.body,
      "{\"status\": \"ok\", \"device\": \"Test GPU\", \"models\": [\"whisper-tiny\"], \"warnings\": [], \"max_concurrency\": 1, \"separator\": \"dbs-tiger-dnr-F16.gguf\"}\n"
    );
  }

  #[test]
  fn form_fields() {
    let body = format!("whisper-1{}", "x".repeat(257));
    let fields = |len: usize| [("model".into(), body.as_bytes()[..len].to_vec())];
    assert_eq!(form_field(&fields(9), "model"), Ok(Some("whisper-1".into())));
    assert_eq!(form_field(&fields(9), "language"), Ok(None));
    assert!(form_field(&fields(256), "model").is_ok());
    let e = fail(400, "the form field model is over 256 bytes");
    assert_eq!(form_field(&fields(257), "model"), Err(e));
    assert!(form_text(&fields(266), "model", MAX_HOTWORDS).is_ok());
  }

  /// Bazarr's `encode=false` audio: 16 kHz mono 16-bit little-endian PCM, without a header.
  #[test]
  fn raw_pcm() {
    // An odd last byte of a chunk is the first byte of the next sample.
    let (mut carry, mut pcm) = (None, Vec::new());
    pcm16(b"\x00\x80\xff", &mut carry, &mut pcm);
    assert_eq!(pcm, [-1.0]);
    assert_eq!(carry, Some(0xff));
    pcm.clear();
    pcm16(b"\x7f\x01\x00", &mut carry, &mut pcm);
    assert_eq!(pcm, [32767.0 / 32768.0, 1.0 / 32768.0]);
    assert_eq!(carry, None);
    assert!(ASR_FORMATS.iter().all(|f| FORMATS.contains(&f.1)));
    assert_eq!(parse_bool("vad", None), Ok(None));
    assert_eq!(parse_bool("vad", Some("")), Ok(None));
    assert_eq!(parse_bool("vad", Some("true")), Ok(Some(true)));
    assert_eq!(parse_bool("vad", Some("false")), Ok(Some(false)));
    assert!(parse_bool("vad", Some("yes")).is_err());
    assert_eq!(parse_bool("separate", Some("maybe")).unwrap_err().status, 400);
    assert_eq!(
      parse_bool("separate", Some("maybe")).unwrap_err().message,
      "separate \"maybe\" is not true or false"
    );
    assert_eq!(parse_window(None, None), Ok(None));
    assert_eq!(parse_window(Some("0"), None), Ok(Some(0)));
    assert_eq!(parse_window(Some("45000"), Some("10")), Ok(Some(45_000)));
    assert_eq!(parse_window(None, Some("60")), Ok(Some(60_000)));
    assert!(parse_window(Some("-5"), None).is_err());
    assert!(parse_window(None, Some("abc")).is_err());
  }

  /// A, B and A again while the first A is still in use share that A.
  #[test]
  fn models_in_use_are_shared() {
    let mut extra = Extra { last: None, used: Vec::new() };
    let mut loads = 0;
    let mut get = |extra: &mut Extra<&'static str>, name: &'static str| {
      let load = || {
        loads += 1;
        Ok(Arc::new(name))
      };
      extra.get(|&x| x == name, load).unwrap()
    };
    let a = get(&mut extra, "a");
    let b = get(&mut extra, "b");
    assert!(Arc::ptr_eq(&a, &get(&mut extra, "a")), "a still in use");
    assert!(Arc::ptr_eq(&a, &get(&mut extra, "a")), "the last one");
    drop((a, b));
    assert_eq!(Arc::strong_count(&get(&mut extra, "a")), 2, "kept as the last");
    get(&mut extra, "b");
    assert_eq!(extra.used.len(), 2);
    get(&mut extra, "c");
    assert_eq!((extra.used.len(), loads), (2, 4), "a was freed; a, b, b and c loaded");
  }

  #[test]
  fn slot_keeps_in_use_entry_alive_until_dropped() {
    let slot = Slot::new("m", None::<Arc<&'static str>>);
    let held = slot.get_or_load(|| Ok(Arc::new("m"))).unwrap();
    assert_eq!(slot.loaded_name(), Some("m"));
    slot.free_idle(Duration::ZERO);
    assert_eq!(slot.loaded_name(), Some("m"), "active caller keeps slot alive");
    drop(held);
    slot.free_idle(Duration::ZERO);
    assert_eq!(slot.loaded_name(), None, "evicted once idle and unheld");
  }

  #[test]
  fn durations() {
    for (s, secs) in [("0", 0), ("90", 90), ("30s", 30), ("10m", 600), ("2h", 7200)] {
      assert_eq!(duration(s), Some(Duration::from_secs(secs)), "{s}");
    }

    for bad in ["", "m", "-1", "1.5m", "5 m", "5min", "1d", "99999999999999999999h"] {
      assert_eq!(duration(bad), None, "{bad}");
    }
  }

  /// A client that reads a little at a time can't keep a response going past its deadline.
  #[test]
  fn writes_stop_at_the_deadline() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let reading = done.clone();
    let reader = std::thread::spawn(move || {
      let mut buf = [0; 4096];
      while !reading.load(Ordering::Relaxed) && client.read(&mut buf).is_ok_and(|n| n > 0) {
        std::thread::sleep(Duration::from_millis(10));
      }
    });
    let (stream, t) = (listener.accept().unwrap().0, Instant::now());
    let mut w = Timed { stream: &stream, until: t + Duration::from_millis(300) };
    let e = w.write_all(&vec![0; 64 << 20]).unwrap_err();
    assert!(matches!(e.kind(), io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock), "{e}");
    assert!(t.elapsed() < Duration::from_secs(2), "{:?}", t.elapsed());
    done.store(true, Ordering::Relaxed);
    reader.join().unwrap();
  }

  #[test]
  fn api_keys() {
    assert!(authorized(None, None));
    assert!(authorized(None, Some("Bearer anything")));
    assert!(authorized(Some("k3y"), Some("Bearer k3y")));
    assert!(authorized(Some("k3y"), Some("bearer  k3y ")));
    for header in [None, Some(""), Some("Bearer"), Some("Bearer k3"), Some("Bearer k3yy")] {
      assert!(!authorized(Some("k3y"), header), "{header:?}");
    }
    assert!(!authorized(Some("k3y"), Some("Basic k3y")));
    assert!(!authorized(Some("k3y"), Some("k3y")));
  }

  #[test]
  fn models_list_and_capabilities() {
    let pick = |name| hub::lookup(name).unwrap();
    let list = [
      pick("parakeet-ultra"),
      pick("whisper-turbo"),
      pick("whisper-tiny.en"),
      pick("moonshine-tiny"),
      pick("gigaam-v3"),
      pick("gigaam-v4"),
      pick("cohere-v2"),
      pick("qwen3-asr-0.6b"),
      pick("moss-transcribe"),
    ];

    // GET /v1/models stays strictly OpenAI-shaped (id, object, created, owned_by only).
    let openai: serde_json::Value = serde_json::from_str(&openai_models_json(&list)).unwrap();
    assert_eq!(openai["object"], "list");
    for item in openai["data"].as_array().unwrap() {
      let mut keys: Vec<&str> = item.as_object().unwrap().keys().map(String::as_str).collect();
      keys.sort_unstable();
      assert_eq!(keys, ["created", "id", "object", "owned_by"]);
    }

    // GET /models exposes wavo's static ModelInfo capabilities and the translation pipeline.
    let body = wavo_models_json(&list, Some("parakeet-ultra"), Some("index-translate-2b"));
    let json: serde_json::Value = serde_json::from_str(&body).unwrap();
    let models = json["models"].as_array().unwrap();
    let entry = |id: &str| models.iter().find(|m| m["id"] == id).unwrap();
    assert!(json["translate_pipeline"].is_boolean());
    assert_eq!(json["translate_pipeline"], true);
    assert_eq!(json["translate_model"], "index-translate-2b");

    let parakeet = entry("parakeet-ultra");
    assert_eq!(parakeet["family"], "Parakeet");
    assert_eq!(parakeet["languages"].as_array().unwrap().len(), 25);
    assert!(parakeet["languages"].as_array().unwrap().iter().any(|l| l == "en"));
    assert_eq!(parakeet["takes_language"], false);
    assert_eq!(parakeet["word_times"], true);
    assert_eq!(parakeet["hotwords"], true);
    assert_eq!(parakeet["punctuated"], true);
    assert_eq!(parakeet["default"], true);

    let whisper = entry("whisper-turbo");
    assert_eq!(whisper["family"], "Whisper");
    assert_eq!(whisper["languages"].as_array().unwrap().len(), 100);
    assert_eq!(whisper["takes_language"], true);
    assert_eq!(whisper["word_times"], false);
    assert_eq!(whisper["hotwords"], false);
    assert_eq!(whisper["punctuated"], true);
    assert_eq!(whisper["default"], false);

    let whisper_en = entry("whisper-tiny.en");
    assert_eq!(whisper_en["family"], "Whisper");
    assert_eq!(whisper_en["languages"], serde_json::json!(["en"]));
    assert_eq!(whisper_en["takes_language"], true);
    assert_eq!(whisper_en["word_times"], false);
    assert_eq!(whisper_en["default"], false);

    let moonshine = entry("moonshine-tiny");
    assert_eq!(moonshine["family"], "Moonshine");
    assert_eq!(moonshine["languages"], serde_json::json!(["en"]));
    assert_eq!(moonshine["takes_language"], true);
    assert_eq!(moonshine["word_times"], false);
    assert_eq!(moonshine["hotwords"], false);
    assert_eq!(moonshine["default"], false);

    let gigaam = entry("gigaam-v3");
    assert_eq!(gigaam["family"], "GigaAM");
    assert_eq!(gigaam["languages"], serde_json::json!(["ru"]));
    assert_eq!(gigaam["takes_language"], true);
    assert_eq!(gigaam["word_times"], true);
    assert_eq!(gigaam["hotwords"], true);
    assert_eq!(gigaam["default"], false);

    let gigaam_v4 = entry("gigaam-v4");
    assert_eq!(gigaam_v4["takes_language"], false);
    assert_eq!(gigaam_v4["word_times"], true);

    let cohere = entry("cohere-v2");
    assert_eq!(cohere["family"], "Cohere");
    assert_eq!(cohere["takes_language"], true);
    assert_eq!(cohere["word_times"], false);

    let qwen = entry("qwen3-asr-0.6b");
    assert_eq!(qwen["family"], "Qwen3-ASR");
    assert_eq!(qwen["takes_language"], true);
    assert_eq!(qwen["word_times"], false);
    assert_eq!(qwen["hotwords"], true);
    assert_eq!(qwen["speakers"], false);

    let moss = entry("moss-transcribe");
    assert_eq!(moss["family"], "MOSS");
    assert_eq!(moss["languages"].as_array().unwrap().len(), 32);
    assert_eq!(moss["takes_language"], true);
    assert_eq!(moss["word_times"], false);
    assert_eq!(moss["hotwords"], true);
    assert_eq!(moss["speakers"], true);
    assert_eq!(moss["translation"], false);

    // Native speech translation stays false on every speech model: the pipeline translates.
    for model in models {
      assert_eq!(model["translation"], false, "{}", model["id"]);
    }

    // Without an available translation model the pipeline is off and names no model.
    let off = wavo_models_json(&list, Some("parakeet-ultra"), None);
    let off: serde_json::Value = serde_json::from_str(&off).unwrap();
    assert_eq!(off["translate_pipeline"], false);
    assert_eq!(off["translate_model"], serde_json::Value::Null);
  }

  /// A custom model path is reported by its file name, so clients never see the server's paths.
  #[test]
  fn translation_name_hides_paths() {
    assert_eq!(translate_name("index-translate-2b"), "index-translate-2b");
    assert_eq!(translate_name("/home/me/models/mt-Q8_0.gguf"), "mt-Q8_0.gguf");
    assert_eq!(translate_name("models/mt.gguf"), "mt.gguf");
    assert_eq!(translate_name("owner/repo"), "owner/repo");
  }

  #[test]
  fn language_routing() {
    let pick = |name| hub::lookup(name).unwrap();
    let downloaded = [
      pick("parakeet-ultra"),
      pick("parakeet-v3"),
      pick("gigaam-v3"),
      pick("whisper-tiny"),
      pick("cohere-v2"),
      pick("moonshine-tiny"),
    ];

    // Omitted/alias model keeps the first CLI-given model when it lists the language.
    let given = [pick("parakeet-v3")];
    let route = |code, diarize, prefer| {
      choose_by_language(&given, &downloaded, code, diarize, prefer).map(|m| m.name)
    };
    assert_eq!(route("en", false, true), Some("parakeet-v3"));
    assert_eq!(route("uk", false, true), Some("parakeet-v3"));
    // When CLI-given models don't list the language, fall back to the lowest-WER downloaded model.
    assert_eq!(route("ja", false, true), Some("cohere-v2"));
    // diarized_json skips Cohere (no word/segment timings) and picks Whisper.
    assert_eq!(route("ja", true, true), Some("whisper-tiny"));
    assert_eq!(route("xx", false, true), None);

    // model=auto picks the lowest-WER downloaded model regardless of CLI order.
    assert_eq!(route("ru", false, false), Some("gigaam-v3"));
    assert_eq!(route("en", false, false), Some("cohere-v2"));
    assert_eq!(route("en", true, false), Some("parakeet-ultra"));

    // Multiple CLI-given models: prefer_given picks the first given model listing the language.
    let multi = [pick("gigaam-v3"), pick("parakeet-v3")];
    assert_eq!(
      choose_by_language(&multi, &downloaded, "en", false, true).map(|m| m.name),
      Some("parakeet-v3")
    );
    assert_eq!(
      choose_by_language(&multi, &downloaded, "ru", false, true).map(|m| m.name),
      Some("gigaam-v3")
    );

    // Ties on unmeasured languages (WER = None) prefer CLI-given models, then catalog order.
    let unmeasured = [pick("whisper-medium"), pick("whisper-large")];
    assert_eq!(
      choose_by_language(&[pick("whisper-large")], &unmeasured, "ja", false, false).map(|m| m.name),
      Some("whisper-large")
    );
    assert_eq!(
      choose_by_language(&[], &unmeasured, "ja", false, false).map(|m| m.name),
      Some("whisper-medium")
    );
  }

  #[test]
  fn language_validation() {
    let langs = ["en", "de", "uk"].map(String::from);
    assert_eq!(check_language("parakeet-ultra", &langs, None), Ok(()));
    assert_eq!(check_language("parakeet-ultra", &langs, Some("en")), Ok(()));
    let err = check_language("parakeet-ultra", &langs, Some("ja")).unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("parakeet-ultra"), "{}", err.message);
    assert!(err.message.contains("ja"), "{}", err.message);
    assert!(err.message.contains("en, de, uk"), "{}", err.message);

    let empty: [String; 0] = [];
    let err = check_language("m", &empty, Some("en")).unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("no languages"), "{}", err.message);
  }

  #[test]
  fn parses_channel_query_param() {
    let head = |query: &str| Head {
      method: "POST".into(),
      path: "/v1/audio/transcriptions".into(),
      query: query.into(),
      headers: Vec::new(),
    };
    assert_eq!(channel_mode(&head("")).unwrap(), audio::ChannelMode::Mix);
    assert_eq!(channel_mode(&head("channel=")).unwrap(), audio::ChannelMode::Mix);
    assert_eq!(channel_mode(&head("channel=mix")).unwrap(), audio::ChannelMode::Mix);
    assert_eq!(channel_mode(&head("channel=center")).unwrap(), audio::ChannelMode::Center);
    assert_eq!(
      channel_mode(&head("language=en&channel=auto-center")).unwrap(),
      audio::ChannelMode::AutoCenter
    );
    let err = channel_mode(&head("channel=bogus")).unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("mix, center, auto-center"), "{}", err.message);
  }

  #[test]
  fn resolves_channel_from_query_and_form() {
    use audio::ChannelMode;
    let form = |val: &str| vec![("channel".to_string(), val.as_bytes().to_vec())];

    assert_eq!(parse_form_channel(&[]).unwrap(), None);
    assert_eq!(parse_form_channel(&form("")).unwrap(), None);
    assert_eq!(parse_form_channel(&form("auto-center")).unwrap(), Some(ChannelMode::AutoCenter));
    assert_eq!(parse_form_channel(&form("bad")).unwrap_err().status, 400);

    assert_eq!(resolve_channel(None, None).unwrap(), ChannelMode::Mix);
    assert_eq!(
      resolve_channel(Some(ChannelMode::AutoCenter), None).unwrap(),
      ChannelMode::AutoCenter
    );
    assert_eq!(
      resolve_channel(None, Some(ChannelMode::AutoCenter)).unwrap(),
      ChannelMode::AutoCenter
    );
    assert_eq!(
      resolve_channel(Some(ChannelMode::AutoCenter), Some(ChannelMode::AutoCenter)).unwrap(),
      ChannelMode::AutoCenter
    );
    let err =
      resolve_channel(Some(ChannelMode::Center), Some(ChannelMode::AutoCenter)).unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("conflicts"), "{}", err.message);
    let err = resolve_channel(Some(ChannelMode::AutoCenter), Some(ChannelMode::Mix)).unwrap_err();
    assert_eq!(err.status, 400);
  }

  #[test]
  fn resolves_separate_and_validates_separator_path() {
    let form = |val: &str| vec![("separate".to_string(), val.as_bytes().to_vec())];
    assert_eq!(parse_form_separate(&[]).unwrap(), None);
    assert_eq!(parse_form_separate(&form("")).unwrap(), None);
    assert_eq!(parse_form_separate(&form("true")).unwrap(), Some(true));
    assert_eq!(parse_form_separate(&form("false")).unwrap(), Some(false));
    assert_eq!(parse_form_separate(&form("maybe")).unwrap_err().status, 400);

    assert!(!resolve_separate(None, None).unwrap());
    assert!(resolve_separate(Some(true), None).unwrap());
    assert!(resolve_separate(None, Some(true)).unwrap());
    assert!(resolve_separate(Some(true), Some(true)).unwrap());
    assert!(!resolve_separate(Some(false), Some(false)).unwrap());
    let err = resolve_separate(Some(true), Some(false)).unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("conflicts"), "{}", err.message);
    assert_eq!(resolve_separate(Some(false), Some(true)).unwrap_err().status, 400);

    // Query and form parity on TranscribeRequest.
    let from_form = TranscribeRequest::from_form(
      &[
        ("separate".into(), b"true".to_vec()),
        ("response_format".into(), b"verbose_json".to_vec()),
      ],
      RequestDefaults::default(),
      true,
      true,
    )
    .unwrap();
    let from_query = TranscribeRequest::from_query(
      "separate=true&output=verbose_json",
      RequestDefaults::default(),
    )
    .unwrap();
    assert!(from_form.separate);
    assert_eq!(from_form, from_query);
    assert_eq!(
      TranscribeRequest::from_query("separate=maybe", RequestDefaults::default())
        .unwrap_err()
        .status,
      400
    );

    // Valid synthetic dbs_tiger GGUF passes startup validation; wrong role and missing fail.
    let ok_path =
      std::env::temp_dir().join(format!("wavo-serve-sep-ok-{}.gguf", std::process::id()));
    let mut gguf = b"GGUF\x03\0\0\0".to_vec();
    gguf.extend(0u64.to_le_bytes()); // tensors
    gguf.extend(1u64.to_le_bytes()); // keys
    gguf.extend(20u64.to_le_bytes());
    gguf.extend(b"general.architecture");
    gguf.extend(8u32.to_le_bytes());
    gguf.extend(9u64.to_le_bytes());
    gguf.extend(b"dbs_tiger");
    std::fs::write(&ok_path, &gguf).unwrap();
    let res = validate_separator_path(&ok_path);
    let role = models::role(&ok_path);
    std::fs::remove_file(&ok_path).unwrap();
    res.unwrap();
    assert_eq!(role, models::ModelRole::Separation);
    assert_eq!(
      separator_display_name(std::path::Path::new("/tmp/models/dbs-tiger-dnr-F16.gguf")),
      "dbs-tiger-dnr-F16.gguf"
    );

    // Missing --separator config rejects separate=true with 400 naming --separator PATH.
    let err = ensure_separator_configured(None).unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("--separator PATH"), "{}", err.message);
    assert!(ensure_separator_configured(Some(std::path::Path::new("/x.gguf"))).is_ok());

    // Post-file separate=true on a streamed multipart request fails with HTTP 400.
    let err = check_final_separate(None, &form("true"), false).unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("before file"), "{}", err.message);
    assert!(check_final_separate(None, &form("false"), false).is_ok());
    assert!(check_final_separate(None, &form("true"), true).is_ok());
    assert_eq!(check_final_separate(Some(true), &form("false"), true).unwrap_err().status, 400);
    assert_eq!(check_final_separate(None, &form("false"), true).unwrap_err().status, 400);
  }

  #[test]
  fn stream_form_audio_returns_selection_only_for_auto_center() {
    let mut wav = std::io::Cursor::new(Vec::new());
    let spec = hound::WavSpec {
      channels: 2,
      sample_rate: 16_000,
      bits_per_sample: 16,
      sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::new(&mut wav, spec).unwrap();
    for _ in 0..160 {
      writer.write_sample(1000i16).unwrap();
      writer.write_sample(1000i16).unwrap();
    }
    writer.finalize().unwrap();
    let wav = wav.into_inner();

    let run = |mode| {
      let mut body = Vec::new();
      body.extend_from_slice(
        b"--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"s.wav\"\r\n\r\n",
      );
      body.extend_from_slice(&wav);
      body.extend_from_slice(b"\r\n--b--\r\n");
      let raw_head = format!(
        "POST /v1/audio/transcriptions HTTP/1.1\r\n\
         Content-Type: multipart/form-data; boundary=b\r\n\
         Content-Length: {}\r\n\r\n",
        body.len()
      );
      let mut reader = BufReader::new(io::Cursor::new(
        raw_head.into_bytes().into_iter().chain(body).collect::<Vec<_>>(),
      ));
      let head = http::head(&mut reader).unwrap().unwrap();
      let mut out = Vec::new();
      let mut fields = Vec::new();
      stream_form_audio(&mut reader, &mut out, &head, "file", false, mode, &mut fields).unwrap()
    };

    let (pcm_mix, sel_mix) = run(audio::ChannelMode::Mix);
    let (pcm_center, sel_center) = run(audio::ChannelMode::Center);
    let (pcm_auto, sel_auto) = run(audio::ChannelMode::AutoCenter);
    assert_eq!(pcm_mix.len(), 160);
    assert_eq!(pcm_center.len(), 160);
    assert_eq!(pcm_auto.len(), 160);
    assert!(sel_mix.is_none());
    assert!(sel_center.is_none());
    let sel = sel_auto.expect("auto-center must return selection metadata");
    assert_eq!(sel.mode, audio::ChannelMode::AutoCenter);
    assert_eq!(sel.selected_source, audio::SelectedSource::Mix);
    assert_eq!(sel.fallback_reason, Some(audio::FallbackReason::NoFrontCenter));
    assert!(sel.whole_track_fallback);
  }

  #[test]
  fn unescapes_form_encoded_query_values() {
    assert_eq!(unescape_query("mjc%2Fmodel.gguf"), "mjc/model.gguf");
    assert_eq!(unescape_query("New+York,Quirk%20Quid"), "New York,Quirk Quid");
    assert_eq!(unescape_query("100%+ok%ZZ"), "100% ok%ZZ");
  }

  #[test]
  fn translate_json_requires_target_language() {
    let err = parse_translate_json(br#"{"text":"hello"}"#, "").unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("\"to\""), "{}", err.message);

    let err = parse_translate_json(br#"{"to":"","text":"hello"}"#, "").unwrap_err();
    assert_eq!(err.status, 400);

    let ok = parse_translate_json(br#"{"text":"hello"}"#, "to=en").unwrap();
    assert_eq!(ok.to, "en");
  }

  #[test]
  fn translate_json_rejects_malformed_or_ambiguous_payloads() {
    let err = parse_translate_json(br#"{not json"#, "to=en").unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("invalid JSON"), "{}", err.message);

    let err = parse_translate_json(br#"{"to":"en"}"#, "").unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("text"), "{}", err.message);

    let err = parse_translate_json(br#"{"to":"en","text":"hi","texts":["hi"]}"#, "").unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("only one"), "{}", err.message);

    let err = parse_translate_json(br#"["en"]"#, "to=en").unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("object"), "{}", err.message);
  }

  #[test]
  fn translate_json_parses_text_texts_and_cues() {
    let text = parse_translate_json(
      r#"{"to":"en","source":"ru","context":"prev","glossary":["Резидентура=Rezidentura"],"text":"привет"}"#
        .as_bytes(),
      "",
    )
    .unwrap();
    assert_eq!(text.to, "en");
    assert_eq!(text.source.as_deref(), Some("ru"));
    assert_eq!(text.context.as_deref(), Some("prev"));
    assert_eq!(text.glossary, vec![("Резидентура".to_string(), "Rezidentura".to_string())]);
    assert_eq!(text.payload, TranslatePayload::Text("привет".to_string()));

    let texts = parse_translate_json(br#"{"to":"en","texts":["a","b"]}"#, "").unwrap();
    assert_eq!(texts.payload, TranslatePayload::Texts(vec!["a".into(), "b".into()]));

    let cues = parse_translate_json(
      br#"{"to":"en","cues":[{"start_ms":0,"end_ms":1000,"speaker":1,"text":"hi"},{"start_ms":1000,"end_ms":2000,"speaker":null,"text":"yo"}]}"#,
      "",
    )
    .unwrap();
    assert_eq!(
      cues.payload,
      TranslatePayload::Cues(vec![
        TranslateCue { start_ms: 0, end_ms: 1000, speaker: Some(1), text: "hi".into() },
        TranslateCue { start_ms: 1000, end_ms: 2000, speaker: None, text: "yo".into() },
      ])
    );
  }

  #[test]
  fn translate_json_parses_glossary_forms_and_query_fallback() {
    let req = parse_translate_json(
      br#"{"to":"en","text":"hi","glossary":["A=B",["C","D"]]}"#,
      "glossary=E%3DF",
    )
    .unwrap();
    assert_eq!(req.glossary, vec![("A".into(), "B".into()), ("C".into(), "D".into())]);

    let req =
      parse_translate_json(br#"{"to":"en","text":"hi"}"#, "glossary=E%3DF&source=ru").unwrap();
    assert_eq!(req.source.as_deref(), Some("ru"));
    assert_eq!(req.glossary, vec![("E".into(), "F".into())]);

    let err =
      parse_translate_json(br#"{"to":"en","text":"hi","glossary":[{"bad":1}]}"#, "").unwrap_err();
    assert_eq!(err.status, 400);
  }

  #[test]
  fn translate_mode_detects_format() {
    assert_eq!(translate_mode("application/json", None, br#"{"a":1}"#), TranslateHttpMode::Json);
    assert_eq!(translate_mode("", None, br#"  {"a":1}"#), TranslateHttpMode::Json);
    assert_eq!(translate_mode("text/plain", None, b"hello"), TranslateHttpMode::Text);
    assert_eq!(translate_mode("text/vtt; charset=utf-8", None, b"WEBVTT"), TranslateHttpMode::Vtt);
    assert_eq!(
      translate_mode("application/x-subrip", None, b"1\n00:00:00,000 --> 00:00:01,000\nhi\n"),
      TranslateHttpMode::Srt
    );
    assert_eq!(translate_mode("application/json", Some("srt"), br#"{}"#), TranslateHttpMode::Srt);
    assert_eq!(translate_mode("application/json", Some("vtt"), br#"{}"#), TranslateHttpMode::Vtt);
    assert_eq!(translate_mode("application/json", Some("txt"), br#"{}"#), TranslateHttpMode::Text);
  }

  fn short_reply(note: &str) -> Reply {
    Reply { content_type: TEXT, body: String::new(), note: note.to_string() }
  }

  fn short_model() -> &'static ModelInfo {
    hub::lookup("gigaam-v3").unwrap()
  }

  /// A queued job, and the receiver of the reply it will send.
  fn short_job(
    model: &'static ModelInfo,
    samples: usize,
  ) -> (ShortJob, mpsc::Receiver<Res<Reply>>) {
    let (done, reply) = mpsc::sync_channel(1);
    let job = ShortJob {
      model,
      key: None,
      samples,
      work: JobWork::Task(Box::new(|_| Ok(short_reply("")))),
      done,
    };
    (job, reply)
  }

  fn clip_key(language: Option<&str>, hotwords: &[&str]) -> Option<BatchKey> {
    Some(BatchKey {
      language: language.map(str::to_string),
      hotwords: hotwords.iter().map(|s| s.to_string()).collect(),
    })
  }

  /// Two short requests queued for the same model and a similar length run as one batch.
  #[test]
  fn queued_short_requests_batch() {
    let (a, _a) = short_job(short_model(), 16_000);
    let (b, _b) = short_job(short_model(), 17_000);
    let mut queue: VecDeque<_> = [a, b].into();
    let batch = take_batch(&mut queue);
    assert_eq!(batch.len(), 2);
    assert!(queue.is_empty(), "both were taken");
  }

  /// A request that arrives alone runs immediately: no partner is waited for.
  #[test]
  fn a_lone_request_runs_at_once() {
    let batcher = Arc::new(ShortBatcher::new(true));
    let ran = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let flag = ran.clone();
    let reply = batcher.run(short_model(), 16_000, move |_| {
      flag.store(true, Ordering::Relaxed);
      Ok(short_reply("lone"))
    });
    assert_eq!(reply.unwrap().note, "lone");
    assert!(ran.load(Ordering::Relaxed), "it runs before `run` returns");
  }

  /// Without the opt-in, or for long audio, a request runs on its own thread and takes no lane.
  #[test]
  fn off_or_long_audio_bypasses_the_lane() {
    for (enabled, samples) in [(false, 16_000), (true, SHORT_MAX + 1)] {
      let batcher = Arc::new(ShortBatcher::new(enabled));
      let probe = batcher.clone();
      let seen = Arc::new(Mutex::new(None));
      let record = seen.clone();
      let reply = batcher.run(short_model(), samples, move |_| {
        let lane = probe.lane.lock().unwrap();
        *record.lock().unwrap() = Some((lane.running, lane.queue.len()));
        Ok(short_reply("direct"))
      });
      assert_eq!(reply.unwrap().note, "direct");
      assert_eq!(*seen.lock().unwrap(), Some((false, 0)), "no lane was taken");
    }
  }

  /// Only the same model and a similar length combine; others wait for their own batch.
  #[test]
  fn only_matching_model_and_length_batch() {
    let gigaam = short_model();
    let whisper = hub::lookup("whisper-tiny").unwrap();
    let jobs = [
      short_job(gigaam, 16_000),
      short_job(whisper, 16_000),
      short_job(gigaam, 16_000 + SHORT_SPREAD + 1),
      short_job(gigaam, 17_000),
    ];
    let mut queue: VecDeque<_> = jobs.into_iter().map(|(job, _)| job).collect();
    let batch = take_batch(&mut queue);
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[1].samples, 17_000);
    assert_eq!(queue.len(), 2, "the other model and the far longer clip wait");

    // A clip past `SHORT_MAX` runs alone even when others are queued.
    let (a, _a) = short_job(gigaam, SHORT_MAX + 1);
    let (b, _b) = short_job(gigaam, SHORT_MAX + 1);
    let mut queue: VecDeque<_> = [a, b].into();
    assert_eq!(take_batch(&mut queue).len(), 1);
  }

  /// Every request of a batch gets the same batch number.
  #[test]
  fn a_batch_shares_its_number() {
    let batcher = Arc::new(ShortBatcher::new(true));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut replies = Vec::new();
    {
      let mut lane = batcher.lane.lock().unwrap();
      lane.running = true;
      for samples in [16_000, 17_000] {
        let seen = seen.clone();
        let (done, reply) = mpsc::sync_channel(1);
        replies.push(reply);
        let task = Box::new(move |id| {
          seen.lock().unwrap().push(id);
          Ok(short_reply(""))
        });
        lane.queue.push_back(ShortJob {
          model: short_model(),
          key: None,
          samples,
          work: JobWork::Task(task),
          done,
        });
      }
    }
    Arc::clone(&batcher).work();
    let ids = seen.lock().unwrap().clone();
    assert_eq!(ids.len(), 2);
    assert_eq!(ids[0], ids[1], "one batch");
    assert!(!batcher.lane.lock().unwrap().running, "the lane is freed");
    for reply in replies {
      assert!(reply.recv().unwrap().is_ok());
    }
  }

  /// The request whose reply is ready returns it without running the queued ones on its thread.
  #[test]
  fn a_queued_request_does_not_run_on_the_first_requests_thread() {
    let batcher = Arc::new(ShortBatcher::new(true));
    let model = short_model();
    let (first_thread, second_thread) = (Arc::new(Mutex::new(None)), Arc::new(Mutex::new(None)));
    let (ran, first, second) = (batcher.clone(), first_thread.clone(), second_thread.clone());
    let (ran_tx, ran_rx) = mpsc::channel();
    let queued = Arc::new(Mutex::new(None));
    let wait = queued.clone();
    let reply = batcher.run(model, 16_000, move |_| {
      *first.lock().unwrap() = Some(std::thread::current().id());
      let batcher = ran.clone();
      let second = second.clone();
      let spawned = std::thread::spawn(move || {
        batcher.run(model, 17_000, move |_| {
          *second.lock().unwrap() = Some(std::thread::current().id());
          ran_tx.send(()).unwrap();
          Ok(short_reply("second"))
        })
      });
      // Wait until the second request is queued, so it cannot take the lane itself.
      let deadline = std::time::Instant::now() + Duration::from_secs(5);
      while ran.lane.lock().unwrap().queue.is_empty() {
        assert!(std::time::Instant::now() < deadline, "second request never queued");
        std::thread::yield_now();
      }
      *wait.lock().unwrap() = Some(spawned);
      Ok(short_reply("first"))
    });
    assert_eq!(reply.unwrap().note, "first");
    ran_rx.recv_timeout(Duration::from_secs(10)).expect("the queued request runs");
    let first = first_thread.lock().unwrap().unwrap();
    let second = second_thread.lock().unwrap().unwrap();
    assert_ne!(first, second, "the worker ran the queued request");
    queued.lock().unwrap().take().unwrap().join().unwrap().unwrap();
  }

  /// Spread is bounded across the whole batch (min to max), not just from the oldest request.
  #[test]
  fn batch_spread_checks_min_to_max() {
    let model = &crate::hub::MODELS[0];
    let mut queue = VecDeque::new();
    for samples in [3 * 16_000, 16_000, 5 * 16_000] {
      let (done, _) = std::sync::mpsc::sync_channel(1);
      queue.push_back(ShortJob {
        model,
        key: None,
        samples,
        work: JobWork::Task(Box::new(|_| Ok(short_reply("ok")))),
        done,
      });
    }
    let batch = take_batch(&mut queue);
    let lens: Vec<usize> = batch.iter().map(|j| j.samples).collect();
    assert_eq!(lens, vec![3 * 16_000, 16_000]);
    assert_eq!(queue.len(), 1);
    assert_eq!(queue[0].samples, 5 * 16_000);
  }

  /// Rolling staging buffers grow geometrically up to `limit` without doubling to 2× `limit`.
  #[test]
  fn extend_capped_never_doubles_past_limit() {
    let limit = 3_840_000usize; // 2 * 120s * 16 kHz = 15.36 MiB of f32
    let chunk = vec![0.25f32; 16_000];
    let mut buf = Vec::new();
    for _ in 0..(limit / chunk.len()) {
      extend_capped(&mut buf, &chunk, Some(limit));
    }
    assert_eq!(buf.len(), limit);
    assert!(buf.capacity() <= limit, "capacity {} exceeded limit {limit}", buf.capacity());
  }

  /// Upload concurrency gate admits up to `limit` holders and releases slots on drop.
  #[test]
  fn upload_gate_bounds_concurrency_and_releases() {
    let counter = AtomicUsize::new(0);
    let a = try_acquire_slot(&counter, 2).expect("slot 1");
    let b = try_acquire_slot(&counter, 2).expect("slot 2");
    assert!(try_acquire_slot(&counter, 2).is_none());
    drop(a);
    let _c = try_acquire_slot(&counter, 2).expect("slot released");
    assert!(try_acquire_slot(&counter, 2).is_none());
    drop((b, _c));
    assert_eq!(counter.load(Ordering::Relaxed), 0);
  }

  /// Only `1`, `true` or `yes`, any case, turn the opt-in on.
  #[test]
  fn batch_short_opt_in_is_strict() {
    for on in ["1", "true", "TRUE", " yes "] {
      assert!(batch_short(Some(on)), "{on}");
    }
    for off in ["", "0", "false", "off", "no", "on", "y", "2", "truee"] {
      assert!(!batch_short(Some(off)), "{off}");
    }
    assert!(!batch_short(None));
  }

  /// Clips with different language hints or hotwords never share one GPU batch.
  #[test]
  fn batch_separates_mismatched_language_or_hotwords() {
    let model = hub::lookup("moss-transcribe").unwrap();
    let mk = |key, samples| {
      let (done, _) = mpsc::sync_channel(1);
      ShortJob { model, key, samples, work: JobWork::Task(Box::new(|_| Ok(short_reply("")))), done }
    };
    let mut queue: VecDeque<_> = [
      mk(clip_key(Some("en"), &[]), 16_000),
      mk(clip_key(Some("ru"), &[]), 16_000),
      mk(clip_key(Some("en"), &["wavo"]), 16_000),
      mk(None, 16_000),
      mk(clip_key(Some("en"), &[]), 17_000),
    ]
    .into();
    let batch = take_batch(&mut queue);
    let lens: Vec<usize> = batch.iter().map(|j| j.samples).collect();
    assert_eq!(lens, vec![16_000, 17_000]);
    assert_eq!(queue.len(), 3, "mismatched lang, hotwords, and untagged task wait");
  }

  /// `run_group` calls the batch executor once for 2+ items and uses the single path for 1 item.
  #[test]
  fn run_group_batches_multiple_and_skips_for_single() {
    let batch_calls = AtomicUsize::new(0);
    let single_calls = AtomicUsize::new(0);

    let (tx0, rx0) = mpsc::sync_channel(1);
    run_group(
      vec![("solo", tx0)],
      |item| {
        single_calls.fetch_add(1, Ordering::Relaxed);
        Ok(short_reply(item))
      },
      |_| {
        batch_calls.fetch_add(1, Ordering::Relaxed);
        vec![]
      },
    );
    assert_eq!(rx0.recv().unwrap().unwrap().note, "solo");
    assert_eq!(single_calls.load(Ordering::Relaxed), 1);
    assert_eq!(batch_calls.load(Ordering::Relaxed), 0);

    let (tx1, rx1) = mpsc::sync_channel(1);
    let (tx2, rx2) = mpsc::sync_channel(1);
    let (tx3, rx3) = mpsc::sync_channel(1);
    run_group(
      vec![("a", tx1), ("b", tx2), ("c", tx3)],
      |_| {
        single_calls.fetch_add(1, Ordering::Relaxed);
        Ok(short_reply("bad"))
      },
      |items| {
        batch_calls.fetch_add(1, Ordering::Relaxed);
        assert_eq!(items.len(), 3);
        items.iter().map(|s| Ok(short_reply(s))).collect()
      },
    );
    assert_eq!(rx1.recv().unwrap().unwrap().note, "a");
    assert_eq!(rx2.recv().unwrap().unwrap().note, "b");
    assert_eq!(rx3.recv().unwrap().unwrap().note, "c");
    assert_eq!(single_calls.load(Ordering::Relaxed), 1);
    assert_eq!(batch_calls.load(Ordering::Relaxed), 1);
  }

  /// If the worker exits via panic, `WorkerGuard` frees the lane and fails every queued caller.
  #[test]
  fn worker_guard_releases_lane_and_drains_queue_on_unwind() {
    let batcher = Arc::new(ShortBatcher::new(true));
    let (job, rx) = short_job(short_model(), 16_000);
    {
      let mut lane = batcher.lane.lock().unwrap();
      lane.running = true;
      lane.queue.push_back(job);
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
      let _guard = WorkerGuard { batcher: &batcher, active: true };
      panic!("simulated worker panic");
    }));
    assert!(res.is_err());
    let lane = batcher.lane.lock().unwrap();
    assert!(!lane.running, "lane must be released on unwind");
    assert!(lane.queue.is_empty(), "queued callers must be drained");
    drop(lane);
    let Err(err) = rx.recv().unwrap() else { panic!("expected 500 error") };
    assert_eq!(err.status, 500);
  }

  /// `run_value` holds the lane only during the GPU step and releases it before post-processing.
  #[test]
  fn run_value_releases_lane_before_post_processing() {
    let batcher = Arc::new(ShortBatcher::new(true));
    let model = short_model();
    let seen = Arc::new(Mutex::new(Vec::new()));

    let probe = Arc::clone(&batcher);
    let log = Arc::clone(&seen);
    let value = batcher
      .run_value(model, 16_000, move |_| {
        let running = probe.lane.lock().unwrap().running;
        log.lock().unwrap().push(("gpu1", running));
        Ok(42usize)
      })
      .unwrap();
    assert_eq!(value, 42);

    let running = batcher.lane.lock().unwrap().running;
    seen.lock().unwrap().push(("cpu", running));

    let probe = Arc::clone(&batcher);
    let log = Arc::clone(&seen);
    let reply = batcher
      .run(model, 16_000, move |_| {
        let running = probe.lane.lock().unwrap().running;
        log.lock().unwrap().push(("gpu2", running));
        Ok(short_reply("done"))
      })
      .unwrap();
    assert_eq!(reply.note, "done");
    assert!(!batcher.lane.lock().unwrap().running);
    assert_eq!(*seen.lock().unwrap(), vec![("gpu1", true), ("cpu", false), ("gpu2", true)]);

    let err =
      batcher.run_value::<usize>(model, 16_000, |_| Err(fail(500, "diarizing: boom"))).unwrap_err();
    assert_eq!(err, fail(500, "diarizing: boom"));
    assert!(!batcher.lane.lock().unwrap().running);

    let panicked = batcher.run_value::<usize>(model, 16_000, |_| panic!("boom")).unwrap_err();
    assert_eq!(panicked, fail(500, "wavo panicked"));
    assert!(!batcher.lane.lock().unwrap().running);
  }
}
