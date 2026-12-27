// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! `wavo`: speech to text with models pulled by name into the Hugging Face cache.

/// `println!` that returns the error instead of panicking, as on a closed pipe (`wavo ls | head`).
macro_rules! out {
  ($($arg:tt)*) => {
    std::io::Write::write_fmt(&mut std::io::stdout(), format_args!("{}\n", format_args!($($arg)*)))
  };
}

mod audio;
#[cfg(test)]
mod cue_check;
mod debug;
mod eval_cli;
mod http;
mod lid;
mod metrics;
mod models;
mod output;
mod review_tags;
mod serve;
mod split;
mod subtitles;
mod translate;

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use indicatif::{MultiProgress, ProgressBar, ProgressFinish, ProgressStyle};
use wavo::hub::{self, Hub, MODELS};
use wavo::{Backend, PrepareStep};

const USAGE: &str = "\
Usage: wavo COMMAND ...

Commands:
  run [MODEL] AUDIO [OPTIONS]  transcribe AUDIO with MODEL (parakeet-ultra)
  translate [TEXT...] [OPTS]   translate text or stdin offline
  pull MODEL...                download models, by name or Hugging Face link
  list                         list downloaded models
  rm MODEL                     delete a downloaded model
  bench MODEL AUDIO [OPTIONS]  time loading MODEL and transcribing AUDIO
  serve [MODEL...] [OPTIONS]   serve models over OpenAI's transcription API
  eval-translation [PRED]      validate or score the RU-EN smoke fixture
  devices                      list the GPUs, numbered for --device
  debug                        print the system and its GPUs for a bug report
  help COMMAND                 a command's options, such as wavo help run
  help models                  the models MODEL names

Quick start:
  wavo AUDIO [OPTIONS]         wavo run AUDIO: transcribe with parakeet-ultra,
                               offering to download it first if it is missing

Models live in the Hugging Face cache (HF_HUB_CACHE or HF_HOME), shared with the
hf CLI. Only pull downloads, and run and serve a missing model after asking (or
with -y). With HF_TOKEN set, downloads get an account's higher rate limit. A
link to a GGUF on Hugging Face adds a custom model: see wavo help pull.

More: https://github.com/vladkens/wavo";

/// `--hotwords`, the same in `run` and `serve`.
const HOTWORDS: &str = "--hotwords";
/// Its lines in the help of `run` and `serve`.
const HOTWORDS_HELP: &str =
  "  --hotwords TERMS|@FILE       nudge the decoder toward TERMS (comma-separated)
                               or FILE's lines: names, jargon; repeatable.
                               Parakeet, GigaAM's RNN-T models, Qwen3-ASR and
                               MOSS take them, the others ignore them";
/// `--clean`'s lines in the help of `run`.
const CLEAN_HELP: &str =
  "  --clean                      a clean transcript, without fillers (um, uh),
                               repetitions and false starts: Cohere Transcribe
                               writes one, the others ignore it";

const RUN_HELP: &str = "\
Usage: wavo run [MODEL] AUDIO [OPTIONS]

Transcribes AUDIO with MODEL, parakeet-ultra by default: a name from wavo help
models, its full name, a custom model or its Hugging Face link (wavo help pull)
or a path to a .gguf file. AUDIO is wav, mp3, m4a, flac or ogg (Vorbis),
downmixed to mono and resampled to 16 kHz. nemotron-diarization prints who
speaks when instead (as text or --json), up to 8 speakers numbered from 1. wavo
AUDIO is wavo run AUDIO.

Options:
  --json                       print the text, its language and its tokens with
                               start times as JSON
  --srt                        print subtitles
  --segment SECS               split longer audio at pauses into parts of up to
                               SECS (25 for GigaAM, 30 for Whisper and
                               Moonshine, 35 for Cohere, 120 for MOSS, else 60;
                               0 for one pass, up to 37.5 s for GigaAM and 45 s
                               for Moonshine; at most 15 on the Neural Engine,
                               or 120 in 30 s chunks for MOSS)
  --language CODE              the language of the speech (en, he, ...) for
                               multilingual Whisper, Cohere, Qwen3-ASR and MOSS
                               models, instead of detecting it
  --channel mix|center|auto-center
                               multi-channel selection before resampling (mix):
                               mix averages channels, center picks FRONT_CENTER
                               if present and non-silent, auto-center falls
                               back to mix when dialogue is missing from center
  --separate PATH              separate soundtrack stems with a local dbs_tiger
                               GGUF before transcribing the speech stem
{hotwords}
{clean}
  --parakeet-recovery          retry missing sentences and stalled repetitions
                               on Parakeet Ultra (off by default, no hotwords)
  --diarize                    tell who speaks with nemotron-diarization
                               (downloaded as MODEL is; MOSS reports its own
                               speakers without it): Speaker 1: ... lines,
                               the utterances in --json, cues split where the
                               speaker changes in --srt; not with Moonshine,
                               Cohere or Qwen3-ASR, which don't time their
                               words
  --cluster-speakers           merge returning speaker IDs across scenes with
                               redimnet2-plus on the selected backend
                               (downloaded as MODEL is; with MOSS or --diarize)
  --vad                        transcribe only the speech gigaam-vad finds
                               (downloaded as MODEL is), in parts of up to
                               --segment, instead of cutting at quiet moments:
                               for meetings and recordings with long pauses
  --translate-to CODE          translate non-target utterances/cues into CODE
                               (en, ru, es, ...) after transcribing, keeping
                               speaker IDs, timings and acoustic events
  --translate-model MODEL      translation model for --translate-to
                               (index-translate-2b)
  --glossary TERMS|@FILE       terminology pairs (SRC=DST or SRC->DST) for
                               --translate-to; repeatable
  -y, --yes                    download a missing model without asking
  --backend auto|gpu|ane|cpu   where the encoder runs: auto (the default) takes
                               the Neural Engine for Parakeet, GigaAM and
                               cohere-v2-nano once wavo pull prepared them on a
                               Mac, the CPU without a hardware GPU, else the GPU
  --device auto|N|NAME         the GPU to run on: its number in wavo devices or
                               part of its name, ignoring case (the first that
                               matches); auto: wavo's default GPU (0 in wavo
                               devices), or the Neural Engine as --backend picks";

const TRANSLATE_HELP: &str = "\
Usage: wavo translate [TEXT...] [OPTIONS]

Translates TEXT (or stdin when omitted) offline with a local GGUF translation
model (index-translate-2b by default).

Options:
  --to CODE                    target language code (en)
  --from CODE                  optional source language code (ru, es, ja, ...)
  --model MODEL                model name or .gguf path (index-translate-2b)
  --context TEXT               prior dialogue context for disambiguation
  --glossary TERMS|@FILE       terminology pairs (SRC=DST or SRC->DST);
                               repeatable
  -y, --yes                    download a missing model without asking
  --backend auto|gpu|cpu       where the translator runs (auto)
  --device auto|N|NAME         the GPU to run on, as in wavo run";

const EVAL_TRANSLATION_HELP: &str = "\
Usage: wavo eval-translation [PREDICTIONS] [OPTIONS]

Validates scripts/translation/eval-v1.tsv (or --fixture PATH), or scores a
prediction TSV (columns id, ru, en) with pure-Rust corpus chrF.

Options:
  --fixture PATH               the reference TSV (the smoke fixture)
  --metrics                    also print chrF, chrF++, macro chrF, BLEU and
                               readability for ru→en, en→ru and combined
  --smooth-bleu                floor zero-match BLEU orders in --metrics
  --srt FILE                   print readability and CPS of FILE's cues, alone
                               or with a prediction TSV
  --tags                       print each error tag's count for ru→en and
                               en→ru (labels only, never dialogue text)";

const SERVE_HELP: &str = "\
Usage: wavo serve [MODEL...] [OPTIONS]

Serves the models (parakeet-ultra by default) over OpenAI's transcription API;
the first is the default for names wavo doesn't know (or language routes them).
MODEL is a name from wavo help models, or a custom model or its link (wavo help
pull).

Options:
  --host ADDR                  the address to listen on (127.0.0.1)
  --port PORT                  the port to listen on (8000)
  --api-key KEY                require `Authorization: Bearer KEY` (or set
                               WAVO_API_KEY)
{hotwords};
                               for each request without a hotwords field
  --clean                      clean transcripts, as in wavo run, for each
                               request without a clean field
  --vad                        cut every request's audio with gigaam-vad, as
                               wavo run --vad does
  --cluster-speakers           merge returning speaker IDs across scenes with
                               redimnet2-plus on the selected backend for
                               diarized requests
  --separator PATH             dbs_tiger separator GGUF for separate=true
                               (loaded lazily on first request)
  --aligner PATH               qwen3_forced_aligner GGUF for
                               POST /v1/audio/alignments (loaded lazily)
  --translate-model MODEL      translator for POST /asr?task=translate
                               (index-translate-2b; loaded on first request)
  --backend auto|gpu|ane|cpu   where the encoder runs, as in wavo run
  --device auto|N|NAME         the GPU every model runs on, as in wavo run,
                               chosen at start
  --unload-after DURATION      free a model's memory after DURATION without
                               requests (30s, 10m, 1h; 0 right after they
                               stop); its next request loads it again. Without
                               it, the models given stay loaded
  -y, --yes                    download missing models without asking

POST /v1/audio/transcriptions takes OpenAI's fields file, model, language and
response_format (json, text, srt, vtt, verbose_json, diarized_json), {field}:
terms separated by commas or line breaks, which replace --hotwords (empty for
none), clean, true or false, which replaces --clean, vad, true or false, which
replaces --vad, diarize, true or false (also implied by diarized_json; MOSS
uses its own speakers without nemotron-diarization), channel (mix, center,
auto-center; auto-center adds channel_selection to verbose_json and
diarized_json), separate (true or false, needs --separator; adds separation to
verbose_json and diarized_json), and window_ms (in milliseconds) or segment (in
seconds; 0 for one pass). With language and no
model (or model=auto), wavo picks a downloaded model that transcribes it. GET
/v1/models lists the downloaded models in OpenAI's format, GET /models their
capabilities, GET /health the GPU and the loaded models. A downloaded model not
listed loads on first use, one at a time; so does nemotron-diarization for
diarized_json or diarize=true, unless listed (then it is downloaded as the
others are), and gigaam-vad for vad=true. POST /asr, POST /detect-language and
GET /status answer as whisper-asr-webservice does, for Bazarr's subtitles, with
--hotwords, --clean and --vad by default; POST /asr also accepts
task=translate (target in to=en, keeping language= as the ASR hint),
output=verbose_json|diarized_json and query params model, {field}, clean, vad,
diarize, channel, separate, glossary, window_ms and segment.

Both transcription routes accept parakeet_recovery=true for Parakeet Ultra.
Send it before file or in the /asr query. It retries likely gaps and stalled
repetitions. Omit hotwords or send an empty value to clear server defaults.

For diarized_json, set include_embeddings=true before file on
/v1/audio/transcriptions or in the /asr query. This clusters speakers with
redimnet2-plus (must be downloaded) and returns embedding_model,
embedding_revision (the pinned model commit), and speakers (each with its
segment speaker ID, merged stats, embedding or null, and constituent members).
Compare vectors only when the model and revision match.

POST /v1/audio/transcriptions also accepts speaker_context before file (up to
1 MiB JSON, requires response_format=diarized_json, implies
include_embeddings=true). An empty object bootstraps, or version 1 with optional
embedding_model, embedding_revision (required when voices is non-empty),
voices (max 256), characters (max 512, unassociated guests allowed), and
associations (max 512, status confirmed|rejected|proposed). Each speaker then
includes match (voice_id, cosine, second_cosine, margin, abstain_reason,
character_id, name, association_status), top-level proposed_updates lists
conservative enrollment proposals, and proposed_associations lists conservative
character-name proposals from self-introductions without modifying the input
dictionary.

POST /v1/audio/alignments requires --aligner PATH and takes multipart fields
language=en, words (JSON array of original whitespace-delimited tokens, max 512,
sent before file), and file (mono 16 kHz PCM16 WAV, <= 60 s). It returns
{\"model\": \"<basename>\", \"words\": [{\"word\": \"...\", \"start_ms\": 0,
\"end_ms\": 300}, ...]} in request order with clip-relative times (or empty
words on silence). GET /health includes \"aligner\": \"<basename>\" when
--aligner is configured.";

const PULL_HELP: &str = "\
Usage: wavo pull MODEL...

Downloads models into the Hugging Face cache. MODEL is a name below, or a link
to a GGUF of a family wavo runs on Hugging Face, a custom model, such as a
fine-tune: https://huggingface.co/OWNER/REPO, with /tree/REV, /blob/REV/FILE or
/resolve/REV/FILE; or OWNER/REPO and OWNER/REPO/FILE. wavo reads each file's
header first, says what it is or why it can't run it, and downloads the one
model of the link (name the FILE of a repository with several). A custom model
is OWNER/REPO/FILE in run, serve, list and rm, or OWNER/REPO while the cache has
no other model of that repository; HF_TOKEN opens private and gated ones.
";

const BENCH_HELP: &str = "\
Usage: wavo bench MODEL [AUDIO] [OPTIONS]

Loads MODEL, runs AUDIO (or built-in lines for translation models) once and
then N more times (10), and prints the load, the first call, and the median
and fastest of the others in milliseconds.

Options:
  -n N                         number of warm calls (10)
  --batch B|auto               batch size for translation models, or auto to
                               sweep 1..16 and print the fastest batch size
  --backend auto|gpu|ane|cpu   where the model runs, as in wavo run
  --device auto|N|NAME         the GPU to run on, as in wavo run";

/// The help of `topic`: a command, or `models`; `None` for the overview.
fn help(topic: Option<&str>) -> Result<String> {
  let models = || {
    let mut list = "Models, by name (or full name):".to_string();
    let width = MODELS.iter().map(|m| m.name.len()).max().unwrap_or(0);
    for m in MODELS {
      let full = if m.name == m.full_name { String::new() } else { format!(" ({})", m.full_name) };
      let line = format!("{:<width$}  {}  {}{full}", m.name, models::gb(m.size), models::about(m));
      list += &wrap(&line, 2, width + 13);
    }

    list
  };
  let hotwords =
    |text: &str| text.replace("{hotwords}", HOTWORDS_HELP).replace("{clean}", CLEAN_HELP);
  Ok(match topic {
    None => USAGE.into(),
    Some("run") => hotwords(RUN_HELP),
    Some("translate") => TRANSLATE_HELP.into(),
    Some("eval-translation") => EVAL_TRANSLATION_HELP.into(),
    Some("serve") => hotwords(SERVE_HELP).replace("{field}", serve::HOTWORDS_FIELD),
    Some("bench") => BENCH_HELP.into(),
    Some("models") => models(),
    Some("pull") => format!("{PULL_HELP}\n{}", models()),
    Some(command @ ("list" | "ls" | "rm" | "devices" | "debug")) => {
      let command = if command == "ls" { "list" } else { command };
      let line = USAGE.lines().find(|l| l.trim_start().starts_with(command)).unwrap_or_default();
      let (usage, about) = line.trim().split_once("  ").unwrap_or_default();
      format!("Usage: wavo {usage}\n\n{}", about.trim())
    }
    Some(topic) => {
      bail!("no help for {topic}: try wavo help run, translate, serve, pull, bench or models")
    }
  })
}

/// `line` broken at spaces to fit 80 columns, after a line break: indented by `first`, the lines
/// it wraps onto by `rest`.
fn wrap(line: &str, first: usize, rest: usize) -> String {
  let mut out = format!("\n{}", " ".repeat(first));
  let mut width = first;
  for (i, word) in line.split(' ').enumerate() {
    if i > 0 && width + 1 + word.chars().count() > 80 {
      out += &format!("\n{}", " ".repeat(rest));
      width = rest;
    } else if i > 0 {
      out.push(' ');
      width += 1;
    }

    out += word;
    width += word.chars().count();
  }

  out
}

fn main() -> ExitCode {
  let args: Vec<String> = std::env::args().skip(1).collect();
  match cli(&args.iter().map(String::as_str).collect::<Vec<_>>()) {
    Ok(()) => ExitCode::SUCCESS,
    Err(e) if broken_pipe(&e) => ExitCode::SUCCESS,
    Err(e) => {
      eprintln!("error: {e:#}");
      ExitCode::FAILURE
    }
  }
}

/// Whether `e` comes from a closed stdout, as in `wavo list | head`: a quiet exit then.
fn broken_pipe(e: &anyhow::Error) -> bool {
  let pipe = |x: &std::io::Error| x.kind() == std::io::ErrorKind::BrokenPipe;
  e.chain().any(|x| x.downcast_ref::<std::io::Error>().is_some_and(pipe))
}

/// Win over a file of the same name in `wavo FILE`.
const COMMANDS: &[&str] = &[
  "help",
  "run",
  "translate",
  "eval-translation",
  "pull",
  "list",
  "ls",
  "rm",
  "bench",
  "serve",
  "devices",
  "debug",
];

fn cli(args: &[&str]) -> Result<()> {
  // `wavo help run` and `wavo run --help`; `wavo AUDIO --help` is the overview.
  let topic = match args {
    ["help", topic] if !topic.starts_with('-') => Some(Some(*topic)),
    [] | ["help"] => Some(None),
    [command, ..] if args.iter().any(|a| matches!(*a, "-h" | "--help")) => {
      Some(COMMANDS.contains(command).then_some(*command).filter(|c| *c != "help"))
    }
    _ => None,
  };

  match args {
    _ if let Some(topic) = topic => out!("{}", help(topic)?)?,
    ["-V" | "--version"] => out!("wavo {}", env!("CARGO_PKG_VERSION"))?,
    ["run", args @ ..] => run(args)?,
    ["translate", args @ ..] => translate_cmd(args)?,
    ["eval-translation", args @ ..] => eval_translation_cmd(args)?,
    ["pull", names @ ..] if !names.is_empty() => pull(names)?,
    ["list" | "ls"] => list()?,
    ["rm", name] => rm(name)?,
    ["bench", model, opts @ ..] => {
      if let Some(first) = opts.first()
        && !first.starts_with('-')
      {
        bench(model, Some(first), &opts[1..])?;
      } else {
        bench(model, None, opts)?;
      }
    }
    ["serve", args @ ..] => serve::serve(args)?,
    ["devices"] => devices()?,
    ["debug"] => debug::print()?,
    // wavo AUDIO, also with run options first (wavo -y AUDIO), and whatever looks like a file,
    // so that a mistyped one fails as missing
    [arg, ..] if arg.starts_with('-') || !COMMANDS.contains(arg) && file_like(arg) => run(args)?,
    ["pull"] => bail!("usage: wavo pull MODEL..."),
    ["rm", ..] => bail!("usage: wavo rm MODEL"),
    ["bench", ..] => bail!(BENCH),
    [command @ ("list" | "ls" | "devices" | "debug"), ..] => bail!("usage: wavo {command}"),
    [arg, ..] if hub::lookup(arg).is_ok() => {
      bail!("{arg} is a model, not a command; to transcribe with it: wavo run {}", args.join(" "))
    }
    _ => bail!("unknown command: wavo {}; see wavo --help", args.join(" ")),
  }
  Ok(())
}

/// Whether `arg` names a file: an existing one, a path or a name with an audio extension.
fn file_like(arg: &str) -> bool {
  Path::new(arg).is_file() || arg.contains(['/', '\\']) || audio_like(arg)
}

/// Whether `arg` ends in an audio extension.
fn audio_like(arg: &str) -> bool {
  const AUDIO: &[&str] = &["wav", "mp3", "m4a", "mp4", "aac", "flac", "ogg", "oga", "opus"];
  let ext = Path::new(arg).extension().and_then(|e| e.to_str()).unwrap_or_default();
  AUDIO.iter().any(|a| a.eq_ignore_ascii_case(ext))
}

/// Whether a command may download a model that isn't in the cache.
#[derive(Clone, Copy, PartialEq)]
enum Download {
  Never,
  /// After the person agrees at a prompt, when stdin and stderr are terminals.
  Ask,
  Yes,
}

/// A model by name or link, downloaded when `download` allows, or a `.gguf` path.
fn model_path(arg: &str, download: Download, on: Backend) -> Result<PathBuf> {
  let hub = hub_for(on);
  let e = match hub.resolve(arg) {
    Ok(path) => return Ok(path),
    Err(e) => e,
  };

  // A known name that `resolve` didn't find is not downloaded; a link, when it may be, is read
  // from the Hub first.
  let (m, key) = match hub.lookup(arg) {
    Ok(m) => (m, arg.to_string()),
    Err(x) if missing(&x) => {
      ensure!(!local(arg), "{arg}: no such file");
      match download {
        Download::Yes => found(&hub, arg)?,
        Download::Ask if interactive() => found(&hub, arg)?,
        // A pull prints the file of the commit it read, also for a tag, which only the Hub pins.
        Download::Ask => bail!("{e}; run: wavo pull {arg} and use the file it prints, or add -y"),
        Download::Never => bail!("{e}; run: wavo pull {arg} and use the file it prints"),
      }
    }
    Err(_) => return Err(e.into()),
  };
  model_file(&hub, m, &key, download)
}

/// Whether `e` is that of a model not in the cache.
fn missing(e: &wavo::Error) -> bool {
  matches!(e, wavo::Error::Io(x) if x.kind() == std::io::ErrorKind::NotFound)
}

/// The cache, preparing for the Neural Engine after a download unless `--backend gpu` or `cpu` or
/// `--device` rule it out.
fn hub_for(on: Backend) -> Hub {
  Hub::new().prepare(!matches!(on, Backend::Gpu | Backend::GpuAt(_) | Backend::Cpu))
}

/// The file of `m` in the cache, found by the `key` `named` gives with it, else downloaded when
/// `download` allows: a custom model read from the Hub at the commit read, not another revision
/// of its file.
fn model_file(
  hub: &Hub,
  m: &'static hub::ModelInfo,
  key: &str,
  download: Download,
) -> Result<PathBuf> {
  if let Some(path) = hub.find(key) {
    return Ok(path);
  }

  let (name, size) = (m.name, models::gb(m.size));
  let question = format!("{name} is not downloaded ({size}). Download it now?");
  if download == Download::Yes || download == Download::Ask && ask(&question) {
    return pull_one(hub, m, &MultiProgress::new()).with_context(|| format!("pulling {name}"));
  }

  let pull = if m.custom() { key } else { name };
  bail!("{name} is not in {hub}; run: wavo pull {pull} ({size})")
}

/// Whether `arg` is a `.gguf` file in a folder here, such as a mistyped `models/sub/x.gguf`, rather
/// than one in a repository on the Hub.
fn local(arg: &str) -> bool {
  let folder = Path::new(arg).parent().filter(|p| !p.as_os_str().is_empty());
  arg.ends_with(".gguf") && folder.is_some_and(Path::is_dir)
}

/// Whether stdin and stderr are terminals, where `ask` asks; never in tests, which neither ask
/// nor read the Hub.
fn interactive() -> bool {
  use std::io::IsTerminal;
  !cfg!(test) && std::io::stdin().is_terminal() && std::io::stderr().is_terminal()
}

/// Asks on stderr, yes by default. No without a terminal on stdin and stderr, so a script never
/// waits on it, and on EOF (Ctrl-D).
fn ask(question: &str) -> bool {
  use std::io::stdin;
  if !interactive() {
    return false;
  }
  eprint!("{question} [Y/n] ");
  let mut answer = String::new();
  if !matches!(stdin().read_line(&mut answer), Ok(1..)) {
    eprintln!();
    return false;
  }
  matches!(answer.trim().to_lowercase().as_str(), "" | "y" | "yes")
}

fn load(path: &Path, backend: Backend) -> Result<wavo::Model> {
  // A GPU this user may not open, as in a container without --group-add: once, not per load.
  #[cfg(target_os = "linux")]
  if backend != Backend::Cpu {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| debug::denied().into_iter().for_each(|w| eprintln!("warning: {w}")));
  }

  wavo::Model::load_with(path, backend).with_context(|| format!("loading {}", path.display()))
}

/// The value of `--backend`.
fn backend(arg: Option<&&str>) -> Result<Backend> {
  Ok(match arg.copied() {
    Some("auto") => Backend::Auto,
    Some("gpu") => Backend::Gpu,
    Some("ane") => Backend::NeuralEngine,
    Some("cpu") => Backend::Cpu,
    _ => bail!("--backend takes auto, gpu, ane or cpu"),
  })
}

/// The value of `--channel`.
fn channel(arg: Option<&&str>) -> Result<audio::ChannelMode> {
  Ok(match arg.copied() {
    Some("mix") => audio::ChannelMode::Mix,
    Some("center") => audio::ChannelMode::Center,
    Some("auto-center") => audio::ChannelMode::AutoCenter,
    _ => bail!("--channel takes mix, center or auto-center"),
  })
}

/// The backend for `--backend` and `--device`: a device other than `auto` is a GPU of
/// `wavo::devices()`, by its number there, or the first whose name contains it. The GPUs of the
/// first API come first: DX12's are listed only when none of those matches.
fn target(on: Backend, device: Option<&str>) -> Result<Backend> {
  let Some(arg) = device.filter(|d| !d.eq_ignore_ascii_case("auto")) else { return Ok(on) };
  ensure!(
    on != Backend::NeuralEngine,
    "--device picks a GPU, and --backend ane runs on the Neural Engine: drop one of them"
  );
  ensure!(on != Backend::Cpu, "--device picks a GPU, and --backend cpu runs on the CPU: drop one");
  let name = |d: &wavo::Device| d.name.to_lowercase().contains(&arg.to_lowercase());
  let find = |gpus: &[wavo::Device]| match arg.parse::<usize>() {
    Ok(i) => (i < gpus.len()).then_some(i),
    Err(_) => gpus.iter().position(name),
  };
  if let Some(i) = find(&wavo::first_gpus().context("listing the GPUs")?) {
    return Ok(Backend::GpuAt(i));
  }

  let gpus = gpus()?;
  let Some(i) = find(&gpus) else {
    bail!(
      "no GPU matches --device {arg}; choose auto, a number or part of a name:\n{}",
      numbered(&gpus)
    )
  };

  Ok(Backend::GpuAt(i))
}

/// Adds the terms of a `--hotwords` value, `a,b` or `@FILE` with one per line, to `terms`.
fn hotwords(arg: Option<&&str>, terms: &mut Vec<String>) -> Result<()> {
  let arg =
    arg.context("--hotwords takes terms separated by commas, or @FILE with one per line")?;
  let text = match arg.strip_prefix('@') {
    Some(path) => std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?,
    None => arg.replace(',', "\n"),
  };

  add_terms(terms, &text);
  Ok(())
}

/// Adds the lines of `text` to `terms`, each once.
fn add_terms(terms: &mut Vec<String>, text: &str) {
  for term in text.trim_start_matches('\u{feff}').lines().map(str::trim) {
    if !term.is_empty() && !terms.iter().any(|t| t == term) {
      terms.push(term.to_string());
    }
  }
}

/// The value of `--device`.
fn device<'a>(arg: Option<&&'a str>) -> Result<&'a str> {
  let arg = arg.copied().filter(|a| !a.is_empty());
  arg.context("--device takes auto, a number from wavo devices or part of a GPU's name")
}

/// The GPUs of `wavo::devices()`, which lists the Neural Engine last.
fn gpus() -> Result<Vec<wavo::Device>> {
  let mut devices = wavo::devices().context("listing the GPUs")?;
  devices.retain(|d| d.kind != wavo::DeviceKind::NeuralEngine);
  Ok(devices)
}

/// The GPUs, one per line with its number for `--device`; the first is `--device auto`'s.
fn numbered(gpus: &[wavo::Device]) -> String {
  let line = |(i, d)| format!("{i:>3}  {d}{}", if i == 0 { "  (auto)" } else { "" });
  gpus.iter().enumerate().map(line).collect::<Vec<_>>().join("\n")
}

/// `wavo devices`: the GPUs, then the Neural Engine, which `--backend ane` takes.
fn devices() -> Result<()> {
  let devices = wavo::devices().context("listing the GPUs")?;
  let (gpus, ane): (Vec<_>, Vec<_>) =
    devices.into_iter().partition(|d| d.kind != wavo::DeviceKind::NeuralEngine);
  out!("{}", numbered(&gpus))?;
  for d in ane {
    out!("  -  {d}  (--backend ane)")?;
  }

  Ok(())
}

/// The diarization model of `--diarize`.
const DIARIZER: &str = "nemotron-diarization";
/// The voice activity detector of `--vad`.
const DETECTOR: &str = "gigaam-vad";
/// The speaker-embedding model of `--cluster-speakers`.
const CLUSTERER: &str = "redimnet2-plus";

fn load_translator(path: &Path, backend: Backend) -> Result<wavo::Translator> {
  let on = if backend == Backend::NeuralEngine { Backend::Gpu } else { backend };
  wavo::Translator::load_with(path, on).with_context(|| format!("loading {}", path.display()))
}

/// Options shared by `run`, `translate` and `bench`: `--backend`, `--device`, and (for `run` and
/// `translate`) `--glossary` and `-y`/`--yes`.
struct CommonOpts<'a> {
  backend: Backend,
  device: Option<&'a str>,
  download: Download,
  glossary: Vec<(String, String)>,
}

impl Default for CommonOpts<'_> {
  fn default() -> Self {
    Self { backend: Backend::Auto, device: None, download: Download::Ask, glossary: Vec::new() }
  }
}

impl<'a> CommonOpts<'a> {
  /// Consumes `--backend` or `--device`, returning `Ok(true)` when handled.
  fn parse_backend(&mut self, arg: &str, args: &mut std::slice::Iter<'_, &'a str>) -> Result<bool> {
    match arg {
      "--backend" => self.backend = backend(args.next())?,
      "--device" => self.device = Some(device(args.next())?),
      _ => return Ok(false),
    }
    Ok(true)
  }

  /// Consumes `--backend`, `--device`, `--glossary` or `-y`/`--yes`, returning `Ok(true)` when
  /// handled.
  fn parse_run_or_translate(
    &mut self,
    arg: &str,
    args: &mut std::slice::Iter<'_, &'a str>,
  ) -> Result<bool> {
    if self.parse_backend(arg, args)? {
      return Ok(true);
    }
    match arg {
      "--glossary" => {
        let raw = args.next().context("--glossary takes SRC=DST pairs or @FILE")?;
        translate::parse_glossary(raw, &mut self.glossary)?;
      }
      "-y" | "--yes" => self.download = Download::Yes,
      _ => return Ok(false),
    }
    Ok(true)
  }

  fn target(&self) -> Result<Backend> {
    target(self.backend, self.device)
  }
}

fn translate_cmd(args: &[&str]) -> Result<()> {
  const USAGE: &str = "usage: wavo translate [TEXT...] [--to CODE] [--from CODE] [--model MODEL] \
                       [--context TEXT] [--glossary TERMS|@FILE] [--backend B] [--device D] [-y]";
  wavo::cli_user_initiated_qos();
  let (mut model, mut from, mut to, mut context) = (models::DEFAULT_TRANSLATOR, None, "en", None);
  let mut common = CommonOpts::default();
  let mut parts = Vec::new();
  let mut args = args.iter();
  while let Some(&arg) = args.next() {
    if common.parse_run_or_translate(arg, &mut args)? {
      continue;
    }
    match arg {
      "--model" => model = args.next().context("--model takes a name or .gguf path")?,
      "--from" => from = Some(*args.next().context("--from takes a language code")?),
      "--to" => to = args.next().context("--to takes a language code")?,
      "--context" => context = Some(*args.next().context("--context takes text")?),
      _ if arg.starts_with('-') => bail!("unknown option {arg}\n{USAGE}"),
      _ => parts.push(arg),
    }
  }
  let text = if parts.is_empty() {
    let mut buf = String::new();
    std::io::Read::read_to_string(&mut std::io::stdin(), &mut buf)?;
    buf
  } else {
    parts.join(" ")
  };
  let on = common.target()?;
  ensure!(
    on != Backend::NeuralEngine,
    "translation models run on the GPU or CPU, not --backend ane"
  );
  if text.trim().is_empty() {
    return Ok(());
  }
  let path = model_path(model, common.download, on)?;
  let tr = load_translator(&path, on)?;
  let mut opts = wavo::TranslateOptions::new(to).glossary(common.glossary);
  if let Some(s) = from {
    opts = opts.source(s);
  }
  if let Some(c) = context {
    opts = opts.context(c);
  }
  let translated = tr.translate_with(&text, &opts)?;
  out!("{translated}")?;
  Ok(())
}

/// A `id\tru\ten` TSV: id -> (ru, en).
type TsvRows = std::collections::HashMap<String, (String, String)>;

/// The options of `wavo eval-translation`.
#[derive(Debug, Default, PartialEq)]
struct EvalArgs {
  fixture: Option<PathBuf>,
  predictions: Option<PathBuf>,
  metrics: bool,
  smooth_bleu: bool,
  srt: Option<PathBuf>,
  tags: bool,
}

/// `wavo eval-translation`'s arguments: one optional prediction TSV and its options.
fn parse_eval_args(args: &[&str]) -> Result<EvalArgs> {
  const USAGE: &str = "usage: wavo eval-translation [PREDICTIONS] [--fixture PATH] [--metrics] \
                       [--smooth-bleu] [--srt FILE] [--tags]";
  let mut parsed = EvalArgs::default();
  let mut args = args.iter();
  while let Some(&arg) = args.next() {
    match arg {
      "--fixture" => {
        parsed.fixture = Some(PathBuf::from(args.next().context("--fixture takes a path")?));
      }
      "--srt" => parsed.srt = Some(PathBuf::from(args.next().context("--srt takes a path")?)),
      "--metrics" => parsed.metrics = true,
      "--smooth-bleu" => parsed.smooth_bleu = true,
      "--tags" => parsed.tags = true,
      _ if arg.starts_with('-') => bail!("unknown option {arg}\n{USAGE}"),
      _ if parsed.predictions.is_none() => parsed.predictions = Some(PathBuf::from(arg)),
      _ => bail!(USAGE),
    }
  }
  ensure!(
    parsed.predictions.is_some() || (!parsed.metrics && !parsed.tags),
    "--metrics and --tags need a prediction TSV\n{USAGE}"
  );
  Ok(parsed)
}

fn eval_translation_cmd(args: &[&str]) -> Result<()> {
  const DEFAULT_FIXTURE: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/scripts/translation/eval-v1.tsv");
  let parsed = parse_eval_args(args)?;
  let fixture = parsed.fixture.clone().unwrap_or_else(|| PathBuf::from(DEFAULT_FIXTURE));
  match &parsed.predictions {
    // --srt alone needs no fixture.
    None if parsed.srt.is_none() => {
      let n = translate::check_fixture(&fixture)?;
      out!("{}: {n} examples valid", fixture.display())?;
    }
    None => {}
    // The classic output, as before the extra flags.
    Some(pred) if !parsed.metrics && !parsed.tags => {
      let s = translate::score_chrf(&fixture, pred)?;
      out!("ru→en chrF: {:.2}", s.ru_en)?;
      out!("en→ru chrF: {:.2}", s.en_ru)?;
      out!("combined chrF: {:.2}", s.combined)?;
    }
    Some(pred) => {
      let fixtures = translate::read_tsv(&fixture)?;
      let predictions = translate::read_tsv(pred)?;
      let rows = matched_rows(&fixtures, &predictions)?;
      if parsed.metrics {
        let ru_en: Vec<(&str, &str)> = rows.iter().map(|r| (r.en_ref, r.en_pred)).collect();
        let en_ru: Vec<(&str, &str)> = rows.iter().map(|r| (r.ru_ref, r.ru_pred)).collect();
        let combined: Vec<(&str, &str)> = ru_en.iter().chain(&en_ru).copied().collect();
        for (label, pairs) in [("ru→en", &ru_en), ("en→ru", &en_ru), ("combined", &combined)] {
          let report = eval_cli::evaluate_pairs(pairs, parsed.smooth_bleu);
          out!("{}", eval_cli::format_report(label, &report))?;
        }
      }
      if parsed.tags {
        let ru_en: Vec<(&str, &str)> = rows.iter().map(|r| (r.ru_ref, r.en_pred)).collect();
        let en_ru: Vec<(&str, &str)> = rows.iter().map(|r| (r.en_ref, r.ru_pred)).collect();
        out!("ru→en tags")?;
        out!("{}", tag_summary("ru-en", &ru_en))?;
        out!("en→ru tags")?;
        out!("{}", tag_summary("en-ru", &en_ru))?;
      }
    }
  }
  if let Some(path) = &parsed.srt {
    let srt =
      std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    out!("{}", readability_summary(&eval_cli::readability_from_srt(&[], &srt)))?;
  }
  Ok(())
}

/// One matched row: the fixture's references and the prediction's hypotheses.
struct EvalRow<'a> {
  ru_ref: &'a str,
  en_ref: &'a str,
  ru_pred: &'a str,
  en_pred: &'a str,
}

/// The rows of `fixture` and `predictions` by id, sorted: both must name the same ids.
fn matched_rows<'a>(fixture: &'a TsvRows, predictions: &'a TsvRows) -> Result<Vec<EvalRow<'a>>> {
  let mut missing: Vec<&str> =
    fixture.keys().filter(|k| !predictions.contains_key(*k)).map(String::as_str).collect();
  let mut unexpected: Vec<&str> =
    predictions.keys().filter(|k| !fixture.contains_key(*k)).map(String::as_str).collect();
  missing.sort_unstable();
  unexpected.sort_unstable();
  ensure!(
    missing.is_empty() && unexpected.is_empty(),
    "prediction IDs differ: missing={missing:?}, unexpected={unexpected:?}"
  );
  let mut ids: Vec<&str> = fixture.keys().map(String::as_str).collect();
  ids.sort_unstable();
  Ok(
    ids
      .into_iter()
      .map(|id| {
        let (ru_ref, en_ref) = &fixture[id];
        let (ru_pred, en_pred) = &predictions[id];
        EvalRow {
          ru_ref: ru_ref.as_str(),
          en_ref: en_ref.as_str(),
          ru_pred: ru_pred.as_str(),
          en_pred: en_pred.as_str(),
        }
      })
      .collect(),
  )
}

/// Every error tag, in the order the summary lists them.
const ERROR_TAGS: [review_tags::ErrorTag; 7] = [
  review_tags::ErrorTag::EmptyOutput,
  review_tags::ErrorTag::DroppedNumber,
  review_tags::ErrorTag::AddedNumber,
  review_tags::ErrorTag::UntranslatedCopy,
  review_tags::ErrorTag::RepeatedSpan,
  review_tags::ErrorTag::PromptLeakage,
  review_tags::ErrorTag::NegationMismatch,
];

/// One `Label: N` line per tag over `(source, hypothesis)` pairs, in `ERROR_TAGS` order.
///
/// The tags carry identifiers and counts only, never dialogue text.
fn tag_summary(direction: &str, pairs: &[(&str, &str)]) -> String {
  let tagged: Vec<_> = pairs
    .iter()
    .enumerate()
    .map(|(i, &(source, hypothesis))| {
      review_tags::tag_translation(&i.to_string(), direction, "", source, hypothesis)
    })
    .collect();
  ERROR_TAGS
    .iter()
    .map(|tag| format!("{tag:?}: {}", tagged.iter().filter(|row| row.tags.contains(tag)).count()))
    .collect::<Vec<_>>()
    .join("\n")
}

/// The readability lines of `r`: cue counts, CPS percentiles and shares, no text.
fn readability_summary(r: &metrics::ReadabilityReport) -> String {
  format!(
    concat!(
      "cues: {}\n",
      "missing timing: {}\n",
      "length ratio: {:.2}\n",
      "cps p50: {:.2}\n",
      "cps p95: {:.2}\n",
      "over 17 cps: {:.2}\n",
      "over 20 cps: {:.2}\n",
      "over 42 cols: {:.2}\n",
      "over 2 lines: {:.2}",
    ),
    r.total_cues,
    r.missing_timing,
    r.length_ratio,
    r.cps_p50,
    r.cps_p95,
    r.over_17_cps,
    r.over_20_cps,
    r.over_42_cols,
    r.over_2_lines,
  )
}

fn run(args: &[&str]) -> Result<()> {
  const USAGE: &str = "usage: wavo run [MODEL] AUDIO [--json | --srt] [--segment SECS] \
                       [--language CODE] [--channel MODE] [--separate PATH] \
                       [--hotwords TERMS|@FILE] [--clean] [--parakeet-recovery] \
                       [--diarize] [--cluster-speakers] [--vad] [--translate-to CODE] \
                       [--translate-model MODEL] [--glossary TERMS|@FILE] [--backend B] \
                       [--device D] [-y]";

  wavo::cli_user_initiated_qos();

  let mut common = CommonOpts::default();
  let (mut format, mut segment, mut channel_mode, mut rest) = (None, None, None, Vec::new());
  let mut separate_path: Option<&str> = None;
  let (mut diarize, mut cluster_speakers, mut vad) = (false, false, false);
  let (mut translate_to, mut translate_model) =
    (None::<String>, models::DEFAULT_TRANSLATOR.to_string());
  let mut options = wavo::Options::default();

  let mut args = args.iter();
  while let Some(&arg) = args.next() {
    if common.parse_run_or_translate(arg, &mut args)? {
      continue;
    }
    match arg {
      HOTWORDS => hotwords(args.next(), &mut options.hotwords)?,
      "--translate-to" if translate_to.is_none() => {
        let code = args.next().context("--translate-to takes a code such as en or ru")?;
        translate_to = Some(code.to_string());
      }
      "--translate-model" => {
        let m = args.next().context("--translate-model takes a model name or .gguf path")?;
        translate_model = m.to_string();
      }

      "--json" | "--srt" if format.is_none() => format = Some(arg),
      "--json" | "--srt" if format != Some(arg) => bail!("--json and --srt: choose one"),
      "--segment" if segment.is_none() => {
        let secs = args.next().and_then(|s| s.parse::<u32>().ok()).filter(|&s| s == 0 || s >= 5);
        let secs =
          secs.context("--segment takes whole seconds: 0 for one pass, else at least 5")?;
        segment = Some(secs.saturating_mul(1000));
      }
      "--language" if options.language.is_none() => {
        let code = args.next().context("--language takes a code such as en or he")?;
        options.language = Some(code.to_string());
      }
      "--channel" if channel_mode.is_none() => channel_mode = Some(channel(args.next())?),
      "--separate" if separate_path.is_none() => {
        let p = args.next().context("--separate takes a path to a dbs_tiger .gguf file")?;
        ensure!(!p.is_empty(), "--separate takes a path to a dbs_tiger .gguf file");
        separate_path = Some(p);
      }

      "--clean" if !options.clean => options.clean = true,
      "--parakeet-recovery" if !options.parakeet_recovery => options.parakeet_recovery = true,
      "--diarize" if !diarize => diarize = true,
      "--cluster-speakers" if !cluster_speakers => cluster_speakers = true,
      "--vad" if !vad => vad = true,
      _ if arg.starts_with('-') => bail!("unknown or repeated option {arg}\n{USAGE}"),
      _ => rest.push(arg),
    }
  }
  let channel_mode = channel_mode.unwrap_or(audio::ChannelMode::Mix);

  let (model, audio) = match *rest {
    [arg] if hub::lookup(arg).is_ok() && !Path::new(arg).exists() => {
      bail!("no audio file given: wavo run {arg} AUDIO")
    }
    [audio] => (models::DEFAULT, audio),
    [model, audio] if !audio_like(model) => (model, audio),
    [audio, model] if !audio_like(model) => {
      bail!("the model comes first: wavo run {model} {audio}")
    }
    _ if rest.iter().filter(|a| audio_like(a)).count() > 1 => {
      bail!("wavo takes one audio file at a time: run it once per file")
    }
    _ => bail!(USAGE),
  };

  // Before anything is asked or downloaded.
  let on = common.target()?;
  let download = common.download;
  let meta = match std::fs::metadata(audio) {
    Err(e) if e.kind() == std::io::ErrorKind::NotFound => bail!("no such file: {audio}"),
    meta => meta.with_context(|| format!("reading {audio}"))?,
  };
  ensure!(!meta.is_dir(), "{audio}: a folder, not an audio file");

  // The model, from its name, the cache or a .gguf file's header, so that wrong options fail
  // before a download is offered; a link not downloaded yet, after it.
  let known = Hub::new().lookup(model).ok();
  if options.parakeet_recovery {
    ensure!(options.hotwords.is_empty(), "--parakeet-recovery cannot be used with --hotwords");
    ensure!(
      known.is_none_or(|m| m.name == "parakeet-ultra" || m.custom()),
      "--parakeet-recovery requires parakeet-ultra"
    );
  }
  let words = match known {
    Some(m) => models::supports_diarize(m),
    None => models::supports_diarize_path(Path::new(model)),
  };
  let model_role = match known {
    Some(m) => m._role(),
    None => models::role(Path::new(model)),
  };
  let diarizer = match model_role {
    models::ModelRole::Speech => false,
    models::ModelRole::Diarization => true,
    models::ModelRole::Vad => {
      bail!("{model} is a voice activity detector, used by --vad: wavo run AUDIO --vad");
    }
    models::ModelRole::SpeakerEmbedding => bail!(
      "{model} is a speaker embedding model, used by --cluster-speakers: \
       wavo run moss-transcribe AUDIO --cluster-speakers"
    ),
    models::ModelRole::Translation => {
      bail!("{model} is a text translation model: use wavo translate or --translate-to");
    }
    models::ModelRole::Separation => bail!(
      "{model} is a soundtrack separation model, used by --separate: \
       wavo run AUDIO --separate {model}"
    ),
  };
  if diarizer {
    ensure!(on != Backend::NeuralEngine, "{model} runs on the GPU or the CPU, not --backend ane");
    let plain = !diarize && !vad && segment.is_none() && translate_to.is_none();
    ensure!(
      plain && options.language.is_none() && options.hotwords.is_empty(),
      "--diarize, --vad, --segment, --language and {HOTWORDS} are for speech-to-text models; \
       {model} only tells who speaks when"
    );
    ensure!(
      separate_path.is_none(),
      "--separate is for speech-to-text models; {model} only tells who speaks when"
    );
    ensure!(format != Some("--srt"), "{model} prints its turns as text or --json, not --srt");
  }

  let timed = "--diarize needs the time of each word, which";
  let timed = format!("{timed} {model} doesn't give: use Parakeet, GigaAM, Whisper or MOSS");
  ensure!(!diarize || words, "{timed}");
  ensure!(
    !vad || segment != Some(0),
    "--segment 0 runs one pass, and --vad cuts the audio: drop one of them"
  );
  let separator = separate_path.map(|p| load_separator(Path::new(p), on)).transpose()?;
  let path = model_path(model, download, on)?;
  ensure!(!diarize || models::supports_diarize_path(&path), "{timed}");
  let native_speakers = known.is_some_and(hub::ModelInfo::speakers) || models::speakers(&path);
  let speakers = match diarize && !diarizer && !native_speakers {
    true => Some(model_path(DIARIZER, download, Backend::Gpu)?),
    false => None,
  };
  let detector = match vad {
    true => Some(model_path(DETECTOR, download, Backend::Gpu)?),
    false => None,
  };
  let clusterer_path = match cluster_speakers {
    true => {
      ensure!(
        diarize || native_speakers,
        "--cluster-speakers requires speaker labels: use MOSS or pass --diarize"
      );
      Some(model_path(CLUSTERER, download, Backend::Gpu)?)
    }
    false => None,
  };
  let translator_path = match translate_to.is_some() {
    true => Some(model_path(
      &translate_model,
      download,
      if on == Backend::NeuralEngine { Backend::Gpu } else { on },
    )?),
    false => None,
  };
  let bar = spinner(); // cleared on errors too
  bar.set_message("decoding the audio");
  let pcm = if let Some(sep) = separator {
    let sep_rate = sep.sample_rate();
    let selected = audio::read_at_rate_with_mode(audio, channel_mode, sep_rate)?;
    if let Some(note) = selected.selection.fallback_note() {
      bar.suspend(|| eprintln!("{note}"));
    }
    bar.set_message("separating soundtrack stems");
    let t_sep = Instant::now();
    let stems = sep.separate(&selected.pcm);
    let sep_ms = t_sep.elapsed().as_secs_f64() * 1e3;
    drop(selected);
    bar.suspend(|| eprintln!("{}", output::separation_summary(&stems, sep_ms, sep.device())));
    let [music, sfx, speech] = stems;
    drop((music, sfx));
    audio::resample_mono(&speech, sep_rate, 16_000)?
  } else if channel_mode == audio::ChannelMode::Mix {
    audio::read(audio)?
  } else {
    let selected = audio::read_with_mode(audio, channel_mode)?;
    if let Some(note) = selected.selection.fallback_note() {
      bar.suspend(|| eprintln!("{note}"));
    }
    selected.pcm
  };
  if diarizer {
    let turns = diarize_with(&path, on, &pcm, &bar)?;
    bar.finish_and_clear();
    if turns.is_empty() {
      eprintln!("no speech found in {audio}");
    }

    let text = output::turns(&turns, format == Some("--json"));
    return Ok(std::io::Write::write_all(&mut std::io::stdout(), text.as_bytes())?);
  }

  bar.set_message("loading the model");
  let model = load(&path, on)?;
  ensure!(
    !options.parakeet_recovery || model._supports_parakeet_recovery(),
    "--parakeet-recovery requires parakeet-ultra"
  );
  if let Some(warning) = model.device().warning() {
    bar.suspend(|| eprintln!("warning: {warning}"));
  }

  if let Some(path) = detector {
    bar.set_message("loading the voice activity detector");
    options.vad = Some(Arc::new(load_vad(&path, on)?));
  }

  bar.set_message("transcribing");
  let each = |done: usize, n| bar.set_message(format!("transcribing {}/{n}", (done + 1).min(n)));
  let (mut transcript, starts) = split::transcribe(&model, &pcm, segment, &options, each)?;
  let has_speakers = model.has_speakers();
  options.vad = None;
  drop(model);
  bar.finish_and_clear();
  // Silence or noise: not an error, so that a batch of files goes on.
  if transcript.text.is_empty() {
    eprintln!("no speech recognized in {audio}");
  }

  let mut utterances = match speakers {
    Some(diarizer) => {
      let bar = spinner();
      // On the GPU --device names, also when the model runs on the Neural Engine; on the CPU with
      // --backend cpu.
      let on = if on == Backend::NeuralEngine { Backend::Gpu } else { on };
      Some(transcript.utterances(&diarize_with(&diarizer, on, &pcm, &bar)?))
    }
    None if has_speakers && (diarize || cluster_speakers || format == Some("--json")) => {
      Some(transcript.utterances.clone())
    }
    None => None,
  };

  if let Some(cluster_path) = clusterer_path
    && let Some(u) = utterances.as_mut()
  {
    let bar = spinner();
    bar.set_message("loading the speaker embedding model");
    let embedder = load_clusterer(&cluster_path, on)?;
    bar.set_message("clustering speakers across scenes");
    embedder.relink_slice(&pcm, u, &mut transcript.events)?;
    bar.finish_and_clear();
  }

  let (ms, timed) = ((pcm.len() / 16) as u32, models::timed(&path));
  if let Some(u) = utterances.as_mut().filter(|_| !timed && !has_speakers) {
    output::stretch(u, ms);
  }

  let text = if let Some(target_lang) = translate_to.as_deref() {
    let tr_path = translator_path.as_deref().unwrap();
    let bar = spinner();
    bar.set_message("loading the translation model");
    let tr = load_translator(tr_path, on)?;
    bar.set_message(format!("translating to {target_lang}"));
    let had_utterances = utterances.is_some();
    if let Some(u) = utterances.take() {
      transcript.utterances = u;
    }
    let input_cues = if !transcript.utterances.is_empty() {
      Vec::new()
    } else if had_utterances {
      subtitles::speaker_cues(&transcript.tokens, &starts, &transcript.utterances, ms, timed)
    } else {
      subtitles::cues(&transcript.tokens, &starts, ms, timed)
    };
    let translated = translate::transcript(
      &transcript,
      &input_cues,
      &tr,
      target_lang,
      options.language.as_deref(),
      &common.glossary,
    )?;
    bar.finish_and_clear();
    transcript.text = translated.text;
    transcript.utterances = translated.utterances;
    let out_utts = (!transcript.utterances.is_empty()).then_some(transcript.utterances.as_slice());
    match (format, out_utts) {
      (Some("--json"), _) => output::json(&transcript, out_utts) + "\n",
      (Some(_), _) => subtitles::srt(&translated.cues),
      (None, Some(u)) if diarize => output::by_speaker(u),
      (None, _) if transcript.text.is_empty() => String::new(),
      (None, _) => format!("{}\n", transcript.text),
    }
  } else {
    let tokens = &transcript.tokens;
    match (format, &utterances) {
      (Some("--json"), _) => output::json(&transcript, utterances.as_deref()) + "\n",
      (Some(_), Some(u)) if has_speakers => subtitles::srt(&subtitles::utterance_cues(u)),
      (Some(_), None) if has_speakers && !transcript.utterances.is_empty() => {
        subtitles::srt(&subtitles::utterance_cues(&transcript.utterances))
      }
      (Some(_), Some(u)) => subtitles::srt(&subtitles::speaker_cues(tokens, &starts, u, ms, timed)),
      (Some(_), None) => subtitles::srt(&subtitles::cues(tokens, &starts, ms, timed)),
      (None, Some(u)) if u.is_empty() && !transcript.text.is_empty() => {
        format!("{}\n", transcript.text)
      }
      (None, Some(u)) => output::by_speaker(u),
      (None, None) if transcript.text.is_empty() => String::new(),
      (None, None) => format!("{}\n", transcript.text),
    }
  };
  Ok(std::io::Write::write_all(&mut std::io::stdout(), text.as_bytes())?)
}

/// The turns of `pcm` by the diarization model at `path` on `on`, with progress on `bar`.
fn diarize_with(
  path: &Path,
  on: Backend,
  pcm: &[f32],
  bar: &ProgressBar,
) -> Result<Vec<wavo::Turn>> {
  bar.set_message("loading the diarization model");
  let diarizer =
    wavo::Diarizer::load_with(path, on).with_context(|| format!("loading {}", path.display()))?;
  bar.set_message("telling the speakers apart");
  Ok(diarizer.diarize(pcm)?)
}

/// The voice activity detector at `path`, on the GPU `on` names also when the model runs on the
/// Neural Engine, as the diarization model.
fn load_vad(path: &Path, on: Backend) -> Result<wavo::Vad> {
  let on = if on == Backend::NeuralEngine { Backend::Gpu } else { on };
  wavo::Vad::load_with(path, on).with_context(|| format!("loading {}", path.display()))
}

/// The speaker-embedding model at `path`, on the GPU `on` names (falling back from ANE to GPU)
/// or on the CPU.
fn load_clusterer(path: &Path, on: Backend) -> Result<wavo::SpeakerEmbedder> {
  let on = if on == Backend::NeuralEngine { Backend::Gpu } else { on };
  wavo::SpeakerEmbedder::_load_with(path, on).with_context(|| format!("loading {}", path.display()))
}

/// The soundtrack separator at `path`, on the GPU `on` names (falling back from ANE to GPU) or
/// on the CPU.
fn load_separator(path: &Path, on: Backend) -> Result<wavo::Separator> {
  let on = if on == Backend::NeuralEngine { Backend::Gpu } else { on };
  wavo::Separator::load_with(path, on).with_context(|| format!("loading {}", path.display()))
}

/// The forced aligner at `path`, on the GPU `on` names (falling back from ANE to GPU) or on the
/// CPU.
fn load_aligner(path: &Path, on: Backend) -> Result<wavo::Aligner> {
  let on = if on == Backend::NeuralEngine { Backend::Gpu } else { on };
  wavo::Aligner::load_with(path, on).with_context(|| format!("loading {}", path.display()))
}

/// A model by name or link, for the commands that manage the cache: one of `MODELS`, a custom
/// model in the cache, or with `hub`, one a link gives, from the Hub; with the key `Hub::find`
/// takes for its file, `arg` or the link of the commit read.
fn named(arg: &str, hub: Option<&Hub>) -> Result<(&'static hub::ModelInfo, String)> {
  let path = arg.ends_with(".gguf") || arg.contains(['/', '\\']);
  match (Hub::new().lookup(arg), hub) {
    (Err(e), Some(_)) if missing(&e) && local(arg) => bail!("{arg}: no such file"),
    (Err(e), Some(hub)) if missing(&e) => found(hub, arg),
    (Err(wavo::Error::UnknownModel { .. }), _) if path => {
      bail!("expected a model name, not a path: {arg}")
    }
    (m, _) => Ok((m?, arg.to_string())),
  }
}

/// The one model a link gives that wavo runs, read from the Hub, with the link of the commit
/// read for a custom one: each GGUF it found goes to stderr, with what it is or why wavo doesn't
/// run it.
fn found(hub: &Hub, link: &str) -> Result<(&'static hub::ModelInfo, String)> {
  let bar = spinner();
  bar.set_message(format!("reading {link} on Hugging Face"));
  let found = hub.inspect(link).with_context(|| format!("reading {link}"))?;
  drop(bar);
  if let Some(f) = found.first() {
    eprintln!("{} at {}:", f.repo, &f.commit[..7.min(f.commit.len())]);
  }

  for f in &found {
    let (name, about) = match &f.model {
      Ok(m) => (m.name.to_string(), models::custom(m)),
      Err(e) => (f.file.clone(), format!("not a model wavo runs: {e}")),
    };
    eprintln!("  {name}  {}{}", models::gb(f.size), wrap(&about, 4, 4));
  }

  let runs: Vec<_> = found.iter().filter_map(|f| Some((f, *f.model.as_ref().ok()?))).collect();
  match (&found[..], &runs[..]) {
    (_, [(f, m)]) if m.custom() => {
      Ok((m, format!("https://huggingface.co/{}/blob/{}/{}", f.repo, f.commit, f.file)))
    }
    (_, [(_, m)]) => Ok((m, m.name.into())),
    ([f], []) => bail!("{}: {}", f.file, f.model.as_ref().unwrap_err()),
    (_, []) => bail!("{link} has no model wavo runs"),
    (_, [(_, m), ..]) => bail!("{link} has {} models: name one, such as {}", runs.len(), m.name),
  }
}

/// One thread and progress bar per distinct model.
fn pull(args: &[&str]) -> Result<()> {
  let hub = Hub::new();
  let models = args.iter().map(|arg| Ok(named(arg, Some(&hub))?.0));
  let mut models = models.collect::<Result<Vec<_>>>()?;
  let mut seen = std::collections::HashSet::new();
  models.retain(|m| seen.insert(m.name));
  let bars = MultiProgress::new();
  let results: Vec<_> = std::thread::scope(|s| {
    let (hub, bars) = (&hub, &bars);
    let pulls: Vec<_> = models.iter().map(|m| s.spawn(move || pull_one(hub, m, bars))).collect();
    pulls.into_iter().map(|pull| pull.join().unwrap()).collect()
  });
  for (m, result) in models.iter().zip(&results) {
    match result {
      Ok(path) => out!("{}", path.display())?,
      Err(e) => eprintln!("error: pulling {}: {e:#}", m.name),
    }
  }
  let failed = results.iter().filter(|r| r.is_err()).count();
  ensure!(failed == 0, "{failed} of {} pulls failed", models.len());
  Ok(())
}

/// A ticking spinner with its message and elapsed time, cleared when dropped.
fn spinner() -> ProgressBar {
  let style = ProgressStyle::with_template("{spinner} {msg} {elapsed}").unwrap();
  let bar = ProgressBar::new_spinner().with_style(style).with_finish(ProgressFinish::AndClear);
  bar.enable_steady_tick(Duration::from_millis(100));
  bar
}

/// Progress goes to a bar in `bars` on a terminal, else to a plain line on stderr at the start of
/// each try and one at the end.
fn pull_one(hub: &Hub, m: &hub::ModelInfo, bars: &MultiProgress) -> Result<PathBuf> {
  let (file, plain, mb) = (m.file(), bars.is_hidden(), |bytes: u64| bytes as f64 / 1e6);
  let style = ProgressStyle::with_template(
    "{msg}: {percent:>3}% {decimal_bytes} / {decimal_total_bytes}, {decimal_bytes_per_sec}",
  )?;
  let (mut bar, mut retries): (Option<(ProgressBar, u64)>, u32) = (None, 0);
  let mut prepare: Option<ProgressBar> = None;
  let path = hub.pull_model(m, |p| {
    if let (Some(_), Some(e)) = (p.preparing, p.retrying) {
      prepare = None; // dropping a spinner clears it
      bars.suspend(|| eprintln!("warning: {} runs on the GPU, preparing it failed: {e}", m.name));
      return ControlFlow::Continue(());
    }

    if let Some(step) = p.preparing {
      let step = match step {
        PrepareStep::Build => "building",
        PrepareStep::Compile => "compiling",
        _ => "loading, 10–30 s the first time",
      };
      let msg = format!("{}: preparing for the Neural Engine ({step})", m.name);
      if plain {
        eprintln!("{msg}");
      } else {
        prepare.get_or_insert_with(|| bars.add(self::spinner())).set_message(msg);
      }

      return ControlFlow::Continue(());
    }

    if p.waiting.is_some() {
      return ControlFlow::Continue(()); // the retry's line said how long
    }

    if let Some(e) = p.retrying {
      retries += 1;
      bar = None; // dropping a bar clears it
      bars.suspend(|| eprintln!("retrying {file} ({retries}/{}) after: {e}", hub::RETRIES));
      return ControlFlow::Continue(());
    }
    let (bar, _) = bar.get_or_insert_with(|| {
      if plain {
        let resume = (p.done > 0).then(|| format!(", resuming at {:.0} MB", mb(p.done)));
        eprintln!("downloading {file} ({}{})", models::gb(p.total), resume.unwrap_or_default());
      }
      let bar = ProgressBar::new(p.total).with_style(style.clone()).with_message(file.clone());
      let bar = bars.add(bar.with_finish(ProgressFinish::AndClear));
      bar.set_position(p.done);
      bar.reset_eta(); // a resumed part doesn't count toward the speed
      (bar, p.done)
    });
    bar.set_position(p.done);
    ControlFlow::Continue(())
  })?;
  if let Some((bar, start)) = bar {
    bar.finish();
    let (done, size) = (bar.position(), bar.length().unwrap_or_default());
    if plain {
      let speed = mb(done - start) / bar.elapsed().as_secs_f64();
      let pct = done * 100 / size;
      eprintln!("{file}: {pct:3}% {:.0} / {:.0} MB, {speed:.1} MB/s", mb(done), mb(size));
    }
  }
  Ok(path)
}

/// The downloaded models, the custom ones in a table of their own.
fn list() -> Result<()> {
  let found = Hub::new().downloaded();
  // Whether each runs on the Neural Engine; a column only where one can.
  let ane: Vec<_> = found.iter().map(|(_, path)| wavo::Model::prepared(path)).collect();
  let column = ane.iter().any(Option::is_some);
  if found.is_empty() {
    eprintln!("no models downloaded; try: wavo pull {}", models::DEFAULT);
  }

  let rows: Vec<_> = found.iter().zip(&ane).collect();
  let (custom, built_in): (Vec<_>, Vec<_>) = rows.into_iter().partition(|((m, _), _)| m.custom());
  for (title, rows) in [("NAME", built_in), ("CUSTOM MODEL", custom)] {
    if rows.is_empty() {
      continue;
    }
    if title != "NAME" && found.iter().any(|(m, _)| !m.custom()) {
      out!("")?;
    }

    let width = rows.iter().map(|((m, _), _)| m.name.len()).chain([18]).max().unwrap_or(18);
    out!("{title:<width$} {:>7}  {}PATH", "SIZE", if column { "ANE  " } else { "" })?;
    for ((m, path), ane) in rows {
      let ane = match ane {
        _ if !column => "",
        Some(true) => "yes  ",
        Some(false) => "no   ",
        None => "-    ",
      };
      let size = models::gb(std::fs::metadata(path)?.len());
      out!("{:<width$} {size}  {ane}{}", m.name, path.display())?;
    }
  }

  if let Some(((m, _), _)) = found.iter().zip(&ane).find(|(_, a)| **a == Some(false)) {
    eprintln!(
      "ANE no: runs on the GPU until prepared for the Neural Engine; run: wavo pull {}",
      m.name
    );
  }
  Ok(())
}

fn rm(arg: &str) -> Result<()> {
  // A link of a branch or tag names no model in the cache, yet `remove` takes its file.
  let name = match named(arg, None) {
    Ok((m, _)) => m.name,
    Err(e) if e.downcast_ref().is_some_and(missing) => arg,
    Err(e) => return Err(e),
  };
  let freed = Hub::new().remove(name).with_context(|| format!("removing {name}"))?;
  let freed = freed.with_context(|| format!("{name} is not downloaded"))?;
  eprintln!("removed {name} ({} freed)", models::gb(freed));
  Ok(())
}

const BENCH: &str =
  "usage: wavo bench MODEL [AUDIO] [-n N] [--batch B|auto] [--backend B] [--device D]";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BenchBatch {
  One,
  Fixed(usize),
  Auto,
}

fn parse_bench_batch(raw: Option<&&str>) -> Result<BenchBatch> {
  match raw.copied() {
    Some("auto") => Ok(BenchBatch::Auto),
    Some(s) => match s.parse::<usize>() {
      Ok(n) if n > 0 => Ok(BenchBatch::Fixed(n)),
      _ => bail!("--batch takes a whole number of at least 1, or auto"),
    },
    None => bail!("--batch takes a whole number of at least 1, or auto"),
  }
}

/// AMD sysfs VRAM used bytes per card name (`card0`, `card1`, ...).
fn amd_vram_cards() -> Vec<(String, u64)> {
  let Ok(cards) = std::fs::read_dir("/sys/class/drm") else {
    return Vec::new();
  };
  let mut out = Vec::new();
  for card in cards.flatten() {
    let name = card.file_name().to_string_lossy().into_owned();
    if !name.starts_with("card") || name.contains('-') {
      continue;
    }
    let dev = card.path().join("device");
    let vendor = std::fs::read_to_string(dev.join("vendor")).unwrap_or_default();
    if vendor.trim() == "0x1002"
      && let Ok(raw) = std::fs::read_to_string(dev.join("mem_info_vram_used"))
      && let Ok(bytes) = raw.trim().parse::<u64>()
    {
      out.push((name, bytes));
    }
  }
  out.sort_by(|a, b| a.0.cmp(&b.0));
  out
}

fn amd_vram_card(name: &str) -> Option<u64> {
  let path = format!("/sys/class/drm/{name}/device/mem_info_vram_used");
  std::fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

/// 24 built-in RU lines (12 repeated twice) for repeatable, package-safe translation benchmarks.
fn bench_translation_lines() -> Vec<&'static str> {
  const BASE: [&str; 12] = [
    "Здравствуйте.",
    "Встреча начнётся в девять утра.",
    "Я не отправлял это письмо.",
    "Анна встретит Майкла у северного входа.",
    "Поезд отправляется с платформы 12 в 18:45.",
    "Завтра в Москве ожидается сильный дождь.",
    "Вы уже проверили, закрыта ли задняя дверь?",
    "Если документы придут до полудня, мы подпишем договор сегодня.",
    "Сначала я думал, что автобус идёт прямо до музея, но водитель сказал пересесть на площади.",
    "Мы прожили в этом доме почти двадцать лет, прежде чем переехали ближе к работе.",
    "Кажется, ключи остались в синей сумке, хотя я помню, что положил их на стол.",
    "Когда поезд остановился за городом, проводник попросил пассажиров оставаться на местах и ждать дальнейших объявлений.",
  ];
  let mut out = Vec::with_capacity(BASE.len() * 2);
  out.extend_from_slice(&BASE);
  out.extend_from_slice(&BASE);
  out
}

/// Load time, first call and warm median/min over `-n` calls (10), in milliseconds.
fn bench(model: &str, audio: Option<&str>, opts: &[&str]) -> Result<()> {
  let mut common = CommonOpts::default();
  let (mut n, mut batch, mut opts) = (10, BenchBatch::One, opts.iter());
  while let Some(&opt) = opts.next() {
    if common.parse_backend(opt, &mut opts)? {
      continue;
    }
    match opt {
      "-n" => {
        let calls = opts.next().and_then(|n| n.parse().ok()).filter(|&n| n > 0);
        n = calls.context("-n takes a whole number of calls, at least 1")?;
      }
      "--batch" => batch = parse_bench_batch(opts.next())?,
      _ => bail!(BENCH),
    }
  }

  let on = common.target()?;
  let known_translation =
    Hub::new().lookup(model).ok().is_some_and(|m| m._role() == models::ModelRole::Translation)
      || models::role(Path::new(model)) == models::ModelRole::Translation;
  if audio.is_none() && !known_translation {
    bail!(BENCH);
  }
  wavo::cli_user_initiated_qos();
  let path = model_path(model, Download::Never, on)?;
  let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;

  if models::role(&path) == models::ModelRole::Translation {
    ensure!(on != Backend::NeuralEngine, "{model} runs on the GPU or CPU, not --backend ane");
    let before = amd_vram_cards();
    let t = Instant::now();
    let tr = load_translator(&path, on)?;
    let load = ms(t);
    let after = amd_vram_cards();
    let vram_track = before
      .iter()
      .filter_map(|(name, b0)| {
        let b1 = after.iter().find(|(n, _)| n == name)?.1;
        Some((name.clone(), *b0, b1.saturating_sub(*b0)))
      })
      .max_by_key(|(_, _, delta)| *delta)
      .filter(|(_, _, delta)| *delta > 0);
    eprintln!("device: {}", tr.device());
    let lines = bench_translation_lines();
    let opts = wavo::TranslateOptions::new("en").source("ru");
    let run_pass = |bs: usize| -> Result<f64> {
      let t = Instant::now();
      for chunk in lines.chunks(bs) {
        let _ = tr.translate_batch_with(chunk, &opts)?;
      }
      Ok(ms(t))
    };
    match batch {
      BenchBatch::Auto => {
        // Warm up lazy shader compilation and GPU clocks before the B=1 baseline.
        let _ = tr.translate_with(lines[0], &opts)?;
        let candidates = [1usize, 2, 4, 8, 12, 16];
        let mut results = Vec::with_capacity(candidates.len());
        out!("load {load:.1} ms ({} lines, post-call vram)", lines.len())?;
        out!("{:>5}  {:>10}  {:>8}  {:>8}  vram", "batch", "total", "ms/line", "speedup")?;
        let mut base_ms = 0.0f64;
        for bs in candidates {
          let total = run_pass(bs)?;
          if bs == 1 {
            base_ms = total;
          }
          let per_line = total / lines.len() as f64;
          let speedup = base_ms / total;
          let vram = match &vram_track {
            Some((name, b0, _)) => match amd_vram_card(name) {
              Some(now) => format!("+{:.1} MiB", now.saturating_sub(*b0) as f64 / 1048576.0),
              None => "n/a".into(),
            },
            None => "n/a".into(),
          };
          out!("{bs:>5}  {total:>7.1} ms  {per_line:>8.1}  {speedup:>7.2}x  {vram}")?;
          results.push((bs, total, speedup));
        }
        if let Some(&(best, _, speed)) = results.iter().min_by(|a, b| a.1.total_cmp(&b.1)) {
          out!("recommended: --batch {best} ({speed:.2}x vs batch 1)")?;
        }
      }
      BenchBatch::Fixed(bs) => {
        let first = run_pass(bs)?;
        let mut warm = (0..n).map(|_| run_pass(bs)).collect::<Result<Vec<_>>>()?;
        warm.sort_by(f64::total_cmp);
        let median = (warm[(n - 1) / 2] + warm[n / 2]) / 2.0;
        out!(
          "batch {bs} ({} lines): load {load:.1} ms, first {first:.1} ms, \
           warm median {median:.1} ms ({:.1} ms/line), min {:.1} ms",
          lines.len(),
          median / lines.len() as f64,
          warm[0]
        )?;
      }
      BenchBatch::One => {
        let mut calls = (0..=n).map(|_| {
          let t = Instant::now();
          tr.translate("Здравствуйте, мир.", "en").map(|_| ms(t))
        });
        let first = calls.next().unwrap()?;
        let mut warm = calls.collect::<Result<Vec<_>, _>>()?;
        warm.sort_by(f64::total_cmp);
        let median = (warm[(n - 1) / 2] + warm[n / 2]) / 2.0;
        out!(
          "load {load:.1} ms, first {first:.1} ms, warm median {median:.1} ms, min {:.1} ms",
          warm[0]
        )?;
      }
    }
    return Ok(());
  }

  ensure!(
    !matches!(batch, BenchBatch::Auto | BenchBatch::Fixed(2..)),
    "--batch > 1 and --batch auto are supported for translation models only"
  );
  let audio = audio.context(BENCH)?;
  let pcm = audio::read(audio)?;
  let t = Instant::now();
  // The call: `diarize` for a diarization model, `speech` for a voice activity detector.
  let pcm = &pcm;
  let ane = "runs on the GPU or the CPU, not --backend ane";
  let (call, device): (Box<dyn Fn() -> wavo::Result<()>>, String) =
    match models::role(path.as_path()) {
      models::ModelRole::Diarization => {
        ensure!(on != Backend::NeuralEngine, "{model} {ane}");
        let d = wavo::Diarizer::load_with(&path, on)?;
        let device = d.device().to_string();
        (Box::new(move || d.diarize(pcm).map(drop)), device)
      }
      models::ModelRole::Vad => {
        ensure!(on != Backend::NeuralEngine, "{model} {ane}");
        let vad = wavo::Vad::load_with(&path, on)?;
        let device = vad.device().to_string();
        // The longest segment costs nothing next to the detector itself.
        (Box::new(move || vad.speech(pcm, 30_000).map(drop)), device)
      }
      models::ModelRole::Speech
      | models::ModelRole::SpeakerEmbedding
      | models::ModelRole::Translation
      | models::ModelRole::Separation => {
        let m = load(&path, on)?;
        let device = m.device().to_string();
        (Box::new(move || m.transcribe(pcm).map(drop)), device)
      }
    };
  let load = ms(t);
  eprintln!("device: {device}");
  let mut calls = (0..=n).map(|_| {
    let t = Instant::now();
    call().map(|_| ms(t))
  });
  let first = calls.next().unwrap()?;
  let mut warm = calls.collect::<Result<Vec<_>, _>>()?;
  warm.sort_by(f64::total_cmp);
  let median = (warm[(n - 1) / 2] + warm[n / 2]) / 2.0;
  out!(
    "load {load:.1} ms, first {first:.1} ms, warm median {median:.1} ms, min {:.1} ms",
    warm[0]
  )?;
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  /// The error `wavo ARGS` fails with; each fails before any model, download or GPU.
  fn error(args: &str) -> String {
    format!("{:#}", cli(&args.split(' ').collect::<Vec<_>>()).unwrap_err())
  }

  #[test]
  fn errors_name_the_problem() {
    assert_eq!(error("tlak.m4a"), "no such file: tlak.m4a");
    assert_eq!(error("dir/talk"), "no such file: dir/talk");
    assert_eq!(error("run gigaam-v3 TALK.WAV"), "no such file: TALK.WAV");

    let one = "wavo takes one audio file at a time: run it once per file";
    assert_eq!(error("a.mp3 b.mp3"), one);
    assert_eq!(error("run a.mp3 b.wav c.ogg"), one);
    assert_eq!(
      error("run talk.wav gigaam-v3"),
      "the model comes first: wavo run gigaam-v3 talk.wav"
    );
    assert_eq!(
      error("gigaam-v3 talk.wav"),
      "gigaam-v3 is a model, not a command; to transcribe with it: wavo run gigaam-v3 talk.wav"
    );

    assert_eq!(error("frobnicate"), "unknown command: wavo frobnicate; see wavo --help");
    assert_eq!(error("pull"), "usage: wavo pull MODEL...");
    assert_eq!(error("bench gigaam-v3"), BENCH);
    assert_eq!(error("list x"), "usage: wavo list");
    assert_eq!(
      error("bench gigaam-v3 talk.wav -n 0"),
      "-n takes a whole number of calls, at least 1"
    );

    assert!(error("talk.wav --jsn").starts_with("unknown or repeated option --jsn\nusage: "));
    assert!(error("talk.wav -n 5").starts_with("unknown or repeated option -n\n"));
    assert_eq!(error("talk.wav --json --srt"), "--json and --srt: choose one");

    // Options that don't fit the model, before any download (Cargo.toml stands in for audio).
    let only = "--diarize, --vad, --segment, --language and --hotwords are for speech-to-text \
                models; nemotron-diarization only tells who speaks when";
    assert_eq!(error("run nemotron-diarization Cargo.toml --segment 10"), only);
    assert_eq!(error("run nemotron-diarization Cargo.toml --diarize"), only);
    assert_eq!(error("run nemotron-diarization Cargo.toml --hotwords wavo"), only);
    assert_eq!(error("run nemotron-diarization Cargo.toml --vad"), only);
    let vad = "gigaam-vad is a voice activity detector, used by --vad: wavo run AUDIO --vad";
    assert_eq!(error("run gigaam-vad Cargo.toml"), vad);
    let clu = "redimnet2-plus is a speaker embedding model, used by --cluster-speakers: \
               wavo run moss-transcribe AUDIO --cluster-speakers";
    assert_eq!(error("run redimnet2-plus Cargo.toml"), clu);
    let need_spk = "--cluster-speakers requires speaker labels: use MOSS or pass --diarize";
    assert_eq!(error("run parakeet-v3 Cargo.toml --cluster-speakers"), need_spk);
    let one = "--segment 0 runs one pass, and --vad cuts the audio: drop one of them";
    assert_eq!(error("run gigaam-v3 Cargo.toml --vad --segment 0"), one);
    assert_eq!(
      error("help frob"),
      "no help for frob: try wavo help run, translate, serve, pull, bench or models"
    );

    let srt = "nemotron-diarization prints its turns as text or --json, not --srt";
    assert_eq!(error("run nemotron-diarization Cargo.toml --srt"), srt);
    assert!(
      error("run moonshine-tiny Cargo.toml --diarize").starts_with("--diarize needs the time")
    );

    assert_eq!(error("serve --port 99999"), "--port takes a port");
    let unload = "--unload-after takes a duration such as 30s, 10m or 1h";
    assert_eq!(error("serve --unload-after -1"), unload);
    assert!(error("serve --jsn").starts_with("unknown option --jsn\nusage: wavo serve "));
    assert_eq!(error("serve dir/m.gguf"), "expected a model name, not a path: dir/m.gguf");
    // A path into a folder here is a mistyped file, not `<owner>/<repo>/<file>` for the Hub.
    let typo = "src/cli/nope.gguf: no such file";
    assert_eq!(error("run src/cli/nope.gguf Cargo.toml"), typo);
    assert_eq!(error("pull src/cli/nope.gguf"), typo);
    // A folder here named as the owner isn't enough: `src/nope` is no folder.
    let pull = "; run: wavo pull src/nope/x.gguf and use the file it prints, or add -y";
    assert!(error("run src/nope/x.gguf Cargo.toml").ends_with(pull));
    // Which commit a tag is, only the Hub tells; its pull gives the file of that commit.
    let tag = "https://huggingface.co/o/r/blob/v1/a.gguf";
    let e = error(&format!("run {tag} Cargo.toml"));
    let why =
      format!("{tag}: v1 is no commit, and only the Hub knows which one it is; run: wavo pull");
    assert!(e.starts_with(&why), "{e}");
    // A space in the path, as in a user's folder, is one argument.
    let wav = std::env::temp_dir().join(format!("wavo-cli-{} silence.wav", std::process::id()));
    let spec = hound::WavSpec {
      channels: 1,
      sample_rate: 16000,
      bits_per_sample: 16,
      sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(&wav, spec).unwrap();
    (0..1600).for_each(|_| w.write_sample(0i16).unwrap());
    w.finalize().unwrap();
    let e = format!("{:#}", cli(&["bench", tag, wav.to_str().unwrap()]).unwrap_err());
    std::fs::remove_file(&wav).unwrap();
    assert!(e.ends_with(&format!("run: wavo pull {tag} and use the file it prints")), "{e}");
    let vad = "gigaam-vad is a voice activity detector, used by --vad: wavo serve --vad";
    assert_eq!(error("serve parakeet-v3 gigaam-vad"), vad);
    let ane = "--device picks a GPU, and --backend ane runs on the Neural Engine: drop one of them";
    assert_eq!(error("bench gigaam-v3 talk.wav --device 1 --backend ane"), ane);
    assert_eq!(error("serve --backend ane --device nvidia"), ane);
    let device = "--device takes auto, a number from wavo devices or part of a GPU's name";
    assert_eq!(error("talk.wav --device"), device);
    assert_eq!(cli(&["talk.wav", "--device", ""]).unwrap_err().to_string(), device);
    assert_eq!(error("devices x"), "usage: wavo devices");
  }

  /// The overview fits a terminal, and every help 80 columns.
  #[test]
  fn help_fits() {
    assert!(help(None).unwrap().lines().count() <= 30);
    for topic in [
      None,
      Some("run"),
      Some("translate"),
      Some("eval-translation"),
      Some("serve"),
      Some("bench"),
      Some("pull"),
      Some("rm"),
    ] {
      let text = help(topic).unwrap();
      // The aligner example contains JSON objects, whose keys start with a quote.
      assert!(
        text.split('{').skip(1).all(|rest| rest.starts_with('"')),
        "{topic:?}: a placeholder left"
      );
      for line in text.lines() {
        assert!(line.chars().count() <= 80, "{topic:?}: {line}");
      }
    }

    assert_eq!(help(Some("ls")).unwrap(), "Usage: wavo list\n\nlist downloaded models");
  }

  #[test]
  fn hotwords_lists() {
    let mut terms = Vec::new();
    hotwords(Some(&"QuirkQuid, P3-Quattro,,QuirkQuid"), &mut terms).unwrap();
    assert_eq!(terms, ["QuirkQuid", "P3-Quattro"]);
    // A file has a term per line, commas kept; a byte-order mark, blank lines and repeats go.
    let path = std::env::temp_dir().join(format!("wavo-hotwords-{}.txt", std::process::id()));
    std::fs::write(&path, "\u{feff}Smith, John\n\n  Kubernetes \r\nP3-Quattro\n").unwrap();
    let arg = format!("@{}", path.display());
    hotwords(Some(&arg.as_str()), &mut terms).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(terms, ["QuirkQuid", "P3-Quattro", "Smith, John", "Kubernetes"]);
    assert!(hotwords(Some(&"@/no/such/file"), &mut terms).is_err());
    assert!(hotwords(None, &mut terms).is_err());
  }

  #[test]
  fn audio_names() {
    for arg in ["a.wav", "b.MP3", "dir/c.m4a", "d.flac", "e.ogg", "f.opus"] {
      assert!(audio_like(arg), "{arg}");
    }
    for arg in ["whisper-tiny.en", "parakeet-tdt-0.6b-v3", "model.gguf", "wav", "talk"] {
      assert!(!audio_like(arg), "{arg}");
    }
  }

  #[test]
  fn eval_flags_parse() {
    let flags = ["pred.tsv", "--fixture", "ref.tsv", "--metrics", "--smooth-bleu"];
    let args = parse_eval_args(&flags).unwrap();
    assert_eq!(
      args,
      EvalArgs {
        fixture: Some(PathBuf::from("ref.tsv")),
        predictions: Some(PathBuf::from("pred.tsv")),
        metrics: true,
        smooth_bleu: true,
        srt: None,
        tags: false,
      }
    );

    // --srt runs alone; --tags needs a prediction TSV.
    let args = parse_eval_args(&["--srt", "out.srt"]).unwrap();
    assert_eq!(args.srt, Some(PathBuf::from("out.srt")));
    assert_eq!(args.predictions, None);
    assert!(!args.metrics && !args.tags);

    let args = parse_eval_args(&["--tags", "pred.tsv"]).unwrap();
    assert!(args.tags);
    assert_eq!(args.predictions, Some(PathBuf::from("pred.tsv")));

    let err = |args: &[&str]| parse_eval_args(args).unwrap_err().to_string();
    assert_eq!(err(&["--fixture"]), "--fixture takes a path");
    assert_eq!(err(&["--srt"]), "--srt takes a path");
    assert!(err(&["--metrics"]).starts_with("--metrics and --tags need a prediction TSV"));
    assert!(err(&["--tags"]).starts_with("--metrics and --tags need a prediction TSV"));
    assert!(err(&["a.tsv", "b.tsv"]).starts_with("usage: wavo eval-translation"));
    assert!(err(&["--jsn"]).starts_with("unknown option --jsn"));
  }

  #[test]
  fn eval_tsv_validates_rows() {
    let path = std::env::temp_dir().join(format!("wavo-eval-{}.tsv", std::process::id()));
    std::fs::write(&path, "id\tru\ten\n1\tПривет\tHello\n\n2\tМир\tWorld\n").unwrap();
    let rows = translate::read_tsv(&path).unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows["2"], ("Мир".to_string(), "World".to_string()));

    for (text, message) in [
      ("1\tПривет\tHello\n", "expected columns id, ru, en"),
      ("id\tru\ten\n1\tПривет\n", "line 2: expected three tab-separated fields"),
      ("id\tru\ten\n", "fixture has no examples"),
      ("id\tru\ten\n1\ta\tb\n1\tc\td\n", "line 3: duplicate id \"1\""),
    ] {
      std::fs::write(&path, text).unwrap();
      assert_eq!(translate::read_tsv(&path).unwrap_err().to_string(), message);
    }
    std::fs::remove_file(&path).unwrap();
  }

  #[test]
  fn shared_common_opts_preserve_command_rules() {
    // bench accepts --backend/--device only, rejecting -y and --glossary.
    assert_eq!(error("bench gigaam-v3 talk.wav -y"), BENCH);
    assert_eq!(error("bench gigaam-v3 talk.wav --glossary a=b"), BENCH);

    let mut common = CommonOpts::default();
    let args = ["--backend", "gpu", "--device", "0", "--glossary", "a=b", "-y"];
    let mut iter = args.iter();
    while let Some(&arg) = iter.next() {
      assert!(common.parse_run_or_translate(arg, &mut iter).unwrap());
    }
    assert_eq!(common.backend, Backend::Gpu);
    assert_eq!(common.device, Some("0"));
    assert_eq!(common.glossary, vec![("a".into(), "b".into())]);
    assert!(common.download == Download::Yes);

    let mut bench_common = CommonOpts::default();
    let bench_args = ["--glossary", "--backend", "cpu"];
    let mut iter = bench_args.iter();
    assert!(!bench_common.parse_backend(iter.next().unwrap(), &mut iter).unwrap());
    assert!(bench_common.parse_backend(iter.next().unwrap(), &mut iter).unwrap());
    assert_eq!(bench_common.backend, Backend::Cpu);

    // Missing option values keep their exact messages across commands.
    assert_eq!(error("translate hi --backend"), "--backend takes auto, gpu, ane or cpu");
    assert_eq!(
      error("translate hi --device"),
      "--device takes auto, a number from wavo devices or part of a GPU's name"
    );
    assert_eq!(error("translate hi --glossary"), "--glossary takes SRC=DST pairs or @FILE");
    assert_eq!(error("run talk.wav --glossary"), "--glossary takes SRC=DST pairs or @FILE");
  }

  #[test]
  fn tag_summary_is_counts_only() {
    const SECRET: &str = "CONFIDENTIAL_MARKER_991";
    let source = format!("{SECRET} позвони в 12:30");
    let pairs = [(source.as_str(), ""), ("Позвони в 12:30", "Call me."), ("Hello there", "Привет")];
    let text = tag_summary("ru-en", &pairs);
    assert_eq!(text.lines().count(), ERROR_TAGS.len());
    assert!(text.contains("EmptyOutput: 1"), "{text}");
    assert!(text.contains("DroppedNumber: 2"), "{text}");
    assert!(text.contains("AddedNumber: 0"), "{text}");
    assert!(!text.contains(SECRET) && !text.contains("позвони") && !text.contains("Call me"));
    assert_eq!(text, tag_summary("ru-en", &pairs));

    // The direction decides what counts as an untranslated copy.
    let copy = [("Hello world", "Hello world")];
    assert!(tag_summary("en-ru", &copy).contains("UntranslatedCopy: 1"));
    assert!(tag_summary("en-en", &copy).contains("UntranslatedCopy: 0"));
  }

  #[test]
  fn parakeet_recovery_requires_ultra_without_hotwords() {
    assert_eq!(
      error("run parakeet-v3 Cargo.toml --parakeet-recovery"),
      "--parakeet-recovery requires parakeet-ultra"
    );
    assert_eq!(
      error("run parakeet-ultra Cargo.toml --parakeet-recovery --hotwords Alpha"),
      "--parakeet-recovery cannot be used with --hotwords"
    );
    assert!(
      error("run parakeet-ultra Cargo.toml --parakeet-recovery --parakeet-recovery")
        .starts_with("unknown or repeated option --parakeet-recovery")
    );
    assert!(help(Some("run")).unwrap().contains("--parakeet-recovery"));
    assert!(help(Some("serve")).unwrap().contains("parakeet_recovery=true"));
  }

  #[test]
  fn run_channel_flag_parses_and_is_documented() {
    assert_eq!(channel(Some(&"mix")).unwrap(), audio::ChannelMode::Mix);
    assert_eq!(channel(Some(&"center")).unwrap(), audio::ChannelMode::Center);
    assert_eq!(channel(Some(&"auto-center")).unwrap(), audio::ChannelMode::AutoCenter);
    let expected = "--channel takes mix, center or auto-center";
    assert_eq!(channel(Some(&"left")).unwrap_err().to_string(), expected);
    assert_eq!(channel(None).unwrap_err().to_string(), expected);
    assert_eq!(error("run gigaam-v3 Cargo.toml --channel left"), expected);
    assert_eq!(error("run gigaam-v3 Cargo.toml --channel"), expected);
    assert!(
      error("run gigaam-v3 Cargo.toml --channel mix --channel center")
        .starts_with("unknown or repeated option --channel\nusage: wavo run")
    );
    assert!(help(Some("run")).unwrap().contains("--channel mix|center|auto-center"));
  }

  #[test]
  fn run_separate_flag_parses_validates_and_is_documented() {
    let missing = "--separate takes a path to a dbs_tiger .gguf file";
    assert_eq!(error("run gigaam-v3 Cargo.toml --separate"), missing);
    assert_eq!(
      cli(&["run", "gigaam-v3", "Cargo.toml", "--separate", ""]).unwrap_err().to_string(),
      missing
    );
    assert!(
      error("run gigaam-v3 Cargo.toml --separate a.gguf --separate b.gguf")
        .starts_with("unknown or repeated option --separate\nusage: wavo run")
    );
    assert_eq!(
      error("run nemotron-diarization Cargo.toml --separate a.gguf"),
      "--separate is for speech-to-text models; nemotron-diarization only tells who speaks when"
    );

    // Valid flag syntax combined with --channel fails gracefully on missing weights.
    let err = error("run gigaam-v3 Cargo.toml --channel auto-center --separate /no/such/sep.gguf");
    assert!(err.contains("loading /no/such/sep.gguf"), "{err}");

    // Summary reports elapsed ms, stem count, and RMS/energy shares cleanly including silence.
    let summary =
      output::separation_summary(&[vec![0.0; 10], vec![0.5; 10], vec![0.5; 10]], 12.3, "test");
    assert!(summary.contains("12.3 ms"), "{summary}");
    assert!(summary.contains("3 stems"), "{summary}");
    assert!(summary.contains("music rms 0.0000 (0.0%)"), "{summary}");
    assert!(summary.contains("speech rms 0.5000 (50.0%)"), "{summary}");

    let sil = output::separation_summary(&[Vec::new(), Vec::new(), Vec::new()], 0.0, "test");
    assert!(!sil.contains("NaN"), "{sil}");

    assert!(help(Some("run")).unwrap().contains("--separate PATH"));
  }

  #[test]
  fn serve_separator_flag_parses_validates_and_is_documented() {
    let missing = "--separator takes a path to a dbs_tiger .gguf file";
    assert_eq!(error("serve --separator"), missing);
    assert_eq!(cli(&["serve", "--separator", ""]).unwrap_err().to_string(), missing);
    assert_eq!(
      error("serve --separator /no/such/dbs-tiger.gguf"),
      "--separator /no/such/dbs-tiger.gguf: no such file"
    );
    let err = error("serve --separator Cargo.toml");
    assert_eq!(err, "--separator Cargo.toml: not a dbs_tiger separation GGUF model");

    // Wrong architecture GGUF fails fast with clear role mismatch error.
    let wrong_path =
      std::env::temp_dir().join(format!("wavo-serve-sep-wrong-{}.gguf", std::process::id()));
    let mut gguf = b"GGUF\x03\0\0\0".to_vec();
    gguf.extend(0u64.to_le_bytes()); // tensors
    gguf.extend(1u64.to_le_bytes()); // keys
    gguf.extend(20u64.to_le_bytes());
    gguf.extend(b"general.architecture");
    gguf.extend(8u32.to_le_bytes());
    gguf.extend(7u64.to_le_bytes());
    gguf.extend(b"whisper");
    std::fs::write(&wrong_path, &gguf).unwrap();
    let e =
      format!("{:#}", cli(&["serve", "--separator", wrong_path.to_str().unwrap()]).unwrap_err());
    std::fs::remove_file(&wrong_path).unwrap();
    assert!(e.contains("expected a dbs_tiger separation model, got \"whisper\""), "{e}");

    let help_text = help(Some("serve")).unwrap();
    assert!(help_text.contains("--separator PATH"), "{help_text}");
    assert!(help_text.contains("separate"), "{help_text}");
  }

  #[test]
  fn serve_aligner_flag_parses_validates_and_is_documented() {
    let missing = "--aligner takes a path to a qwen3_forced_aligner .gguf file";
    assert_eq!(error("serve --aligner"), missing);
    assert_eq!(cli(&["serve", "--aligner", ""]).unwrap_err().to_string(), missing);
    assert_eq!(
      error("serve --aligner /no/such/aligner.gguf"),
      "--aligner /no/such/aligner.gguf: no such file"
    );
    let err = error("serve --aligner Cargo.toml");
    assert_eq!(err, "--aligner Cargo.toml: not a qwen3_forced_aligner GGUF model");

    let wrong_path =
      std::env::temp_dir().join(format!("wavo-serve-align-wrong-{}.gguf", std::process::id()));
    let mut gguf = b"GGUF\x03\0\0\0".to_vec();
    gguf.extend(0u64.to_le_bytes());
    gguf.extend(1u64.to_le_bytes());
    gguf.extend(20u64.to_le_bytes());
    gguf.extend(b"general.architecture");
    gguf.extend(8u32.to_le_bytes());
    gguf.extend(7u64.to_le_bytes());
    gguf.extend(b"whisper");
    std::fs::write(&wrong_path, &gguf).unwrap();
    let e =
      format!("{:#}", cli(&["serve", "--aligner", wrong_path.to_str().unwrap()]).unwrap_err());
    std::fs::remove_file(&wrong_path).unwrap();
    assert!(e.contains("expected a qwen3_forced_aligner model, got \"whisper\""), "{e}");

    let help_text = help(Some("serve")).unwrap();
    assert!(help_text.contains("--aligner PATH"), "{help_text}");
    assert!(help_text.contains("/v1/audio/alignments"), "{help_text}");
  }
}
