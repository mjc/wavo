// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
use std::path::Path;
use std::sync::Arc;

use wavo::Backend;
use wavo::hub::{self, Hub, ModelInfo};

use super::Server;
use super::slots::Loaded;
use crate::http::{Res, fail};
use crate::models;
use crate::output::quote;

/// Whether `m` is a speech-to-text model selectable for transcription requests.
pub(super) fn is_speech_model(m: &ModelInfo) -> bool {
  match m._role() {
    models::ModelRole::Speech => true,
    models::ModelRole::Diarization
    | models::ModelRole::Vad
    | models::ModelRole::SpeakerEmbedding
    | models::ModelRole::Translation => false,
  }
}

/// The wavo model a request's `model` names exactly, by its short or full name, or a custom
/// model's in the cache; `None` for the default: an empty or unknown name, such as OpenAI's
/// `whisper-1`, or a diarization, voice activity detection, translation, or speaker embedding
/// model.
pub(super) fn wanted(name: &str) -> Option<&'static ModelInfo> {
  let m = match hub::lookup(name) {
    Ok(m) => m,
    Err(_) if name.contains('/') => Hub::new().lookup(name).ok()?,
    Err(_) => return None,
  };
  is_speech_model(m).then_some(m)
}

/// Whether a request's `model` name is no different from the model `used` a stream already
/// started with: an explicit model of the same name, or a default/alias whose routing is decided
/// by the language the stream also checks.
pub(super) fn same_model(used: &ModelInfo, name: &str) -> bool {
  wanted(name).is_none_or(|m| m == used)
}

/// Serializes `found` into OpenAI's strict `/v1/models` list JSON (`id`, `object`, `created`,
/// `owned_by` only).
pub(super) fn openai_models_json(found: &[&ModelInfo]) -> String {
  let model = |m: &&ModelInfo| {
    let (id, owner) = (quote(m.name), quote(m.owner));
    format!("{{\"id\": {id}, \"object\": \"model\", \"created\": 0, \"owned_by\": {owner}}}")
  };
  let data: Vec<String> = found.iter().map(model).collect();
  format!("{{\"object\": \"list\", \"data\": [{}]}}\n", data.join(", "))
}

/// Serializes `found` into wavo's native `GET /models` JSON with static `ModelInfo` capabilities,
/// marking `default` as the first CLI-served model. `translate` names the translation model of the
/// pipeline, `None` when it is unavailable. Speech models keep `"translation": false`: they don't
/// translate natively, the pipeline does.
pub(super) fn wavo_models_json(
  found: &[&ModelInfo],
  default: Option<&str>,
  translate: Option<&str>,
) -> String {
  let model = |m: &&ModelInfo| {
    let (id, family) = (quote(m.name), quote(m.family));
    let langs: Vec<String> = m.langs.iter().map(|l| quote(l)).collect();
    let langs = langs.join(", ");
    let takes_lang = takes_language(m);
    let word_times = m.word_times();
    let hotwords = m.hotwords();
    let speakers = m.speakers();
    let punctuated = m.punctuated;
    let is_default = default == Some(m.name);
    format!(
      "{{\"id\": {id}, \"family\": {family}, \"languages\": [{langs}], \
       \"takes_language\": {takes_lang}, \"word_times\": {word_times}, \
       \"hotwords\": {hotwords}, \"speakers\": {speakers}, \
       \"translation\": false, \"punctuated\": {punctuated}, \"default\": {is_default}}}"
    )
  };
  let models: Vec<String> = found.iter().map(model).collect();
  let pipeline = match translate {
    Some(name) => format!("true, \"translate_model\": {}", quote(name)),
    None => "false, \"translate_model\": null".to_string(),
  };
  format!("{{\"models\": [{}], \"translate_pipeline\": {pipeline}}}\n", models.join(", "))
}

/// The translation model's name in `GET /models`: a custom model file by its file name, never the
/// server's path to it.
pub(super) fn translate_name(name: &str) -> &str {
  let path = Path::new(name);
  let ext = path.extension().and_then(|e| e.to_str());
  match ext.is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
    true => path.file_name().and_then(|n| n.to_str()).unwrap_or(name),
    false => name,
  }
}

/// Whether `wavo::Model::takes_language` is true for `m`: models with language tokens or prompt
/// hints (multilingual Whisper, Cohere Transcribe, Qwen3-ASR, MOSS, Canary) and single-language
/// models.
fn takes_language(m: &ModelInfo) -> bool {
  let hint = models::family_meta(m.family).map_or(models::LanguageHint::None, |f| f.language_hint);
  let tokens = match hint {
    models::LanguageHint::None => false,
    models::LanguageHint::Multilingual => !m.variant().ends_with(".en"),
    models::LanguageHint::Always => true,
  };
  tokens || m.langs.len() == 1
}

/// Whether `m` provides word or segment timings usable for `diarized_json`.
pub(super) fn supports_diarize(m: &ModelInfo) -> bool {
  models::supports_diarize(m)
}

/// Rejects `diarized_json` / `diarize=true` before loading models whose tokens have no timings.
pub(super) fn check_diarize(m: &ModelInfo, diarize: bool) -> Res<()> {
  if diarize && !supports_diarize(m) {
    let name = m.name;
    let e = format!("diarization needs the time of each word, which {name} doesn't give");
    return Err(fail(400, e + ": use Parakeet, GigaAM, Whisper or MOSS"));
  }
  Ok(())
}

/// Picks a speech-to-text model supporting `code` from CLI-given and downloaded models. When
/// `prefer_given` is true, the first CLI-given model listing `code` wins; otherwise (`model=auto`),
/// the lowest-WER candidate wins, breaking ties in favor of CLI-given models and then catalog
/// order.
pub(super) fn choose_by_language(
  given: &[&'static ModelInfo],
  downloaded: &[&'static ModelInfo],
  code: &str,
  diarize: bool,
  prefer_given: bool,
) -> Option<&'static ModelInfo> {
  let ok = |m: &&&ModelInfo| {
    is_speech_model(m) && (!diarize || supports_diarize(m)) && m.langs.contains(&code)
  };
  if prefer_given && let Some(&m) = given.iter().find(ok) {
    return Some(m);
  }

  let mut pool: Vec<&'static ModelInfo> = given.to_vec();
  for &m in downloaded {
    if !pool.iter().any(|g| g.name == m.name) {
      pool.push(m);
    }
  }
  pool
    .into_iter()
    .enumerate()
    .filter(|(_, m)| ok(&m))
    .min_by(|(i, a), (j, b)| {
      let wa = a.wer(code).unwrap_or(f32::INFINITY);
      let wb = b.wer(code).unwrap_or(f32::INFINITY);
      let a_extra = !given.iter().any(|g| g.name == a.name);
      let b_extra = !given.iter().any(|g| g.name == b.name);
      wa.total_cmp(&wb).then_with(|| a_extra.cmp(&b_extra)).then_with(|| i.cmp(j))
    })
    .map(|(_, m)| m)
}

/// Rejects a requested `language` that the model does not list in `languages`.
pub(super) fn check_language(name: &str, languages: &[String], code: Option<&str>) -> Res<()> {
  let Some(code) = code.filter(|c| !languages.iter().any(|l| l == c)) else { return Ok(()) };
  let msg = match languages.len() {
    0 => format!("{name} doesn't transcribe {code:?}: the model lists no languages"),
    _ => format!(
      "{name} doesn't transcribe {code:?}: supported languages are {}",
      languages.join(", ")
    ),
  };
  Err(fail(400, msg))
}

impl Server {
  /// Whether `m` runs on the backend served.
  pub(super) fn fits(&self, m: &ModelInfo) -> bool {
    self.backend != Backend::NeuralEngine || m.neural_engine()
  }

  /// The downloaded speech-to-text models, the ones given on the command line first (using each
  /// CLI-given model's pinned `ModelInfo` when it shares a name with a newer cache revision).
  pub(super) fn downloaded(&self) -> Vec<&'static ModelInfo> {
    let found = Hub::new().downloaded().into_iter().map(|(m, _)| m);
    let mut found: Vec<_> = found
      .filter(|m| is_speech_model(m))
      .map(|m| self.models.iter().find(|x| x.info.name == m.name).map_or(m, |x| x.info))
      .collect();
    let given = |m: &ModelInfo| self.models.iter().position(|x| x.info.name == m.name);
    found.sort_by_key(|m| given(m).unwrap_or(usize::MAX));
    found
  }

  /// Picks and validates the model for `name`, optional `language`, and `diarize`.
  ///
  /// An explicit known wavo model (`wanted(name)`) is used directly (404 if not downloaded) and
  /// checked against its GGUF `languages()`. Otherwise (`""`, `"auto"`, or an OpenAI alias such as
  /// `"whisper-1"`): without `language`, uses the first CLI-given model; with `language` and
  /// `name == "auto"`, picks the lowest-WER downloaded model for it; with `language` and any other
  /// default/alias, prefers the first CLI-given model that lists it, then falls back to the
  /// lowest-WER downloaded model (or a CLI-given fine-tune whose GGUF carries `language`).
  pub(super) fn select(
    &self,
    name: &str,
    language: Option<&str>,
    diarize: bool,
  ) -> Res<Arc<Loaded>> {
    if let Some(m) = wanted(name) {
      let info =
        self.models.iter().find(|x| x.info == m || x.info.name == name).map_or(m, |x| x.info);
      check_diarize(info, diarize)?;
      let model = self.pick_info(info, name)?;
      check_language(model.info.name, model.model.languages(), language)?;
      return Ok(model);
    }

    let Some(code) = language else {
      check_diarize(self.models[0].info, diarize)?;
      return self.given(0);
    };

    let given: Vec<&'static ModelInfo> = self.models.iter().map(|x| x.info).collect();
    let downloaded: Vec<&'static ModelInfo> =
      self.downloaded().into_iter().filter(|m| self.fits(m)).collect();
    let prefer_given = name != "auto";
    if let Some(m) = choose_by_language(&given, &downloaded, code, diarize, prefer_given) {
      let model = self.pick_info(m, m.name)?;
      check_language(model.info.name, model.model.languages(), Some(code))?;
      return Ok(model);
    }

    // Fine-tunes such as whisper-turbo-he list only their target language in `ModelInfo::langs`,
    // while their GGUF carries all base-model languages (cached at startup in `Given`).
    if let Some(i) = self
      .models
      .iter()
      .position(|g| (!diarize || supports_diarize(g.info)) && g.langs.iter().any(|l| l == code))
    {
      return self.given(i);
    }

    if diarize {
      if let Some(m) = choose_by_language(&given, &downloaded, code, false, prefer_given) {
        check_diarize(m, true)?;
      }
      if let Some(g) = self.models.iter().find(|g| g.langs.iter().any(|l| l == code)) {
        check_diarize(g.info, true)?;
      }
    }

    let catalog: Vec<&'static ModelInfo> = hub::MODELS.iter().filter(|m| self.fits(m)).collect();
    match choose_by_language(&[], &catalog, code, diarize, false) {
      Some(m) => {
        Err(fail(404, format!("no downloaded model transcribes {code}; run: wavo pull {}", m.name)))
      }
      None => Err(fail(400, format!("no model transcribes {code:?}"))),
    }
  }

  /// Picks the [`ModelInfo`] for `(name, language, diarize)` without loading a model when the
  /// request names an alias or `auto`, returning `Ok(None)` if the request routes to a model
  /// outside the loaded set (so `select` handles the 404/400).
  pub(super) fn choose_model_info(
    &self,
    name: &str,
    language: Option<&str>,
    diarize: bool,
  ) -> Option<&'static ModelInfo> {
    if let Some(m) = wanted(name) {
      return Some(
        self.models.iter().find(|x| x.info == m || x.info.name == name).map_or(m, |x| x.info),
      );
    }
    let Some(code) = language else {
      return Some(self.models[0].info);
    };
    let given: Vec<&'static ModelInfo> = self.models.iter().map(|x| x.info).collect();
    let downloaded: Vec<&'static ModelInfo> =
      self.downloaded().into_iter().filter(|m| self.fits(m)).collect();
    let prefer_given = name != "auto";
    if let Some(m) = choose_by_language(&given, &downloaded, code, diarize, prefer_given) {
      return Some(m);
    }
    self
      .models
      .iter()
      .find(|g| (!diarize || supports_diarize(g.info)) && g.langs.iter().any(|l| l == code))
      .map(|g| g.info)
  }
}
