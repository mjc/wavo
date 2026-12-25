// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Canonical model role, architecture, family and timing metadata shared across the library,
//! `hub`, and CLI.

use crate::gguf::ModelHeader;

/// What job a model performs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelRole {
  /// Speech-to-text transcription model, loaded with [`crate::Model`].
  Speech,
  /// Speaker diarization model, loaded with [`crate::Diarizer`].
  Diarization,
  /// Voice activity detector, loaded with [`crate::Vad`].
  Vad,
  /// Speaker-embedding model, loaded with [`crate::SpeakerEmbedder`].
  SpeakerEmbedding,
  /// Text translation model, loaded with [`crate::Translator`].
  Translation,
  /// Soundtrack separation model, loaded with [`crate::Separator`].
  Separation,
}

impl ModelRole {
  /// Classifies a GGUF header read by [`crate::model_header`].
  pub fn from_header(header: &ModelHeader) -> Self {
    if header.diarization {
      return Self::Diarization;
    }
    if header.detector {
      return Self::Vad;
    }
    match header.architecture.as_deref() {
      Some(SPEAKER_EMBEDDING_ARCH) => Self::SpeakerEmbedding,
      Some(SEPARATION_ARCH) => Self::Separation,
      Some(arch) if TRANSLATION_ARCHS.contains(&arch) => Self::Translation,
      _ => Self::Speech,
    }
  }
}

/// How a model times its output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Timing {
  /// Each token has its own time.
  Word,
  /// Only segments have times.
  Segment,
  /// Neither: pieces of audio, no times.
  None,
}

impl Timing {
  /// The timing of a GGUF `general.architecture`: Whisper and MOSS time segments; Moonshine,
  /// Cohere Transcribe, Qwen3-ASR, Canary and Canary-Qwen time none; the rest, and an unknown
  /// file, time words.
  pub fn of_arch(arch: Option<&str>) -> Self {
    arch.and_then(by_arch).map_or(Self::Word, |f| f.timing)
  }

  /// The timing of a catalog `ModelInfo::family` name.
  pub fn of_family(family: &str) -> Self {
    by_family(family).map_or(Self::Word, |f| f.timing)
  }
}

/// Whether a speech family accepts an explicit language hint token or prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LanguageHint {
  /// No per-language token or prompt hint (only single-language models accept their own code).
  None,
  /// Multilingual variants accept a language token; `.en` variants do not.
  Multilingual,
  /// Every variant accepts a language token or prompt hint.
  Always,
}

/// The `general.architecture` of each speech family [`crate::Model::load`] takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
  /// GigaAM (`gigaam`).
  Gigaam,
  /// Parakeet (`parakeet`).
  Parakeet,
  /// Whisper (`whisper`).
  Whisper,
  /// Moonshine (`moonshine`).
  Moonshine,
  /// Cohere Transcribe 2 (`cohere_v2`).
  Cohere,
  /// Qwen3-ASR (`qwen3_asr`).
  Qwen3,
  /// MOSS Transcribe Diarize (`moss_transcribe_diarize`).
  Moss,
  /// Canary (`canary`).
  Canary,
  /// Canary-Qwen (`canary_qwen`).
  CanaryQwen,
}

impl Arch {
  /// Its GGUF `general.architecture` string.
  pub const fn name(self) -> &'static str {
    match self {
      Self::Gigaam => "gigaam",
      Self::Parakeet => "parakeet",
      Self::Whisper => "whisper",
      Self::Moonshine => "moonshine",
      Self::Cohere => "cohere_v2",
      Self::Qwen3 => "qwen3_asr",
      Self::Moss => "moss_transcribe_diarize",
      Self::Canary => "canary",
      Self::CanaryQwen => "canary_qwen",
    }
  }

  /// The architecture `name` stands for, or `None` for one wavo doesn't run as speech-to-text.
  pub fn from_name(name: &str) -> Option<Self> {
    FAMILIES.iter().filter_map(|f| f.arch).find(|a| a.name() == name)
  }

  /// The canonical metadata row for this speech architecture.
  pub fn meta(self) -> &'static FamilyMeta {
    FAMILIES.iter().find(|f| f.arch == Some(self)).expect("every Arch is in FAMILIES")
  }

  /// `name`'s architecture, or the error naming the architectures wavo runs.
  pub(crate) fn parse(name: &str) -> crate::Result<Self> {
    Self::from_name(name).ok_or_else(|| {
      crate::Error::Model(format!(
        "general.architecture is {name:?}, only {} are supported",
        supported_arches()
      ))
    })
  }
}

/// Metadata for a model family in `hub::MODELS` or a GGUF header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FamilyMeta {
  /// Display family name (`ModelInfo::family`), e.g. `"Parakeet"`, `"Qwen3-ASR"`.
  pub family: &'static str,
  /// Speech architecture, if this family is loaded by [`crate::Model`].
  pub arch: Option<Arch>,
  /// Default role for models in this family (`gigaam-vad` overrides `GigaAM` to `ModelRole::Vad`).
  pub role: ModelRole,
  /// Output timestamp granularity.
  pub timing: Timing,
  /// Whether the family accepts an explicit language hint.
  pub language_hint: LanguageHint,
  /// Whether the family emits speaker-attributed utterances natively.
  pub speakers: bool,
}

/// Every model family known to wavo, speech and non-speech alike.
pub const FAMILIES: &[FamilyMeta] = &[
  FamilyMeta {
    family: "GigaAM",
    arch: Some(Arch::Gigaam),
    role: ModelRole::Speech,
    timing: Timing::Word,
    language_hint: LanguageHint::None,
    speakers: false,
  },
  FamilyMeta {
    family: "Parakeet",
    arch: Some(Arch::Parakeet),
    role: ModelRole::Speech,
    timing: Timing::Word,
    language_hint: LanguageHint::None,
    speakers: false,
  },
  FamilyMeta {
    family: "Whisper",
    arch: Some(Arch::Whisper),
    role: ModelRole::Speech,
    timing: Timing::Segment,
    language_hint: LanguageHint::Multilingual,
    speakers: false,
  },
  FamilyMeta {
    family: "Moonshine",
    arch: Some(Arch::Moonshine),
    role: ModelRole::Speech,
    timing: Timing::None,
    language_hint: LanguageHint::None,
    speakers: false,
  },
  FamilyMeta {
    family: "Cohere",
    arch: Some(Arch::Cohere),
    role: ModelRole::Speech,
    timing: Timing::None,
    language_hint: LanguageHint::Always,
    speakers: false,
  },
  FamilyMeta {
    family: "Qwen3-ASR",
    arch: Some(Arch::Qwen3),
    role: ModelRole::Speech,
    timing: Timing::None,
    language_hint: LanguageHint::Always,
    speakers: false,
  },
  FamilyMeta {
    family: "MOSS",
    arch: Some(Arch::Moss),
    role: ModelRole::Speech,
    timing: Timing::Segment,
    language_hint: LanguageHint::Always,
    speakers: true,
  },
  FamilyMeta {
    family: "Canary",
    arch: Some(Arch::Canary),
    role: ModelRole::Speech,
    timing: Timing::None,
    language_hint: LanguageHint::Always,
    speakers: false,
  },
  FamilyMeta {
    family: "Canary-Qwen",
    arch: Some(Arch::CanaryQwen),
    role: ModelRole::Speech,
    timing: Timing::None,
    language_hint: LanguageHint::None,
    speakers: false,
  },
  FamilyMeta {
    family: "Sortformer",
    arch: None,
    role: ModelRole::Diarization,
    timing: Timing::None,
    language_hint: LanguageHint::None,
    speakers: false,
  },
  FamilyMeta {
    family: "Translation",
    arch: None,
    role: ModelRole::Translation,
    timing: Timing::None,
    language_hint: LanguageHint::None,
    speakers: false,
  },
  FamilyMeta {
    family: "ReDimNet",
    arch: None,
    role: ModelRole::SpeakerEmbedding,
    timing: Timing::None,
    language_hint: LanguageHint::None,
    speakers: false,
  },
  FamilyMeta {
    family: "DBS-TIGER",
    arch: None,
    role: ModelRole::Separation,
    timing: Timing::None,
    language_hint: LanguageHint::None,
    speakers: false,
  },
];

/// GGUF `general.architecture` values recognized by the CLI as text translation models.
/// (`llama` is intentionally excluded so arbitrary LLM GGUFs are not misclassified.)
pub const TRANSLATION_ARCHS: &[&str] = &["qwen35", "hunyuan-dense", "qwen3", "gemma3", "gemma4"];

/// GGUF `general.architecture` value for speaker-embedding models.
pub const SPEAKER_EMBEDDING_ARCH: &str = "redimnet";

/// GGUF `general.architecture` value for soundtrack separation models.
pub const SEPARATION_ARCH: &str = "dbs_tiger";

/// Family metadata for a GGUF `general.architecture` name.
pub fn by_arch(arch: &str) -> Option<&'static FamilyMeta> {
  FAMILIES.iter().find(|f| f.arch.is_some_and(|a| a.name() == arch))
}

/// Family metadata for a catalog `ModelInfo::family` name.
pub fn by_family(family: &str) -> Option<&'static FamilyMeta> {
  FAMILIES.iter().find(|f| f.family == family)
}

fn supported_arches() -> String {
  let names: Vec<&str> = FAMILIES.iter().filter_map(|f| Some(f.arch?.name())).collect();
  match names.split_last() {
    Some((last, rest)) if !rest.is_empty() => format!("{} and {last}", rest.join(", ")),
    Some((only, _)) => (*only).into(),
    None => String::new(),
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn families_are_unique_and_round_trip() {
    for (i, a) in FAMILIES.iter().enumerate() {
      assert_eq!(by_family(a.family), Some(a), "{}", a.family);
      if let Some(arch) = a.arch {
        assert_eq!(a.role, ModelRole::Speech, "{}", a.family);
        assert_eq!(Arch::from_name(arch.name()), Some(arch));
        assert_eq!(by_arch(arch.name()), Some(a));
        assert_eq!(arch.meta(), a);
        assert_eq!(Timing::of_arch(Some(arch.name())), a.timing);
        assert_eq!(Timing::of_family(a.family), a.timing);
      }
      for b in &FAMILIES[i + 1..] {
        assert_ne!(a.family, b.family);
        if let (Some(aa), Some(ab)) = (a.arch, b.arch) {
          assert_ne!(aa, ab);
          assert_ne!(aa.name(), ab.name());
        }
      }
    }
    assert_eq!(Timing::of_arch(None), Timing::Word);
    assert_eq!(Timing::of_arch(Some("unknown")), Timing::Word);
    assert_eq!(Timing::of_family("Unknown"), Timing::Word);
  }

  #[test]
  fn parse_error_names_every_supported_arch() {
    let err = Arch::parse("llama").unwrap_err().to_string();
    assert_eq!(
      err,
      "invalid model: general.architecture is \"llama\", only gigaam, parakeet, whisper, moonshine, \
       cohere_v2, qwen3_asr, moss_transcribe_diarize, canary and canary_qwen are supported"
    );
  }

  #[test]
  fn header_role_classification() {
    let hdr = |architecture: Option<&str>, diarization: bool, detector: bool| ModelHeader {
      architecture: architecture.map(str::to_owned),
      diarization,
      detector,
    };
    assert_eq!(ModelRole::from_header(&hdr(Some("parakeet"), true, false)), ModelRole::Diarization);
    assert_eq!(ModelRole::from_header(&hdr(Some("gigaam"), false, true)), ModelRole::Vad);
    assert_eq!(
      ModelRole::from_header(&hdr(Some(SPEAKER_EMBEDDING_ARCH), false, false)),
      ModelRole::SpeakerEmbedding
    );
    assert_eq!(
      ModelRole::from_header(&hdr(Some(SEPARATION_ARCH), false, false)),
      ModelRole::Separation
    );
    for &arch in TRANSLATION_ARCHS {
      assert_eq!(
        ModelRole::from_header(&hdr(Some(arch), false, false)),
        ModelRole::Translation,
        "{arch}"
      );
    }
    assert_eq!(ModelRole::from_header(&hdr(Some("llama"), false, false)), ModelRole::Speech);
    assert_eq!(ModelRole::from_header(&hdr(Some("whisper"), false, false)), ModelRole::Speech);
    assert_eq!(ModelRole::from_header(&hdr(None, false, false)), ModelRole::Speech);
  }
}
