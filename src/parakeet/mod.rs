// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Parakeet TDT: log-mel frontend on the CPU, FastConformer encoder (8× conv subsampling, relative
//! positions) on the GPU, the Neural Engine or the CPU, TDT greedy decoding on the CPU, where the
//! joint also predicts how many frames to advance. Parakeet Ultra adds kestrel's length masking and
//! symbol budget; its voice activity head, which transcribe.cpp runs to split audio past 30 s, is
//! not used. Hotwords bias the decoder as transcribe.cpp's do.

pub mod ane;
mod cpu;
mod decoder;
mod encoder;
pub(crate) mod frontend;
mod gaps;
#[cfg(any(test, feature = "cli"))]
pub(crate) mod multitalker;

use decoder::Decoder;
use encoder::Encoder;
use frontend::{Frontend, MELS};

use crate::ane::{Backend, Target};
use crate::conformer::{self, Attention};
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::gpu::half;
use crate::hotwords::{self, Boost};
use crate::sentencepiece::Tokenizer;
use crate::{Token, Transcript};

/// Encoder frame length: 10 ms hop × subsampling 8.
const FRAME_MS: u32 = 80;

/// A hotword's bonus per matched token, in logits: transcribe.cpp's.
const BOOST: f32 = 3.0;

pub struct Parakeet {
  backend: Backend<Encoder, cpu::Encoder>,
  frontend: Frontend,
  decoder: Decoder,
  tok: Tokenizer,
  /// Tokens left out of the result: unknown and control ones.
  special: Vec<bool>,
  /// kestrel length masking: the mel frames past `pcm.len() / HOP` are padding.
  kestrel: bool,
}

/// Encoder frames of `mel_frames` mel frames: three stride-2 convs over all but the last mel frame,
/// which is padding (NeMo's `get_seq_len` counts `pcm.len() / HOP` frames). It differs from the
/// convs' own output length at 8k + 1 mel frames, where that one frame more, past the end of the
/// speech, would join the self-attention and can lose the transcript of all the others.
fn encoder_frames(mel_frames: usize) -> usize {
  half(half(half(mel_frames - 1)))
}

/// Checks the encoder's metadata and returns its config, subsampling channels and joint size.
fn config(g: &Gguf) -> Result<(conformer::Config, usize, usize)> {
  for (key, want) in [
    ("general.architecture", "parakeet"),
    ("stt.parakeet.head_kind", "tdt"),
    ("stt.parakeet.encoder.att_context_style", "regular"),
    ("tokenizer.ggml.model", "bpe"),
  ] {
    g.check(key, &[want])?;
  }
  g.check("stt.parakeet.encoder.subsampling_factor", &[8u32])?;
  frontend::check(g)?;

  g.check("stt.parakeet.encoder.use_bias", &[false])?;
  g.check("stt.parakeet.encoder.xscaling", &[false])?;
  let cfg = conformer::Config::load(g, "parakeet", Attention::Relative, false)?;
  let pad = (cfg.kernel / 2) as i32;
  for (key, want) in [
    ("att_context_left", -1),
    ("att_context_right", -1),
    ("conv_context_left", pad),
    ("conv_context_right", pad),
  ] {
    g.check(&format!("stt.parakeet.encoder.{key}"), &[want])?;
  }
  let ch = g.get::<u32>("stt.parakeet.encoder.subsampling_channels")? as usize;
  let joint = g.get::<u32>("stt.parakeet.joint.hidden")? as usize;
  Ok((cfg, ch, joint))
}

impl Parakeet {
  pub fn load(g: &Gguf, target: Target) -> Result<Self> {
    let (cfg, ch, joint) = config(g)?;
    let kestrel = match g.optional::<&str>("stt.parakeet.encoder.length_masking")? {
      None | Some("none") => false,
      Some("kestrel") => true,
      Some(other) => bail!("stt.parakeet.encoder.length_masking is {other:?}"),
    };
    let vocab = g.array::<&str>("tokenizer.ggml.tokens")?;
    let types = g.array::<i32>("tokenizer.ggml.token_type")?;
    let unk = g.get::<u32>("tokenizer.ggml.unknown_token_id")? as usize;
    let blank = g.get::<u32>("tokenizer.ggml.blank_token_id")? as usize;
    if types.len() != vocab.len() || blank >= vocab.len() {
      bail!("vocabulary of {} tokens, {} token types, blank {blank}", vocab.len(), types.len());
    }
    // SentencePiece token types 2 and 3: unknown and control.
    let special = (0..vocab.len())
      .map(|i| matches!(types[i], 2 | 3) || i == unk || vocab[i] == "<unk>")
      .collect();

    let backend = Backend::new(
      target,
      |gpu| Encoder::new(gpu, g, cfg, ch, joint),
      || cpu::Encoder::new(g, config(g)?.0, ch, joint),
    )?;
    let gpu = match &backend {
      Backend::Gpu(pair) => Some(&pair.0),
      _ => None,
    };
    let decoder = Decoder::new(g, vocab.len(), blank, gpu)?;
    let scores = g.optional_array::<f32>("tokenizer.ggml.scores")?;
    let tok = Tokenizer::new(&vocab).spelling(&types, scores);
    Ok(Self { backend, frontend: Frontend::new(), decoder, tok, special, kestrel })
  }

  /// The decoder's bias toward `terms`; `None` when it can spell none of them.
  pub fn boost(&self, terms: &[String]) -> Option<Boost> {
    hotwords::build(&self.tok, terms, BOOST, 0)
  }

  pub fn device(&self) -> &crate::Device {
    self.backend.device()
  }

  #[cfg(feature = "cli")]
  pub fn supports_recovery(&self) -> bool {
    self.kestrel
  }

  pub fn transcribe(
    &self,
    pcm: &[f32],
    boost: Option<&Boost>,
    options: &crate::Options,
  ) -> Result<Transcript> {
    let mel =
      if self.kestrel { self.frontend.compute_ultra(pcm) } else { self.frontend.compute(pcm) };
    let mut tokens = self.decode_mel(mel, boost)?;
    // A hotword bonus could make two independent crops agree on a word that wasn't spoken.
    if self.kestrel && options.parakeet_recovery && options.hotwords.is_empty() {
      gaps::recover(pcm, &mut tokens, |clip, retry| {
        let mel = match retry {
          // Both sentence cuts already share one gain. Keep their floors identical.
          gaps::Retry::Sentence => self.frontend.compute(clip),
          gaps::Retry::Repeat => self.frontend.compute_repeat(clip),
        };
        self.decode_mel(mel, None)
      })?;
    }
    let text = tokens.iter().map(|t| t.piece.as_str()).collect::<String>().replace('▁', " ");
    // Runs of spaces collapse to one, and the ends are trimmed.
    let text = text.split(' ').filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ");
    Ok(Transcript { text, tokens, language: None, ..Default::default() })
  }

  fn decode_mel(&self, mel: Vec<f32>, boost: Option<&Boost>) -> Result<Vec<Token>> {
    if mel.is_empty() {
      return Ok(Vec::new());
    }
    // kestrel also masks the subsampling at its valid length, pcm.len() / HOP: all but the last.
    let valid = mel.len() / MELS - self.kestrel as usize;
    let raw = match &self.backend {
      Backend::Gpu(gpu) if self.decoder.is_gpu() => {
        gpu.1.run_device(&gpu.0, &mel, valid, |enc, frames, width, cap| {
          self.decoder.decode_gpu(&gpu.0, enc, frames, width, cap, boost)
        })?
      }
      Backend::Gpu(gpu) => {
        let (enc, width) = gpu.1.run(&gpu.0, &mel, valid)?;
        self.decoder.decode(&enc, width, boost)?
      }
      Backend::Ane(model) => {
        let (enc, width) = ane::run(model, &mel, valid)?;
        self.decoder.decode(&enc, width, boost)?
      }
      Backend::Cpu(encoder) => {
        let (enc, width) = encoder.run(&mel, valid);
        self.decoder.decode(&enc, width, boost)?
      }
    };

    let (ids, frames): (Vec<usize>, Vec<u32>) = raw
      .into_iter()
      .filter(|&(id, _)| !self.special[id as usize])
      .map(|(id, frame)| (id as usize, frame))
      .unzip();
    Ok(
      (ids.iter().zip(frames).zip(self.tok.pieces(&ids)))
        .map(|((&id, frame), piece)| Token { id: id as u32, piece, start_ms: frame * FRAME_MS })
        .collect(),
    )
  }
}

#[cfg(test)]
mod tests {
  #[test]
  fn encoder_frames() {
    let table =
      [(3, 1), (8, 1), (9, 1), (10, 2), (16, 2), (17, 2), (18, 3), (505, 63), (1057, 132)];
    for (mel_frames, want) in table {
      assert_eq!(super::encoder_frames(mel_frames), want, "{mel_frames} mel frames");
    }
  }
}
