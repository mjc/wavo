// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Speaker-conditioned alternatives for the CLI. The primary transcript never enters this path.

use std::path::Path;

use crate::ane::ComputeTarget;
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::gpu::Gpu;
use crate::parakeet::multitalker::{
  ChunkScratch, Diarization, MaskOptions, MultiTalkerModel, align_sortformer_10ms_to_80ms,
};
use crate::speakers::uncertain::{UncertaintyConfig, detect_overlap_from_probs};
use crate::whisper::dicow::{DiCoW, StnoMask};
use crate::{Backend, Diarizer, Transcript, Utterance};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Model {
  MultiTalker,
  DiCoW,
}

impl Model {
  pub fn name(self) -> &'static str {
    match self {
      Self::MultiTalker => "multitalker",
      Self::DiCoW => "dicow",
    }
  }

  pub fn cached_path(self) -> std::path::PathBuf {
    let file = match self {
      Self::MultiTalker => {
        "models--nvidia--multitalker-parakeet-streaming-0.6b-v1/snapshots/8749fc71fd6e2d88ef230159bbf2aea69b524ee1/multitalker-parakeet-Q8_0.gguf"
      }
      Self::DiCoW => {
        "models--BUT-FIT--DiCoW_v3_3/snapshots/c34b64d9a9c5148c65fd355bb188d60343a6b44f/dicow-Q8_0.gguf"
      }
    };
    crate::hub::Hub::new().root().join(file)
  }
}

#[non_exhaustive]
pub struct Decoder(Engine);

enum Engine {
  MultiTalker(Box<(Gpu, MultiTalkerModel, ChunkScratch)>),
  DiCoW(Box<DiCoW>),
}

impl Decoder {
  pub fn load(model: Model, path: &Path, backend: Backend) -> Result<Self> {
    let target = ComputeTarget::resolve(backend, "overlap decoding runs")?;
    let g = Gguf::open(path)?;
    Ok(Self(match model {
      Model::MultiTalker => {
        let ComputeTarget::Gpu(index) = target else {
          bail!("MultiTalker requires a GPU");
        };
        let mut gpu = Gpu::new(true, index)?;
        gpu.prepare_streaming_attention();
        let mt = MultiTalkerModel::load(&gpu, &g, path.metadata()?.len() as usize)?;
        let scratch = mt.scratch(&gpu);
        Engine::MultiTalker(Box::new((gpu, mt, scratch)))
      }
      Model::DiCoW => Engine::DiCoW(Box::new(DiCoW::load(&g, target.into())?)),
    }))
  }

  /// Return padded interval bounds in milliseconds and speaker slots local to this window.
  pub fn candidates(&self, diarizer: &Diarizer, pcm: &[f32]) -> Result<Vec<Utterance>> {
    let probs = diarizer.0.probabilities(pcm)?;
    let n = diarizer.0.speakers();
    let intervals = detect_overlap_from_probs(
      &probs,
      n,
      (pcm.len() / 16) as u32,
      10,
      &UncertaintyConfig::default(),
    )?;
    let mut out = Vec::new();
    for interval in intervals {
      let start = interval.start_ms as usize;
      let end = interval.end_ms as usize;
      let frames = &probs[start / 10 * n..(end.div_ceil(10) * n).min(probs.len())];
      let audio = &pcm[start * 16..end * 16];
      let decoded = match &self.0 {
        Engine::MultiTalker(mt) => {
          let (gpu, model, scratch) = mt.as_ref();
          let (p, t_diar) = align_sortformer_10ms_to_80ms(frames, n)?;
          model.transcribe_multitalker_sequential_with_options(
            gpu,
            scratch,
            Diarization { probs_80ms: &p, t_diar, n_spk: n },
            audio,
            MaskOptions::overlap_retry(Some(160)),
          )?
        }
        Engine::DiCoW(model) => dicow(model, audio, frames, n, &interval.speakers)?,
      };
      for (slot, t) in decoded {
        if !t.text.trim().is_empty() && interval.speakers.contains(&(slot as u32)) {
          out.push(Utterance {
            start_ms: interval.start_ms,
            end_ms: interval.end_ms,
            speaker: Some(slot as u32),
            text: t.text,
            ..Default::default()
          });
        }
      }
    }
    Ok(out)
  }
}

fn dicow(
  model: &DiCoW,
  pcm: &[f32],
  probs: &[f32],
  n: usize,
  slots: &[u32],
) -> Result<Vec<(usize, Transcript)>> {
  // Average adjacent 10 ms rows into one 20 ms STNO frame, preserving a final odd row.
  let frames = probs.len().div_ceil(2 * n);
  let mut activity = vec![Vec::with_capacity(frames); n];
  for pair in probs.chunks(2 * n) {
    for (i, row) in activity.iter_mut().enumerate() {
      row.push((pair[i] + pair.get(n + i).copied().unwrap_or(pair[i])) * 0.5);
    }
  }
  let masks = slots
    .iter()
    .map(|&s| StnoMask::from_activity(&activity, frames, Some(s as usize)))
    .collect::<Result<Vec<_>>>()?;
  let (texts, _) = model.transcribe_speakers(pcm, &masks, model.language_index("en"))?;
  Ok(slots.iter().map(|&s| s as usize).zip(texts).collect())
}
