// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! GPU execution state, encoder/LM buffer arenas, and the [`Batched`] proof type guaranteeing
//! batched window decoding never pairs with the Neural Engine.

use std::sync::Mutex;

use super::config::Config;
use super::encoder::{Adaptor, AudioEncoder, EncoderSite};
use super::wave::PrefillSlot;
use crate::gpu::{Buffer, Gpu, Groups};
use crate::qwen3::lm::{Buffers as LmBuffers, Lm};
use crate::transformer;

/// GPU-backed MOSS state: encoder + adaptor (either on GPU or on the Neural Engine), Qwen3 LM on
/// GPU, and its reusable activation/KV arena.
pub(super) struct OnGpu {
  pub(super) encoder: EncoderSite,
  pub(super) lm: Lm,
  pub(super) arena: Mutex<Option<Arena>>,
}

/// Proof that the active backend runs batched GPU window decoding: the Qwen3 LM, Whisper audio
/// encoder, and `VQAdaptor` all reside on the GPU (never on the Neural Engine), and the LM head
/// dimension is accepted by `batch_buffers_q8`.
#[derive(Clone, Copy)]
pub(super) struct Batched<'a> {
  pub(super) gpu: &'a Gpu,
  pub(super) encoder: &'a AudioEncoder,
  pub(super) adaptor: &'a Adaptor,
  pub(super) lm: &'a Lm,
  pub(super) arena: &'a Mutex<Option<Arena>>,
}

pub(super) struct EncArena {
  /// Encoder activations for a single 30 s chunk (`1500` frames).
  pub(super) enc_mel: Buffer,
  pub(super) enc_t: transformer::Buffers,
  /// Stacked mel frames for all chunks (`chunks * 3000 * mels`).
  pub(super) enc_mels: Buffer,
  pub(super) enc_chunks: usize,
  /// Trimmed encoder rows concatenated across chunks (`[total_audio * merge][d]`).
  pub(super) adaptor_in: Buffer,
  pub(super) adaptor_out: Buffer,
}

/// Encoder scratch buffers, one variant per [`EncoderSite`].
pub(super) enum EncBuffers {
  Gpu(Box<EncArena>),
  /// On the Neural Engine the encoder writes adaptor embeddings directly into `Arena::adaptor_h`.
  Ane,
}

impl EncBuffers {
  pub(super) fn gpu(&self) -> Option<&EncArena> {
    match self {
      Self::Gpu(enc) => Some(enc),
      Self::Ane => None,
    }
  }

  pub(super) fn enc_chunks(&self) -> Option<usize> {
    self.gpu().map(|e| e.enc_chunks)
  }

  pub(super) fn fits_chunks(&self, chunks: usize) -> bool {
    match self {
      Self::Gpu(enc) => enc.enc_chunks >= chunks,
      Self::Ane => true,
    }
  }
}

/// Persisted wave decode I/O buffers and reusable host scratch vectors.
pub(super) struct WaveBuffers {
  pub(super) out_bufs: [Buffer; 2],
  pub(super) pos_bufs: [Buffer; 2],
  pub(super) read_fast: Buffer,
  pub(super) lanes_cap: usize,
  /// Reused prompt-ID staging buffer for initial wave prefills and lane refills.
  pub(super) ids_bits: Vec<f32>,
  /// Reused copy-range scratch for batched encoder-to-adaptor staging.
  pub(super) copies: Vec<(usize, usize, usize)>,
  /// Reused slot list for grouped prefill passes.
  pub(super) prefill_slots: Vec<PrefillSlot>,
}

pub(super) struct Arena {
  pub(super) enc: EncBuffers,
  pub(super) adaptor_h: Buffer,
  pub(super) max_audio: usize,
  /// Qwen3 LM buffers and prompt/step IDs.
  pub(super) lm: LmBuffers,
  /// Single-lane F16 KV buffers kept alongside a batched Q8_0 `lm` so short calls don't drop
  /// and reallocate the batched arena.
  pub(super) single: Option<LmBuffers>,
  pub(super) ids: Buffer,
  pub(super) ids_len: usize,
  pub(super) read: Buffer,
  pub(super) steps_groups: Groups,
  /// Persisted bind-group cache shared across `fresh`, `spec`, `refill`, and `mark` in waves.
  pub(super) wave_groups: Groups,
  /// Persisted wave decode I/O buffers and reusable host staging scratch.
  pub(super) wave_out: Option<WaveBuffers>,
  /// Extra residual buffers (alongside `lm.x`) so grouped waves prefill several lanes in one
  /// `Lm::record_prefill` layer sweep instead of one sweep per lane.
  pub(super) prefill_x: Vec<Buffer>,
}

/// Allocates GPU encoder and adaptor scratch buffers sized for `enc_chunks` chunks and
/// `audio_rows` adaptor rows.
pub(super) fn alloc_enc_arena(
  gpu: &Gpu,
  cfg: &Config,
  enc_chunks: usize,
  audio_rows: usize,
) -> EncArena {
  let (mels, d, h) = (cfg.audio.mel_bins, cfg.audio.d_model, cfg.text.hidden);
  let (src, mel_frames, merge) =
    (cfg.audio.max_src_pos, cfg.frontend.nb_max_frames, cfg.adaptor.merge_size);
  let hd = d / cfg.audio.heads;
  let batch_max = if gpu.supports_batched_attention(hd) { enc_chunks.min(4) } else { 1 };
  let enc_rows = (batch_max * src).next_multiple_of(64);
  let enc_t = transformer::Buffers {
    x: gpu.buffer(enc_rows * d),
    y: gpu.buffer(enc_rows * d),
    qkv: gpu.buffer((enc_rows * 3 * d).max(2 * src * (3 * mels).next_multiple_of(32))),
    h: gpu.buffer((batch_max * src * cfg.audio.ffn).max(2 * src * d)),
    s: gpu.buffer(gpu.scores_len(src, cfg.audio.heads, hd, false)),
  };
  EncArena {
    enc_mel: gpu.buffer(mel_frames * mels),
    enc_t,
    enc_mels: gpu.buffer(enc_chunks * mel_frames * mels),
    enc_chunks,
    adaptor_in: gpu.buffer((audio_rows * merge) * d),
    adaptor_out: gpu.buffer(audio_rows * h),
  }
}

/// Grows `x` to `need` residual buffers of `rows × h` floats, keeping the arena's.
pub(super) fn ensure_prefill_x(x: &mut Vec<Buffer>, gpu: &Gpu, rows: usize, h: usize, need: usize) {
  while x.len() < need {
    x.push(gpu.buffer(rows * h));
  }
}
