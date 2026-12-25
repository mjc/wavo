// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use std::collections::HashMap;

use super::relink::cosine;
use crate::error::{Result, bail};
use crate::{AcousticEvent, Utterance};

pub(crate) const EMB_DIM: usize = 192;
pub(super) const NORM_TOL: f64 = 1e-2;

/// Minimum clean audio samples (1 s at 16 kHz) required to compute a speaker embedding.
pub(super) const MIN_EMBED_SAMPLES: usize = 16_000;
/// Maximum clean audio samples (6 s at 16 kHz) concatenated per speaker cluster.
pub(super) const MAX_EMBED_SAMPLES: usize = 96_000;
/// Maximum longest non-overlapping spans concatenated per speaker cluster.
pub(super) const MAX_EMBED_SPANS: usize = 3;
/// Default average-linkage cosine threshold for merging ReDimNet2+ speaker embeddings.
pub(super) const DEFAULT_CLUSTER_COS: f64 = 0.40;

/// A finite, non-zero, L2-normalized `f32` embedding vector.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct UnitVec(Vec<f32>);

impl UnitVec {
  /// L2-normalizes `raw`, rejecting empty, non-finite, or near-zero-norm vectors.
  pub(crate) fn from_raw(mut raw: Vec<f32>, label: &str) -> Result<Self> {
    if raw.is_empty() {
      bail!("{label}: embedding must not be empty");
    }
    let mut norm_sq = 0.0f64;
    for &x in &raw {
      if !x.is_finite() {
        bail!("{label}: embedding contains non-finite value");
      }
      let xf = x as f64;
      norm_sq += xf * xf;
    }
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
      bail!("{label}: embedding must be non-zero");
    }
    for x in &mut raw {
      *x = ((*x as f64) / norm) as f32;
    }
    Ok(Self(raw))
  }

  /// Validates that `raw` is non-empty, finite, and already L2-normalized within `NORM_TOL`.
  pub(crate) fn from_normalized(raw: &[f32], label: &str) -> Result<Self> {
    if raw.is_empty() {
      bail!("{label}: embedding must not be empty");
    }
    let mut norm_sq = 0.0f64;
    for &x in raw {
      if !x.is_finite() {
        bail!("{label}: embedding contains non-finite value");
      }
      let xf = x as f64;
      norm_sq += xf * xf;
    }
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || (norm - 1.0).abs() > NORM_TOL {
      bail!("{label}: embedding is not L2-normalized (norm={norm:.4})");
    }
    Ok(Self(raw.to_vec()))
  }

  pub(crate) fn len(&self) -> usize {
    self.0.len()
  }

  pub(crate) fn into_vec(self) -> Vec<f32> {
    self.0
  }

  pub(crate) fn cosine(&self, other: &Self) -> f64 {
    debug_assert_eq!(self.0.len(), other.0.len());
    cosine(&self.0, &other.0)
  }
}

/// Raw caller/model speaker identifier before compact slot mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct RawSpeaker(pub(crate) u32);

/// Compact 0-based slot mapping for distinct [`RawSpeaker`] IDs present in an utterance/event
/// slice. Prevents `max_id + 1` allocations when raw speaker IDs are sparse or large (e.g.
/// `u32::MAX`).
pub(crate) struct SpeakerTable {
  ids: Vec<RawSpeaker>,
  index: HashMap<RawSpeaker, usize>,
}

impl SpeakerTable {
  pub(crate) fn from_slices(utterances: &[Utterance], events: &[AcousticEvent]) -> Self {
    let mut ids: Vec<RawSpeaker> = utterances
      .iter()
      .filter_map(|u| u.speaker)
      .chain(events.iter().filter_map(|e| e.speaker))
      .map(RawSpeaker)
      .collect();
    ids.sort_unstable();
    ids.dedup();
    let index = ids.iter().enumerate().map(|(slot, &raw)| (raw, slot)).collect();
    Self { ids, index }
  }

  pub(crate) fn len(&self) -> usize {
    self.ids.len()
  }

  pub(crate) fn is_empty(&self) -> bool {
    self.ids.is_empty()
  }

  pub(crate) fn ids(&self) -> &[RawSpeaker] {
    &self.ids
  }

  pub(crate) fn slot(&self, raw: u32) -> usize {
    self.index[&RawSpeaker(raw)]
  }
}

/// Constituent raw-speaker observation merged into a [`SpeakerProfile`].
#[non_exhaustive]
#[derive(Debug, Clone, Default)]
pub struct SpeakerMember {
  /// Total utterance duration attributed to this raw speaker ID, in milliseconds.
  pub speech_ms: u64,
  /// Clean non-overlapping speech sampled for embedding this raw speaker ID, in milliseconds.
  pub clean_ms: u64,
  /// Non-overlapping spans `(start_ms, end_ms)` sampled to compute `embedding` (up to 3).
  pub spans: Vec<(u32, u32)>,
  /// L2-normalized embedding for this raw speaker ID, or `None` when under 1.0 s of clean speech.
  pub embedding: Option<Vec<f32>>,
}

/// Voiceprint summary for one canonical speaker returned by
/// [`crate::SpeakerEmbedder::relink_profiles`].
#[non_exhaustive]
#[derive(Debug, Clone, Default)]
pub struct SpeakerProfile {
  /// Canonical 0-based speaker index matching [`Utterance::speaker`].
  pub id: u32,
  /// Total utterance duration attributed to this speaker, in milliseconds.
  pub speech_ms: u64,
  /// Total clean non-overlapping speech sampled for embedding across merged raw IDs, in ms.
  pub clean_ms: u64,
  /// Number of raw speaker IDs merged into this canonical speaker.
  pub merged_from: usize,
  /// Minimum pairwise cosine similarity among embedded raw IDs merged into this speaker, or
  /// `None` when fewer than two raw IDs had embeddings.
  pub min_pair_cos: Option<f64>,
  /// L2-normalized 192-d embedding (duration-weighted mean of merged raw ID embeddings), or
  /// `None` when no raw ID had at least 1.0 s of clean non-overlapping speech.
  pub embedding: Option<Vec<f32>>,
  /// Constituent raw-speaker observations merged into this profile, ordered deterministically by
  /// first sampled span and descending speech duration.
  pub members: Vec<SpeakerMember>,
}
