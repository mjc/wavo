// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Bounded per-speaker reservoir of clean non-overlapping audio spans collected during streaming
//! transcription, matching `relink_speakers`'s clip selection without retaining full audio in RAM.

use std::collections::HashMap;

use super::{
  MAX_EMBED_SAMPLES, MAX_EMBED_SPANS, MIN_EMBED_SAMPLES, RawSpeaker, SpeakerTable,
  collect_clean_spans,
};
use crate::{AcousticEvent, Utterance};

/// One clean non-overlapping audio span stored for a raw speaker ID.
#[derive(Debug, Clone)]
pub(crate) struct StoredSpan {
  pub(crate) start_ms: u32,
  pub(crate) end_ms: u32,
  /// Full span length in samples before capping stored PCM to [`MAX_EMBED_SAMPLES`], so ranking
  /// matches full-PCM `relink_speakers` exactly.
  orig_len: usize,
  pcm: Vec<f32>,
}

/// Top clean spans retained for one raw speaker ID.
///
/// Exact parity invariant: keep up to [`MAX_EMBED_SPANS`] spans ordered by descending `orig_len`,
/// with each span's stored PCM capped to the remaining budget `MAX_EMBED_SAMPLES - prefix_len`
/// (where `prefix_len` is the sum of earlier spans' `orig_len`) so total retained PCM never
/// exceeds [`MAX_EMBED_SAMPLES`]. Evict trailing slots once earlier spans cover
/// `MAX_EMBED_SAMPLES` (because no later span can push them into the concatenated 6 s prefix).
#[derive(Debug, Clone, Default)]
struct SpeakerBucket {
  spans: Vec<StoredSpan>,
}

impl SpeakerBucket {
  fn push(&mut self, start_ms: u32, end_ms: u32, pcm: &[f32]) {
    self.push_span(start_ms, end_ms, pcm.len(), pcm);
  }

  fn push_span(&mut self, start_ms: u32, end_ms: u32, orig_len: usize, pcm: &[f32]) {
    if pcm.is_empty() || orig_len == 0 {
      return;
    }
    // Fast skip when existing retained spans already dominate this span and cover 6 s.
    if !self.spans.is_empty() && self.spans[0].orig_len >= MAX_EMBED_SAMPLES {
      return;
    }
    if self.spans.len() >= 2
      && self.spans[0].orig_len.saturating_add(self.spans[1].orig_len) >= MAX_EMBED_SAMPLES
      && orig_len <= self.spans[1].orig_len
    {
      return;
    }
    if self.spans.len() >= MAX_EMBED_SPANS && orig_len <= self.spans[MAX_EMBED_SPANS - 1].orig_len {
      return;
    }

    let pos = self.spans.partition_point(|s| s.orig_len >= orig_len);
    let prefix_len = self.spans[..pos].iter().fold(0usize, |acc, s| acc.saturating_add(s.orig_len));
    let budget = MAX_EMBED_SAMPLES.saturating_sub(prefix_len);
    if budget == 0 {
      return;
    }
    let keep = orig_len.min(budget).min(pcm.len());
    let stored = StoredSpan { start_ms, end_ms, orig_len, pcm: pcm[..keep].to_vec() };
    self.spans.insert(pos, stored);
    self.trim();
  }

  fn merge_from(&mut self, other: SpeakerBucket) {
    for s in other.spans {
      // Preserve `s.orig_len`: trailing spans were already capped to the remaining 6 s budget
      // behind `other`'s earlier spans, which are pushed into `self` first.
      self.push_span(s.start_ms, s.end_ms, s.orig_len, &s.pcm);
    }
  }

  fn trim(&mut self) {
    if self.spans.len() > MAX_EMBED_SPANS {
      self.spans.truncate(MAX_EMBED_SPANS);
    }
    let mut prefix_len = 0usize;
    let mut keep_count = 0usize;
    for s in &mut self.spans {
      let budget = MAX_EMBED_SAMPLES.saturating_sub(prefix_len);
      if budget == 0 {
        break;
      }
      if s.pcm.len() > budget {
        s.pcm.truncate(budget);
        s.pcm.shrink_to_fit();
      }
      prefix_len = prefix_len.saturating_add(s.orig_len);
      keep_count += 1;
    }
    self.spans.truncate(keep_count);
  }

  /// Concatenates retained spans up to [`MAX_EMBED_SAMPLES`], returning `(pcm, used_ranges)`.
  fn build_clip(&self, clip: &mut Vec<f32>) -> Vec<(u32, u32)> {
    clip.clear();
    let want = self
      .spans
      .iter()
      .take(MAX_EMBED_SPANS)
      .map(|s| s.pcm.len())
      .sum::<usize>()
      .min(MAX_EMBED_SAMPLES);
    if clip.capacity() < want {
      clip.reserve_exact(want);
    }
    let mut used = Vec::new();
    for s in self.spans.iter().take(MAX_EMBED_SPANS) {
      let take = s.pcm.len().min(MAX_EMBED_SAMPLES.saturating_sub(clip.len()));
      if take == 0 {
        break;
      }
      clip.extend_from_slice(&s.pcm[..take]);
      used.push((s.start_ms, s.start_ms.saturating_add((take / 16) as u32)));
      if clip.len() >= MAX_EMBED_SAMPLES {
        break;
      }
    }
    used
  }
}

/// Bounded per-speaker reservoir of clean non-overlapping audio spans collected while streaming.
///
/// Not part of wavo's public API: it exists for `wavo serve` to run speaker clustering and voice
/// profiles after streaming long audio without retaining the full decoded PCM in RAM.
#[doc(hidden)]
#[derive(Debug, Clone, Default)]
pub struct SpanReservoir {
  buckets: HashMap<u32, SpeakerBucket>,
}

/// Prepared embedding clip extracted from a [`SpanReservoir`] for one raw speaker slot.
pub(crate) struct ReservoirClip {
  pub(crate) clean_ms: u64,
  pub(crate) spans: Vec<(u32, u32)>,
  pub(crate) pcm: Option<Vec<f32>>,
}

impl SpanReservoir {
  /// Creates an empty reservoir.
  pub(crate) fn new() -> Self {
    Self::default()
  }

  /// Adds one clean non-overlapping audio span for raw `speaker`.
  pub(crate) fn push(&mut self, speaker: u32, start_ms: u32, end_ms: u32, pcm: &[f32]) {
    self.buckets.entry(speaker).or_default().push(start_ms, end_ms, pcm);
  }

  /// Populates the reservoir from a full single-window PCM slice and its attributed utterances.
  pub(crate) fn capture_utterances(
    &mut self,
    pcm: &[f32],
    utterances: &[Utterance],
    events: &[AcousticEvent],
  ) {
    let table = SpeakerTable::from_slices(utterances, events);
    if table.is_empty() {
      return;
    }
    let spans = collect_clean_spans(utterances, &table);
    for (slot, list) in spans.into_iter().enumerate() {
      let spk = table.ids()[slot].0;
      for (a_ms, b_ms) in list {
        let a = (a_ms as usize).saturating_mul(16).min(pcm.len());
        let b = (b_ms as usize).saturating_mul(16).min(pcm.len());
        if b > a {
          self.push(spk, a_ms, b_ms, &pcm[a..b]);
        }
      }
    }
  }

  /// Remaps and merges speaker buckets after `apply_speaker_map_slice` compacts speaker IDs.
  pub(crate) fn remap_and_merge(&mut self, remap: &[u32], dense: &HashMap<u32, u32>) {
    if remap.is_empty() && dense.is_empty() {
      return;
    }
    let old = std::mem::take(&mut self.buckets);
    let mut merged: HashMap<u32, SpeakerBucket> = HashMap::new();
    for (raw, bucket) in old {
      let target = remap.get(raw as usize).copied().unwrap_or(raw);
      let Some(&canon) = dense.get(&target) else { continue };
      match merged.entry(canon) {
        std::collections::hash_map::Entry::Vacant(e) => {
          e.insert(bucket);
        }
        std::collections::hash_map::Entry::Occupied(mut e) => {
          e.get_mut().merge_from(bucket);
        }
      }
    }
    self.buckets = merged;
  }

  fn extract_clip(&self, speaker: u32, buf: &mut Vec<f32>) -> ReservoirClip {
    let Some(bucket) = self.buckets.get(&speaker) else {
      return ReservoirClip { clean_ms: 0, spans: Vec::new(), pcm: None };
    };
    let spans = bucket.build_clip(buf);
    if buf.len() >= MIN_EMBED_SAMPLES {
      ReservoirClip { clean_ms: (buf.len() / 16) as u64, spans, pcm: Some(std::mem::take(buf)) }
    } else {
      ReservoirClip { clean_ms: 0, spans, pcm: None }
    }
  }

  /// Extracts prepared embedding clips for each speaker slot `0..n`.
  #[cfg(test)]
  pub(crate) fn build_clips(&self, n: usize) -> Vec<ReservoirClip> {
    let mut out = Vec::with_capacity(n);
    let mut buf = Vec::new();
    for i in 0..n {
      out.push(self.extract_clip(i as u32, &mut buf));
    }
    out
  }

  /// Extracts prepared embedding clips for each raw speaker ID in `ids`.
  pub(crate) fn build_clips_for(&self, ids: &[RawSpeaker]) -> Vec<ReservoirClip> {
    let mut out = Vec::with_capacity(ids.len());
    let mut buf = Vec::new();
    for &raw in ids {
      out.push(self.extract_clip(raw.0, &mut buf));
    }
    out
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn bucket_matches_full_pcm_top_three_selection_and_bounds_memory() {
    let s1 = vec![1.0f32; 4 * 16_000];
    let s2 = vec![2.0f32; 3 * 16_000];
    let s3 = vec![3.0f32; 2 * 16_000];
    let s4 = vec![4.0f32; 5 * 16_000];

    let mut b = SpeakerBucket::default();
    b.push(0, 4000, &s1);
    b.push(5000, 8000, &s2);
    // Slot 0 (4s) + slot 1 (3s) >= 6s, so 2s span is evicted immediately.
    b.push(9000, 11000, &s3);
    assert_eq!(b.spans.len(), 2);
    // Later 5s span replaces slot 0; old 4s becomes slot 1 (contributing 1s).
    b.push(12000, 17000, &s4);
    assert_eq!(b.spans.len(), 2);
    assert_eq!(b.spans[0].start_ms, 12000);
    assert_eq!(b.spans[1].start_ms, 0);

    let mut clip = Vec::new();
    let used = b.build_clip(&mut clip);
    assert_eq!(clip.len(), MAX_EMBED_SAMPLES);
    assert_eq!(used, vec![(12000, 17000), (0, 1000)]);
    assert!(clip[..5 * 16_000].iter().all(|&v| v == 4.0));
    assert!(clip[5 * 16_000..].iter().all(|&v| v == 1.0));

    // A single >= 6s span drops all shorter spans immediately.
    let s6 = vec![6.0f32; 7 * 16_000];
    b.push(20000, 27000, &s6);
    assert_eq!(b.spans.len(), 1);
    assert_eq!(b.spans[0].pcm.len(), MAX_EMBED_SAMPLES);
  }

  #[test]
  fn remap_and_merge_combines_merged_buckets_into_compact_ids() {
    let mut r = SpanReservoir::new();
    let a = vec![1.0f32; 2 * 16_000];
    let b = vec![2.0f32; 3 * 16_000];
    let c = vec![3.0f32; 2 * 16_000];
    r.push(0, 0, 2000, &a);
    r.push(2, 5000, 8000, &b);
    r.push(3, 9000, 11000, &c);
    // Raw 0 and 2 merged into target 0 -> compact 1; raw 3 -> target 3 -> compact 0.
    let remap = [0u32, 1, 0, 3];
    let dense = HashMap::from([(3u32, 0u32), (0u32, 1u32)]);
    r.remap_and_merge(&remap, &dense);

    let clips = r.build_clips(2);
    assert_eq!(clips[0].clean_ms, 2000);
    assert_eq!(clips[0].spans, vec![(9000, 11000)]);
    assert_eq!(clips[1].clean_ms, 5000);
    assert_eq!(clips[1].spans, vec![(5000, 8000), (0, 2000)]);
  }

  #[test]
  fn push_and_build_clips_for_handles_huge_sparse_id() {
    let mut r = SpanReservoir::new();
    let pcm = vec![1.0f32; 2 * 16_000];
    let big = u32::MAX - 1;
    r.push(big, 0, 2000, &pcm);
    assert_eq!(r.buckets.len(), 1);
    let clips = r.build_clips_for(&[RawSpeaker(big)]);
    assert_eq!(clips.len(), 1);
    assert_eq!(clips[0].clean_ms, 2000);
    assert_eq!(clips[0].spans, vec![(0, 2000)]);
  }

  #[test]
  fn bucket_caps_trailing_slot_pcm_to_remaining_budget() {
    let s1 = vec![1.0f32; 5_990 * 16]; // 5.99 s = 95_840 samples
    let s2 = vec![2.0f32; 5_990 * 16]; // 5.99 s = 95_840 samples
    let s3 = vec![3.0f32; 5_999 * 16]; // 5.999 s = 95_984 samples

    let mut b = SpeakerBucket::default();
    b.push(0, 5_990, &s1);
    b.push(10_000, 15_990, &s2);
    assert_eq!(b.spans.len(), 2);
    assert_eq!(b.spans[0].pcm.len(), 95_840);
    assert_eq!(b.spans[1].pcm.len(), 160);
    let total_len: usize = b.spans.iter().map(|s| s.pcm.len()).sum();
    let total_cap: usize = b.spans.iter().map(|s| s.pcm.capacity()).sum();
    assert!(total_len <= MAX_EMBED_SAMPLES, "total_len={total_len}");
    assert!(total_cap <= MAX_EMBED_SAMPLES, "total_cap={total_cap}");

    let mut clip = Vec::new();
    let used = b.build_clip(&mut clip);
    assert_eq!(clip.len(), MAX_EMBED_SAMPLES);
    assert_eq!(used, vec![(0, 5_990), (10_000, 10_010)]);
    assert!(clip[..95_840].iter().all(|&v| v == 1.0));
    assert!(clip[95_840..].iter().all(|&v| v == 2.0));

    // A later longer span replacing slot 0 truncates and shrinks old slot 0 to 16 samples.
    b.push(20_000, 25_999, &s3);
    assert_eq!(b.spans.len(), 2);
    assert_eq!(b.spans[0].pcm.len(), 95_984);
    assert_eq!(b.spans[1].pcm.len(), 16);
    assert_eq!(b.spans[1].pcm.capacity(), 16);
    let total_len: usize = b.spans.iter().map(|s| s.pcm.len()).sum();
    let total_cap: usize = b.spans.iter().map(|s| s.pcm.capacity()).sum();
    assert_eq!(total_len, MAX_EMBED_SAMPLES);
    assert!(total_cap <= MAX_EMBED_SAMPLES, "total_cap={total_cap}");

    let used = b.build_clip(&mut clip);
    assert_eq!(used, vec![(20_000, 25_999), (0, 1)]);
    assert!(clip[..95_984].iter().all(|&v| v == 3.0));
    assert!(clip[95_984..].iter().all(|&v| v == 1.0));

    // Merging preserves `orig_len` so a capped 5.99 s trailing slot still beats a 3.125 s span.
    let mut dst = SpeakerBucket::default();
    let mid = vec![4.0f32; 50_000];
    dst.push(30_000, 33_125, &mid);
    let mut src = SpeakerBucket::default();
    src.push(0, 5_990, &s1);
    src.push(10_000, 15_990, &s2);
    dst.merge_from(src);
    let used = dst.build_clip(&mut clip);
    assert_eq!(used, vec![(0, 5_990), (10_000, 10_010)]);
    assert!(clip[95_840..].iter().all(|&v| v == 2.0));

    // `extract_clip` moves `buf` out instead of cloning it when >= MIN_EMBED_SAMPLES.
    let mut r = SpanReservoir::new();
    r.push(0, 0, 5_990, &s1);
    r.push(0, 10_000, 15_990, &s2);
    let mut buf = Vec::new();
    let extracted = r.extract_clip(0, &mut buf);
    assert!(buf.is_empty());
    assert_eq!(extracted.clean_ms, 6_000);
    assert_eq!(extracted.pcm.as_ref().map(Vec::len), Some(MAX_EMBED_SAMPLES));
  }
}
