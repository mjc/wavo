// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Bounded per-speaker reservoir of clean non-overlapping audio spans collected during streaming
//! transcription, matching `relink_speakers`'s clip selection without retaining full audio in RAM.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};

use super::{MAX_EMBED_SAMPLES, MAX_EMBED_SPANS, RawSpeaker, SpeakerTable, collect_clean_spans};
use crate::{AcousticEvent, Utterance};

/// Lossless sample backing for one retained speaker span: native PCM16 when the stream is 16-bit
/// PCM WAV / raw PCM16, else full-precision `f32`.
#[derive(Debug, Clone)]
enum SpanPcm {
  F32(Vec<f32>),
  I16(Vec<i16>),
}

impl SpanPcm {
  fn len(&self) -> usize {
    match self {
      Self::F32(v) => v.len(),
      Self::I16(v) => v.len(),
    }
  }

  #[cfg(test)]
  fn capacity(&self) -> usize {
    match self {
      Self::F32(v) => v.capacity(),
      Self::I16(v) => v.capacity(),
    }
  }

  fn truncate_shrink(&mut self, len: usize) {
    match self {
      Self::F32(v) => {
        v.truncate(len);
        v.shrink_to_fit();
      }
      Self::I16(v) => {
        v.truncate(len);
        v.shrink_to_fit();
      }
    }
  }

  fn copy_prefix_into(&self, len: usize, out: &mut Vec<f32>) {
    match self {
      Self::F32(v) => out.extend_from_slice(&v[..len]),
      Self::I16(v) => out.extend(v[..len].iter().map(|&s| f32::from(s) / 32768.0)),
    }
  }
}

/// Borrowed slice passed into [`SpeakerBucket::push_span`] so PCM16 inputs never allocate `f32`.
enum SpanSlice<'a> {
  F32(&'a [f32]),
  I16(&'a [i16]),
}

impl SpanSlice<'_> {
  fn len(&self) -> usize {
    match self {
      Self::F32(s) => s.len(),
      Self::I16(s) => s.len(),
    }
  }

  fn is_empty(&self) -> bool {
    self.len() == 0
  }

  fn prefix_owned(&self, keep: usize) -> SpanPcm {
    match self {
      Self::F32(s) => SpanPcm::F32(s[..keep].to_vec()),
      Self::I16(s) => SpanPcm::I16(s[..keep].to_vec()),
    }
  }
}

/// Orders spans by descending `orig_len`, breaking ties by earliest `(start_ms, end_ms)` to match
/// full-PCM `collect_clean_spans` + stable sort in `relink_profiles`.
fn rank_cmp(
  a_orig: usize,
  a_start: u32,
  a_end: u32,
  b_orig: usize,
  b_start: u32,
  b_end: u32,
) -> Ordering {
  b_orig.cmp(&a_orig).then_with(|| (a_start, a_end).cmp(&(b_start, b_end)))
}

/// One clean non-overlapping audio span stored for a raw speaker ID.
#[derive(Debug, Clone)]
pub(crate) struct StoredSpan {
  pub(crate) start_ms: u32,
  pub(crate) end_ms: u32,
  /// Full span length in samples before capping stored PCM to [`MAX_EMBED_SAMPLES`], so ranking
  /// matches full-PCM `relink_speakers` exactly.
  orig_len: usize,
  pcm: SpanPcm,
}

/// Top clean spans retained for one raw speaker ID.
///
/// Exact parity invariant: keep up to [`MAX_EMBED_SPANS`] spans ordered by descending `orig_len`
/// (breaking ties by earliest `(start_ms, end_ms)`), with each span's stored PCM capped to the
/// remaining budget `MAX_EMBED_SAMPLES - prefix_len` (where `prefix_len` is the sum of earlier
/// spans' `orig_len`) so total retained PCM never exceeds [`MAX_EMBED_SAMPLES`]. Evict trailing
/// slots once earlier spans cover `MAX_EMBED_SAMPLES`.
#[derive(Debug, Clone, Default)]
struct SpeakerBucket {
  spans: Vec<StoredSpan>,
}

impl SpeakerBucket {
  fn push(&mut self, start_ms: u32, end_ms: u32, pcm: &[f32]) {
    self.push_span(start_ms, end_ms, pcm.len(), SpanSlice::F32(pcm));
  }

  fn push_i16(&mut self, start_ms: u32, end_ms: u32, pcm: &[i16]) {
    self.push_span(start_ms, end_ms, pcm.len(), SpanSlice::I16(pcm));
  }

  fn push_span(&mut self, start_ms: u32, end_ms: u32, orig_len: usize, pcm: SpanSlice<'_>) {
    if pcm.is_empty() || orig_len == 0 {
      return;
    }
    let ranks_after = |s: &StoredSpan| {
      rank_cmp(s.orig_len, s.start_ms, s.end_ms, orig_len, start_ms, end_ms) != Ordering::Greater
    };
    // Fast skip matching `6f6d8de9`: once a bucket holds a full 6 s span, keep it so streaming
    // output and speaker merges remain unchanged on existing recordings.
    if !self.spans.is_empty() && self.spans[0].orig_len >= MAX_EMBED_SAMPLES {
      return;
    }
    if self.spans.len() >= 2
      && self.spans[0].orig_len.saturating_add(self.spans[1].orig_len) >= MAX_EMBED_SAMPLES
      && ranks_after(&self.spans[1])
    {
      return;
    }
    if self.spans.len() >= MAX_EMBED_SPANS && ranks_after(&self.spans[MAX_EMBED_SPANS - 1]) {
      return;
    }

    let pos = self.spans.partition_point(ranks_after);
    let prefix_len = self.spans[..pos].iter().fold(0usize, |acc, s| acc.saturating_add(s.orig_len));
    let budget = MAX_EMBED_SAMPLES.saturating_sub(prefix_len);
    if budget == 0 {
      return;
    }
    let keep = orig_len.min(budget).min(pcm.len());
    let stored = StoredSpan { start_ms, end_ms, orig_len, pcm: pcm.prefix_owned(keep) };
    self.spans.insert(pos, stored);
    self.trim();
  }

  fn merge_from(&mut self, other: SpeakerBucket) {
    for s in other.spans {
      // Preserve `s.orig_len`: trailing spans were already capped to the remaining 6 s budget
      // behind `other`'s earlier spans, which are pushed into `self` first.
      let slice = match &s.pcm {
        SpanPcm::F32(v) => SpanSlice::F32(v.as_slice()),
        SpanPcm::I16(v) => SpanSlice::I16(v.as_slice()),
      };
      self.push_span(s.start_ms, s.end_ms, s.orig_len, slice);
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
        s.pcm.truncate_shrink(budget);
      }
      prefix_len = prefix_len.saturating_add(s.orig_len);
      keep_count += 1;
    }
    self.spans.truncate(keep_count);
  }
}

/// Bounded per-speaker reservoir of clean non-overlapping audio spans collected while streaming.
///
/// Not part of wavo's public API: it exists for `wavo serve` to run speaker clustering and voice
/// profiles after streaming long audio without retaining the full decoded PCM in RAM.
#[doc(hidden)]
#[derive(Debug, Clone, Default)]
pub struct SpanReservoir {
  buckets: BTreeMap<u32, SpeakerBucket>,
}

/// A clip borrows samples until inference. Short clips keep their ranges for
/// profile metadata, even if there is too little speech to produce an embedding.
pub(super) struct SpeakerClip<'a> {
  parts: [Option<&'a SpanPcm>; MAX_EMBED_SPANS],
  f32_parts: [&'a [f32]; MAX_EMBED_SPANS],
  len: usize,
  pub(super) spans: Vec<(u32, u32)>,
}

impl Default for SpeakerClip<'_> {
  fn default() -> Self {
    Self {
      parts: [None; MAX_EMBED_SPANS],
      f32_parts: [&[]; MAX_EMBED_SPANS],
      len: 0,
      spans: vec![],
    }
  }
}

impl<'a> SpeakerClip<'a> {
  /// Caller supplies spans in descending order of their original duration.
  pub(super) fn from_spans(spans: impl Iterator<Item = (u32, &'a [f32])>) -> Self {
    let mut clip = Self::default();
    let mut remaining = MAX_EMBED_SAMPLES;
    for (start, pcm) in spans.take(MAX_EMBED_SPANS) {
      let take = pcm.len().min(remaining);
      if take == 0 {
        continue;
      }
      clip.f32_parts[clip.spans.len()] = &pcm[..take];
      clip.len += take;
      clip.spans.push((start, start.saturating_add((take / 16) as u32)));
      remaining -= take;
      if remaining == 0 {
        break;
      }
    }
    clip
  }

  fn from_stored(spans: impl Iterator<Item = (u32, &'a SpanPcm)>) -> Self {
    let mut clip = Self::default();
    let mut remaining = MAX_EMBED_SAMPLES;
    for (start, pcm) in spans.take(MAX_EMBED_SPANS) {
      let take = pcm.len().min(remaining);
      if take == 0 {
        continue;
      }
      clip.parts[clip.spans.len()] = Some(pcm);
      if let SpanPcm::F32(v) = pcm {
        clip.f32_parts[clip.spans.len()] = &v[..take];
      }
      clip.len += take;
      clip.spans.push((start, start.saturating_add((take / 16) as u32)));
      remaining -= take;
      if remaining == 0 {
        break;
      }
    }
    clip
  }

  pub(super) fn len(&self) -> usize {
    self.len
  }

  pub(super) fn clean_ms(&self) -> u64 {
    if self.len < super::MIN_EMBED_SAMPLES { 0 } else { (self.len / 16) as u64 }
  }

  pub(super) fn pcm<'b>(&'b self, scratch: &'b mut Vec<f32>) -> &'b [f32] {
    if self.spans.len() == 1 && !self.f32_parts[0].is_empty() {
      return self.f32_parts[0];
    }
    scratch.clear();
    scratch.reserve_exact(self.len);
    let mut remaining = MAX_EMBED_SAMPLES;
    for i in 0..self.spans.len() {
      let take = match self.parts[i] {
        Some(pcm) => {
          let n = pcm.len().min(remaining);
          pcm.copy_prefix_into(n, scratch);
          n
        }
        None => {
          let n = self.f32_parts[i].len().min(remaining);
          scratch.extend_from_slice(&self.f32_parts[i][..n]);
          n
        }
      };
      remaining -= take;
      if remaining == 0 {
        break;
      }
    }
    scratch
  }
}

impl SpeakerBucket {
  fn clip(&self) -> SpeakerClip<'_> {
    SpeakerClip::from_stored(self.spans.iter().map(|s| (s.start_ms, &s.pcm)))
  }
}

impl SpanReservoir {
  /// Creates an empty reservoir.
  pub(crate) fn new() -> Self {
    Self::default()
  }

  /// Adds one clean non-overlapping `f32` audio span for raw `speaker`.
  pub(crate) fn push(&mut self, speaker: u32, start_ms: u32, end_ms: u32, pcm: &[f32]) {
    self.buckets.entry(speaker).or_default().push(start_ms, end_ms, pcm);
  }

  /// Adds one clean non-overlapping lossless PCM16 audio span for raw `speaker`.
  pub(crate) fn push_i16(&mut self, speaker: u32, start_ms: u32, end_ms: u32, pcm: &[i16]) {
    self.buckets.entry(speaker).or_default().push_i16(start_ms, end_ms, pcm);
  }

  /// Adds one clean `f32` span whose original untruncated length is `orig_len` samples.
  pub(crate) fn push_with_orig_len(
    &mut self,
    speaker: u32,
    start_ms: u32,
    end_ms: u32,
    orig_len: usize,
    pcm: &[f32],
  ) {
    self.buckets.entry(speaker).or_default().push_span(
      start_ms,
      end_ms,
      orig_len,
      SpanSlice::F32(pcm),
    );
  }

  /// Adds one clean PCM16 span whose original untruncated length is `orig_len` samples.
  pub(crate) fn push_i16_with_orig_len(
    &mut self,
    speaker: u32,
    start_ms: u32,
    end_ms: u32,
    orig_len: usize,
    pcm: &[i16],
  ) {
    self.buckets.entry(speaker).or_default().push_span(
      start_ms,
      end_ms,
      orig_len,
      SpanSlice::I16(pcm),
    );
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

  /// Populates the reservoir from a full single-window PCM16 slice and its attributed utterances.
  pub(crate) fn capture_utterances_i16(
    &mut self,
    pcm: &[i16],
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
          self.push_i16(spk, a_ms, b_ms, &pcm[a..b]);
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
    let mut merged: BTreeMap<u32, SpeakerBucket> = BTreeMap::new();
    for (raw, bucket) in old {
      let target = remap.get(raw as usize).copied().unwrap_or(raw);
      let Some(&canon) = dense.get(&target) else { continue };
      match merged.entry(canon) {
        std::collections::btree_map::Entry::Vacant(e) => {
          e.insert(bucket);
        }
        std::collections::btree_map::Entry::Occupied(mut e) => {
          e.get_mut().merge_from(bucket);
        }
      }
    }
    self.buckets = merged;
  }

  pub(super) fn borrow_clip(&self, speaker: RawSpeaker) -> SpeakerClip<'_> {
    self.buckets.get(&speaker.0).map_or_else(SpeakerClip::default, SpeakerBucket::clip)
  }

  #[cfg(test)]
  pub(crate) fn clip_pcm(&self, speaker: u32) -> Vec<f32> {
    let clip = self.borrow_clip(RawSpeaker(speaker));
    let mut scratch = Vec::new();
    clip.pcm(&mut scratch).to_vec()
  }

  #[cfg(test)]
  pub(crate) fn build_clips(&self, n: usize) -> Vec<TestClip> {
    (0..n)
      .map(|i| {
        let clip = self.borrow_clip(RawSpeaker(i as u32));
        TestClip { clean_ms: clip.clean_ms(), spans: clip.spans }
      })
      .collect()
  }
}

#[cfg(test)]
pub(crate) struct TestClip {
  pub(crate) clean_ms: u64,
  pub(crate) spans: Vec<(u32, u32)>,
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

    let mut scratch = Vec::new();
    let view = b.clip();
    let clip = view.pcm(&mut scratch);
    let used = view.spans.as_slice();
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
  fn push_and_borrow_clip_handles_huge_sparse_id() {
    let mut r = SpanReservoir::new();
    let pcm = vec![1.0f32; 2 * 16_000];
    let big = u32::MAX - 1;
    r.push(big, 0, 2000, &pcm);
    assert_eq!(r.buckets.len(), 1);
    let clip = r.borrow_clip(RawSpeaker(big));
    let spans = clip.spans.as_slice();
    assert_eq!(clip.len(), 2 * 16_000);
    assert_eq!(spans, vec![(0, 2000)]);
  }

  #[test]
  fn borrow_clip_zero_copy_single_span_and_ordered_multi_span_scratch_reuse() {
    let mut r = SpanReservoir::new();

    // Single-span clip is borrowed directly without touching scratch.
    let single: Vec<f32> = (0..2 * 16_000).map(|i| i as f32).collect();
    r.push(0, 1000, 3000, &single);
    let stored_ptr = match &r.buckets[&0].spans[0].pcm {
      SpanPcm::F32(v) => v.as_ptr(),
      SpanPcm::I16(_) => panic!("expected f32 span"),
    };
    let view = r.borrow_clip(RawSpeaker(0));
    let spans = view.spans.as_slice();
    assert_eq!(spans, vec![(1000, 3000)]);
    let mut scratch = Vec::new();
    let pcm = view.pcm(&mut scratch);
    assert_eq!(pcm.as_ptr(), stored_ptr);
    assert_eq!(pcm, single.as_slice());
    assert_eq!(scratch.capacity(), 0);

    // Three-span clip keeps descending `orig_len` order and caps the final span to 6 s.
    let short: Vec<f32> = (0..1_500 * 16).map(|i| 100_000.0 + i as f32).collect();
    let long: Vec<f32> = (0..3_000 * 16).map(|i| 200_000.0 + i as f32).collect();
    let mid: Vec<f32> = (0..2_000 * 16).map(|i| 300_000.0 + i as f32).collect();
    r.push(1, 0, 1_500, &short);
    r.push(1, 4_000, 7_000, &long);
    r.push(1, 8_000, 10_000, &mid);

    let view3 = r.borrow_clip(RawSpeaker(1));
    let spans3 = view3.spans.as_slice();
    assert_eq!(spans3, vec![(4_000, 7_000), (8_000, 10_000), (0, 1_000)]);
    assert_eq!(view3.len(), MAX_EMBED_SAMPLES);
    let mut expected3 = Vec::with_capacity(MAX_EMBED_SAMPLES);
    expected3.extend_from_slice(&long);
    expected3.extend_from_slice(&mid);
    expected3.extend_from_slice(&short[..1_000 * 16]);
    assert_eq!(view3.pcm(&mut scratch), expected3.as_slice());
    assert_eq!(scratch.capacity(), MAX_EMBED_SAMPLES);
    let scratch_ptr = scratch.as_ptr();

    // A shorter two-span clip reuses the exact same scratch allocation in exact order.
    let a: Vec<f32> = (0..1_000 * 16).map(|i| -1.0 - i as f32).collect();
    let b: Vec<f32> = (0..1_500 * 16).map(|i| -100_000.0 - i as f32).collect();
    r.push(2, 2_000, 3_000, &a);
    r.push(2, 5_000, 6_500, &b);

    let view2 = r.borrow_clip(RawSpeaker(2));
    let spans2 = view2.spans.as_slice();
    assert_eq!(spans2, vec![(5_000, 6_500), (2_000, 3_000)]);
    assert_eq!(view2.len(), 2_500 * 16);
    let mut expected2 = Vec::with_capacity(2_500 * 16);
    expected2.extend_from_slice(&b);
    expected2.extend_from_slice(&a);
    assert_eq!(view2.pcm(&mut scratch), expected2.as_slice());
    assert!(std::ptr::eq(scratch.as_ptr(), scratch_ptr));
    assert_eq!(scratch.capacity(), MAX_EMBED_SAMPLES);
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

    let mut scratch = Vec::new();
    let view = b.clip();
    let clip = view.pcm(&mut scratch);
    let used = view.spans.as_slice();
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

    let view = b.clip();
    let clip = view.pcm(&mut scratch);
    let used = view.spans.as_slice();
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
    let view = dst.clip();
    let clip = view.pcm(&mut scratch);
    let used = view.spans.as_slice();
    assert_eq!(used, vec![(0, 5_990), (10_000, 10_010)]);
    assert!(clip[95_840..].iter().all(|&v| v == 2.0));
  }

  #[test]
  fn short_spans_preserve_ranges_without_embedding() {
    let mut r = SpanReservoir::new();
    r.push(0, 1000, 1010, &[0.2; 160]);
    let clips = r.build_clips(2);
    assert_eq!(clips[0].clean_ms, 0);
    assert_eq!(clips[0].spans, [(1000, 1010)]);
    assert_eq!(clips[1].clean_ms, 0);
    assert!(clips[1].spans.is_empty());
  }

  #[test]
  fn tie_break_is_deterministic_and_i16_is_lossless() {
    let mut r = SpanReservoir::new();
    let late = vec![100i16; 6 * 16_000];
    let early = vec![-200i16; 6 * 16_000];
    // Insert the later equal-length span first; earliest `(start_ms, end_ms)` must win.
    r.push_i16(2, 20_000, 26_000, &late);
    r.push_i16(0, 5_000, 11_000, &early);
    let remap = [0u32, 0, 0];
    let dense = HashMap::from([(0u32, 0u32)]);
    r.remap_and_merge(&remap, &dense);

    let view = r.borrow_clip(RawSpeaker(0));
    assert_eq!(view.spans, vec![(5_000, 11_000)]);
    let mut scratch = Vec::new();
    let pcm = view.pcm(&mut scratch);
    assert_eq!(pcm.len(), MAX_EMBED_SAMPLES);
    assert!(pcm.iter().all(|&v| v == f32::from(-200i16) / 32768.0));
  }
}
