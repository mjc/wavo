// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use std::collections::HashMap;

use super::model::{EmbedScratch, SpeakerEmbedder};
use super::reservoir::SpanReservoir;
use super::types::{
  MAX_EMBED_SAMPLES, MAX_EMBED_SPANS, MIN_EMBED_SAMPLES, SpeakerMember, SpeakerProfile,
  SpeakerTable, UnitVec,
};
use crate::error::Result;
use crate::speakers::agglomerate;
use crate::{AcousticEvent, Utterance, cpu};

/// Cosine similarity between two L2-normalized embeddings.
pub(crate) fn cosine(a: &[f32], b: &[f32]) -> f64 {
  let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
  for (&x, &y) in a.iter().zip(b) {
    let (x, y) = (x as f64, y as f64);
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  if na <= 1e-12 || nb <= 1e-12 { 0.0 } else { dot / (na.sqrt() * nb.sqrt()) }
}

/// Episode-level average-linkage agglomerative clustering over per-speaker embeddings.
/// Returns a map `old_id -> canonical_id` (0-based), merging two clusters only when their mean
/// pairwise cosine similarity is at least `min_cos`.
///
/// Precomputes pairwise cosines once and updates inter-cluster sums incrementally (Lance-Williams
/// exact average linkage: `sum(A ∪ B, C) = sum(A, C) + sum(B, C)`).
pub(crate) fn cluster_embeddings(embeddings: &[Option<Vec<f32>>], min_cos: f64) -> Vec<u32> {
  let n = embeddings.len();
  if n <= 1 {
    return (0..n as u32).collect();
  }
  let active: Vec<bool> = embeddings.iter().map(Option::is_some).collect();
  let mut pair_sum: Vec<Option<f64>> = vec![None; n * n];
  for i in 0..n {
    let Some(ei) = embeddings[i].as_deref() else { continue };
    for j in (i + 1)..n {
      let Some(ej) = embeddings[j].as_deref() else { continue };
      let c = cosine(ei, ej);
      pair_sum[i * n + j] = Some(c);
      pair_sum[j * n + i] = Some(c);
    }
  }
  agglomerate(
    n,
    active,
    pair_sum,
    |sizes, i, j, sum| {
      let avg = sum / (sizes[i] * sizes[j]) as f64;
      (avg >= min_cos).then_some(avg)
    },
    |ac, bc| match (ac, bc) {
      (Some(x), Some(y)) => Some(x + y),
      _ => None,
    },
  )
}

pub(super) struct SpeakerObservations<'a> {
  pub(super) table: &'a SpeakerTable,
  pub(super) raw_speech_ms: &'a [u64],
  pub(super) raw_embs: Vec<Option<Vec<f32>>>,
  pub(super) raw_clean_ms: &'a [u64],
  pub(super) raw_spans: Vec<Vec<(u32, u32)>>,
}

/// Combines raw speaker embeddings into canonical [`SpeakerProfile`] entries matching the
/// compacted speaker IDs in `utterances`, preserving each raw ID's [`SpeakerMember`] observation.
pub(super) fn build_speaker_profiles(
  utterances: &[Utterance],
  mut obs: SpeakerObservations<'_>,
  remap: &[u32],
  dense: &HashMap<u32, u32>,
) -> Vec<SpeakerProfile> {
  let SpeakerObservations { table, raw_speech_ms, raw_embs, raw_clean_ms, raw_spans } = &mut obs;
  let mut speech_by_id: HashMap<u32, u64> = HashMap::new();
  for u in utterances {
    if let Some(id) = u.speaker {
      *speech_by_id.entry(id).or_default() += u.end_ms.saturating_sub(u.start_ms) as u64;
    }
  }
  let mut groups: HashMap<u32, Vec<usize>> = HashMap::new();
  for slot in 0..table.len() {
    let target = remap.get(slot).copied().unwrap_or(slot as u32);
    if let Some(&canon) = dense.get(&target) {
      groups.entry(canon).or_default().push(slot);
    }
  }
  let mut profiles: Vec<SpeakerProfile> = groups
    .into_iter()
    .map(|(id, raws)| {
      let speech_ms = speech_by_id.get(&id).copied().unwrap_or(0);
      let merged_from = raws.len();
      let embedded: Vec<(&[f32], u64)> = raws
        .iter()
        .filter_map(|&r| raw_embs.get(r)?.as_deref().map(|e| (e, raw_clean_ms[r])))
        .collect();
      let clean_ms: u64 = embedded.iter().map(|&(_, ms)| ms).sum();
      let min_pair_cos = if embedded.len() >= 2 {
        let mut min_c = f64::INFINITY;
        for i in 0..embedded.len() {
          for j in (i + 1)..embedded.len() {
            min_c = min_c.min(cosine(embedded[i].0, embedded[j].0));
          }
        }
        Some(min_c)
      } else {
        None
      };
      let embedding = if let Some(&(first, _)) = embedded.first() {
        let mut sum = vec![0.0f64; first.len()];
        for &(vec, ms) in &embedded {
          let w = (ms.max(1)) as f64;
          for (s, &v) in sum.iter_mut().zip(vec) {
            *s += (v as f64) * w;
          }
        }
        let avg: Vec<f32> = sum.into_iter().map(|v| v as f32).collect();
        UnitVec::from_raw(avg, &format!("speaker S{} merged embedding", id + 1))
          .ok()
          .map(UnitVec::into_vec)
      } else {
        None
      };
      drop(embedded);
      let mut members: Vec<SpeakerMember> = raws
        .iter()
        .map(|&r| {
          let mut member_spans = raw_spans.get_mut(r).map(std::mem::take).unwrap_or_default();
          member_spans.sort_unstable();
          SpeakerMember {
            speech_ms: raw_speech_ms.get(r).copied().unwrap_or(0),
            clean_ms: raw_clean_ms.get(r).copied().unwrap_or(0),
            spans: member_spans,
            embedding: raw_embs.get_mut(r).and_then(Option::take),
          }
        })
        .collect();
      members.sort_by_key(|m| {
        (m.spans.first().map_or(u32::MAX, |&(a, _)| a), std::cmp::Reverse(m.speech_ms))
      });
      SpeakerProfile { id, speech_ms, clean_ms, merged_from, min_pair_cos, embedding, members }
    })
    .collect();
  profiles.sort_by_key(|p| p.id);
  profiles
}

/// Collects per-speaker non-overlapping speech spans indexed by `table` slots in `O(U log U)`.
pub(super) fn collect_clean_spans(
  utterances: &[Utterance],
  table: &SpeakerTable,
) -> Vec<Vec<(u32, u32)>> {
  let mut spans: Vec<Vec<(u32, u32)>> = vec![Vec::new(); table.len()];
  let mut order: Vec<usize> = (0..utterances.len()).collect();
  order.sort_by_key(|&i| (utterances[i].start_ms, utterances[i].end_ms));
  let mut overlaps = vec![false; utterances.len()];
  let mut active: Vec<(u32, u32, usize)> = Vec::new(); // (end_ms, speaker, idx)
  for &i in &order {
    let u = &utterances[i];
    let Some(s) = u.speaker else { continue };
    if u.end_ms <= u.start_ms {
      continue;
    }
    active.retain(|&(end_ms, _, _)| end_ms > u.start_ms);
    for &(_, other_sp, other_idx) in &active {
      if other_sp != s {
        overlaps[i] = true;
        overlaps[other_idx] = true;
      }
    }
    active.push((u.end_ms, s, i));
  }
  for (i, u) in utterances.iter().enumerate() {
    if let Some(s) = u.speaker
      && u.end_ms > u.start_ms
      && !overlaps[i]
    {
      spans[table.slot(s)].push((u.start_ms, u.end_ms));
    }
  }
  spans
}

/// Embeds `(raw_idx, clip)` jobs: uses the multi-threaded single-clip path for 1 job, or
/// runs a bounded group of workers with per-worker [`EmbedScratch`] reuse for >= 2
/// jobs, preserving exact `raw_idx` ordering in `embs`.
pub(super) fn embed_jobs(
  embedder: &SpeakerEmbedder,
  jobs: &[(usize, impl AsRef<[f32]> + Sync)],
  embs: &mut [Option<Vec<f32>>],
) -> Result<()> {
  match jobs {
    [] => Ok(()),
    [(idx, clip)] => {
      embs[*idx] = Some(embedder.embed(clip.as_ref())?);
      Ok(())
    }
    _ => {
      let mut slots: Vec<Option<Result<Vec<f32>>>> = (0..jobs.len()).map(|_| None).collect();
      // Start with each worker's largest clip so its buffers never have to grow
      // geometrically on a later job. Keep results in the original speaker order.
      let mut work: Vec<_> = jobs.iter().map(|(_, clip)| clip.as_ref()).zip(&mut slots).collect();
      work.sort_unstable_by_key(|(clip, _)| std::cmp::Reverse(clip.len()));
      let longest = work[0].0.len();
      cpu::par_each_n(
        embedder.embedding_workers(longest),
        work.into_iter(),
        EmbedScratch::default,
        |sc, (clip, slot)| {
          *slot = Some(embedder.embed_with_scratch(clip, sc));
        },
      );
      for ((idx, _), slot) in jobs.iter().zip(slots) {
        embs[*idx] = Some(slot.expect("missing speaker embedding result")?);
      }
      Ok(())
    }
  }
}

/// Shared relinking flow for full-PCM and streaming-reservoir clip sources: builds the compact
/// speaker table, delegates job preparation to `prepare`, embeds jobs, clusters, remaps IDs, and
/// optionally builds canonical [`SpeakerProfile`]s.
fn relink_with_jobs(
  embedder: &SpeakerEmbedder,
  utterances: &mut [Utterance],
  events: &mut [AcousticEvent],
  min_cos: f64,
  want_profiles: bool,
  prepare: impl FnOnce(
    &[Utterance],
    &SpeakerTable,
  ) -> (Vec<u64>, Vec<Vec<(u32, u32)>>, Vec<(usize, Vec<f32>)>),
) -> Result<((usize, usize), Vec<SpeakerProfile>)> {
  let table = SpeakerTable::from_slices(utterances, events);
  if table.is_empty() {
    return Ok(((0, 0), Vec::new()));
  }
  let n = table.len();
  let mut raw_speech_ms = vec![0u64; n];
  for u in utterances.iter() {
    if let Some(s) = u.speaker {
      raw_speech_ms[table.slot(s)] += u.end_ms.saturating_sub(u.start_ms) as u64;
    }
  }

  let before =
    utterances.iter().filter_map(|u| u.speaker).collect::<std::collections::HashSet<_>>().len();
  if before <= 1 && !want_profiles {
    return Ok(((before, before), Vec::new()));
  }

  let (clean_ms, sampled_spans, jobs) = prepare(utterances, &table);
  let mut embs: Vec<Option<Vec<f32>>> = vec![None; n];
  embed_jobs(embedder, &jobs, &mut embs)?;

  finish_relink(
    utterances,
    events,
    SpeakerObservations {
      table: &table,
      raw_speech_ms: &raw_speech_ms,
      raw_embs: embs,
      raw_clean_ms: &clean_ms,
      raw_spans: sampled_spans,
    },
    before,
    min_cos,
    want_profiles,
  )
}

/// Extracts representative clean non-overlapping audio for each speaker ID in `utterances`,
/// embeds each speaker with `embedder`, merges matching voices by average-linkage cosine
/// clustering at `min_cos`, and compacts speaker IDs in order of first appearance. Returns
/// `(before, after)` distinct speaker counts, plus canonical [`SpeakerProfile`]s when
/// `want_profiles` is true.
pub(super) fn relink_speakers(
  embedder: &SpeakerEmbedder,
  pcm: &[f32],
  utterances: &mut [Utterance],
  events: &mut [AcousticEvent],
  min_cos: f64,
  want_profiles: bool,
) -> Result<((usize, usize), Vec<SpeakerProfile>)> {
  relink_with_jobs(embedder, utterances, events, min_cos, want_profiles, |utterances, table| {
    let n = table.len();
    let mut spans = collect_clean_spans(utterances, table);
    let mut clean_ms: Vec<u64> = vec![0; n];
    let mut sampled_spans: Vec<Vec<(u32, u32)>> = Vec::with_capacity(n);
    let mut jobs: Vec<(usize, Vec<f32>)> = Vec::new();
    for (idx, sp) in spans.iter_mut().enumerate() {
      sp.sort_by_key(|&(a, b)| std::cmp::Reverse(b.saturating_sub(a)));
      let mut clip = Vec::new();
      let mut used = Vec::new();
      for &(a_ms, b_ms) in sp.iter().take(MAX_EMBED_SPANS) {
        let a = (a_ms as usize).saturating_mul(16).min(pcm.len());
        let b = (b_ms as usize).saturating_mul(16).min(pcm.len());
        if b <= a {
          continue;
        }
        let take = (b - a).min(MAX_EMBED_SAMPLES.saturating_sub(clip.len()));
        if take == 0 {
          break;
        }
        clip.extend_from_slice(&pcm[a..a + take]);
        used.push((a_ms, a_ms.saturating_add((take / 16) as u32)));
        if clip.len() >= MAX_EMBED_SAMPLES {
          break;
        }
      }
      if clip.len() >= MIN_EMBED_SAMPLES {
        clean_ms[idx] = (clip.len() / 16) as u64;
        jobs.push((idx, clip));
      }
      sampled_spans.push(used);
    }
    (clean_ms, sampled_spans, jobs)
  })
}

/// Clusters and optionally builds [`SpeakerProfile`]s from pre-collected streaming audio spans.
pub(super) fn relink_from_reservoir(
  embedder: &SpeakerEmbedder,
  reservoir: &SpanReservoir,
  utterances: &mut [Utterance],
  events: &mut [AcousticEvent],
  min_cos: f64,
  want_profiles: bool,
) -> Result<((usize, usize), Vec<SpeakerProfile>)> {
  relink_with_jobs(embedder, utterances, events, min_cos, want_profiles, |_, table| {
    let n = table.len();
    let clips = reservoir.build_clips_for(table.ids());
    let mut clean_ms: Vec<u64> = Vec::with_capacity(n);
    let mut sampled_spans: Vec<Vec<(u32, u32)>> = Vec::with_capacity(n);
    let mut jobs: Vec<(usize, Vec<f32>)> = Vec::new();
    for (idx, clip) in clips.into_iter().enumerate() {
      clean_ms.push(clip.clean_ms);
      sampled_spans.push(clip.spans);
      if let Some(pcm) = clip.pcm {
        jobs.push((idx, pcm));
      }
    }
    (clean_ms, sampled_spans, jobs)
  })
}

fn finish_relink(
  utterances: &mut [Utterance],
  events: &mut [AcousticEvent],
  obs: SpeakerObservations<'_>,
  before: usize,
  min_cos: f64,
  want_profiles: bool,
) -> Result<((usize, usize), Vec<SpeakerProfile>)> {
  let table = obs.table;
  let n = table.len();
  let remap =
    if before <= 1 { (0..n as u32).collect() } else { cluster_embeddings(&obs.raw_embs, min_cos) };
  let mut dense: HashMap<u32, u32> = HashMap::new();
  let mut map_raw = |raw: u32| -> u32 {
    let slot = table.slot(raw);
    let target = remap.get(slot).copied().unwrap_or(slot as u32);
    let next = dense.len() as u32;
    *dense.entry(target).or_insert(next)
  };
  for u in utterances.iter_mut() {
    if let Some(s) = u.speaker.as_mut() {
      *s = map_raw(*s);
    }
  }
  for e in events.iter_mut() {
    if let Some(s) = e.speaker.as_mut() {
      *s = map_raw(*s);
    }
  }
  let mut seen: HashMap<u32, ()> = HashMap::new();
  for u in utterances.iter() {
    if let Some(s) = u.speaker {
      seen.insert(s, ());
    }
  }
  let profiles = if want_profiles {
    build_speaker_profiles(utterances, obs, &remap, &dense)
  } else {
    Vec::new()
  };
  Ok(((before, seen.len()), profiles))
}
