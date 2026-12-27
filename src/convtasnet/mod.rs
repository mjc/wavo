// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Two-speaker separation of brief interruptions, independent of transcript editing.

mod network;

use std::ops::Range;
use std::path::Path;

use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::redimnet::cosine;
use crate::speakers::activity::{ActiveSpan, active_spans};
use crate::{SpeakerEmbedder, Turn};

/// CPU separator for brief two-speaker overlaps in 16 kHz mono audio.
///
/// The separation network produces two unordered waveforms. The extractor uses clean
/// speech from the same recording and the interruption's timing to choose one.
/// A strong match to the competing speaker can veto the choice.
///
/// ```no_run
/// # fn example(pcm: &[f32], turns: &[wavo::Turn], interruption: wavo::Turn) -> Result<(), wavo::Error> {
/// let voices = wavo::SpeakerEmbedder::load("redimnet.gguf")?;
/// let extractor = wavo::TargetSpeakerExtractor::load("convtasnet-f16.gguf")?;
/// if let Some(audio) = extractor.extract(&voices, pcm, turns, interruption)? {
///     assert_eq!(audio.len(), (interruption.end_ms - interruption.start_ms) as usize * 16);
/// }
/// # Ok(()) }
/// ```
#[non_exhaustive]
pub struct TargetSpeakerExtractor {
  network: network::Network,
}

fn samples(start: u32, end: u32) -> Range<usize> {
  start as usize * 16..end as usize * 16
}

// Exclude the entire separation window. Neither estimate may enroll itself.
fn enrollment(pcm: &[f32], spans: &[ActiveSpan], id: u32, window: Range<u32>) -> Vec<f32> {
  let mut clean: Vec<_> = spans
    .iter()
    .filter(|s| {
      s.speakers == [id]
        && (s.end_ms <= window.start || s.start_ms >= window.end)
        && s.duration_ms() >= 500
    })
    .collect();
  clean.sort_unstable_by_key(|s| std::cmp::Reverse(s.duration_ms()));
  clean
    .iter()
    .take(3)
    .flat_map(|s| pcm[samples(s.start_ms, s.end_ms)].iter().copied())
    .take(48000)
    .collect()
}

fn energy(x: &[f32]) -> f64 {
  x.iter().map(|&v| f64::from(v).powi(2)).sum()
}

// Conv-TasNet is scale-invariant. Fit both signed gains together on the requested
// samples: minimizing ||mix - g0*a - g1*b||² accounts for correlation between
// the estimates. Do this before the embedder clamps the log-mel spectrum.
fn restore_levels(mix: &[f32], a: &mut [f32], b: &mut [f32]) -> Option<[f64; 2]> {
  let (mut aa, mut ab, mut bb, mut ax, mut bx) = (0., 0., 0., 0., 0.);
  for ((&u, &v), &x) in a.iter().zip(b.iter()).zip(mix) {
    let (u, v, x) = (f64::from(u), f64::from(v), f64::from(x));
    aa += u * u;
    ab += u * v;
    bb += v * v;
    ax += u * x;
    bx += v * x;
  }
  // A relative determinant test is independent of either output's arbitrary gain.
  // Silent or near-collinear estimates cannot identify two distinct voices.
  let det = aa * bb - ab * ab;
  if !det.is_finite() || det <= 1e-6 * aa * bb {
    return None;
  }
  let ga = (bb * ax - ab * bx) / det;
  let gb = (aa * bx - ab * ax) / det;
  let apply = |stem: &mut [f32], gain: f64| {
    for sample in stem.iter_mut() {
      *sample = (f64::from(*sample) * gain) as f32;
    }
    energy(stem)
  };
  Some([apply(a, ga), apply(b, gb)])
}

fn usable_reference(audio: &[f32], min_ms: usize) -> Result<bool> {
  let power = energy(audio);
  if !power.is_finite() {
    bail!("non-finite audio in speaker reference")
  }
  Ok(audio.len() >= min_ms * 16 && power > 1e-10 * audio.len() as f64)
}

fn competitor_reference(
  pcm: &[f32],
  spans: &[ActiveSpan],
  speaker: u32,
  window: Range<u32>,
) -> Result<Vec<f32>> {
  let clean = enrollment(pcm, spans, speaker, window.clone());
  if usable_reference(&clean, 1000)? {
    return Ok(clean);
  }

  // For an ongoing speaker the flanks may be the only clean speech available.
  // Take only samples the diarizer assigns exclusively to that voice.
  let mut local = Vec::new();
  for s in spans.iter().filter(|s| s.speakers == [speaker]) {
    let start = s.start_ms.max(window.start);
    let end = s.end_ms.min(window.end);
    if start < end {
      local.extend_from_slice(&pcm[samples(start, end)]);
    }
  }
  if !usable_reference(&local, 250)? {
    local.clear();
  }
  Ok(local)
}

const MIN_ENERGY_RATIO: f64 = 0.1;
const MIN_VOICE_ADVANTAGE: f64 = 0.08;
const FRAME_SAMPLES: usize = 20 * 16;
const BIN_SAMPLES: usize = 100 * 16;
const MIN_OVERLAP_POWER_RATIO: f64 = 0.1;
const MIN_ACTIVE_FRAMES: usize = 3;
const MIN_VALLEY_BINS: usize = 5;

fn preference(delta: f64) -> Option<usize> {
  (delta.is_finite() && delta.abs() >= MIN_VOICE_ADVANTAGE).then_some(usize::from(delta < 0.))
}

// Reject low-energy normalized outputs unless the target voice itself clears the margin.
fn weak_energy_match(selected: usize, voice: Option<f64>, levels: [f64; 2], power: f64) -> bool {
  let advantage = voice.map(|delta| if selected == 0 { delta } else { -delta });
  levels[selected] < MIN_ENERGY_RATIO * power
    && !advantage.is_some_and(|adv| adv.is_finite() && adv >= MIN_VOICE_ADVANTAGE)
}

fn has_quiet_valley(span: &[f32]) -> bool {
  let bins: Vec<f64> =
    span.as_chunks::<BIN_SAMPLES>().0.iter().map(|c| energy(c) / BIN_SAMPLES as f64).collect();
  if bins.len() < MIN_VALLEY_BINS + 2 {
    return false;
  }
  let mean = bins.iter().sum::<f64>() / bins.len() as f64;
  if mean <= 0.0 {
    return true;
  }
  let threshold = 0.25 * mean;
  let (Some(first), Some(last)) =
    (bins.iter().position(|&e| e >= threshold), bins.iter().rposition(|&e| e >= threshold))
  else {
    return true;
  };
  let mut longest = 0usize;
  let mut run = 0usize;
  for &e in &bins[first..=last] {
    if e < threshold {
      run += 1;
      longest = longest.max(run);
    } else {
      run = 0;
    }
  }
  let active_span = last - first + 1;
  longest >= MIN_VALLEY_BINS && longest * 2 >= active_span
}

// Runtime-only, gain-invariant check that diarizer-overlapping frames carry
// sustained speech rather than silence or two sparse separated bursts.
fn has_simultaneous_speech(
  audio: &[f32],
  region: Range<usize>,
  power: f64,
  overlaps: &[Range<usize>],
) -> bool {
  let mut overlap_frames = Vec::new();
  for range in overlaps {
    let span = &audio[range.clone()];
    if has_quiet_valley(span) {
      return false;
    }
    for frame in span.as_chunks::<FRAME_SAMPLES>().0 {
      overlap_frames.push(energy(frame) / FRAME_SAMPLES as f64);
    }
  }
  if overlap_frames.len() < MIN_ACTIVE_FRAMES {
    return false;
  }
  let overlap_mean = overlap_frames.iter().sum::<f64>() / overlap_frames.len() as f64;
  let region_mean = power / region.len() as f64;
  if overlap_mean < MIN_OVERLAP_POWER_RATIO * region_mean {
    return false;
  }
  let active_frames =
    overlap_frames.iter().filter(|&&e| e >= MIN_OVERLAP_POWER_RATIO * overlap_mean).count();
  active_frames >= MIN_ACTIVE_FRAMES
}

// Positive evidence favors source zero. A voice confined to the interruption
// has a higher inside/outside power ratio than a speaker who keeps talking.
// Cap that cue so it can't overrule a strong voice match.
fn choose(voice: Option<f64>, timing_db: f64, competitor: Option<f64>) -> Option<usize> {
  let score = match voice {
    Some(delta) => delta + 0.01 * timing_db.clamp(-10., 10.),
    None => 0.01 * timing_db,
  };
  let selected = preference(score)?;
  // A conflict is grounds to abstain, never to assign the other output by elimination.
  (competitor.and_then(preference) != Some(selected)).then_some(selected)
}

struct Window<'a> {
  audio: &'a [f32],
  region: Range<usize>,
  power: f64,
  reference: Vec<f32>,
  competitor: Vec<f32>,
}

// Bound inference to at most 3.2 s. Reject a third voice even in the context,
// since the separator only has two outputs for the entire window.
fn prepare<'a>(pcm: &'a [f32], turns: &[Turn], target: Turn) -> Result<Option<Window<'a>>> {
  let end = u32::try_from(pcm.len() / 16).unwrap_or(u32::MAX);
  if !turns.contains(&target) || turns.iter().any(|t| t.start_ms >= t.end_ms || t.end_ms > end) {
    bail!("target must belong to a valid diarization of this recording")
  }
  if !(160..=2000).contains(&(target.end_ms - target.start_ms)) {
    return Ok(None);
  }
  let spans = active_spans(turns);
  let window = target.start_ms.saturating_sub(600)..target.end_ms.saturating_add(600).min(end);
  let mut other = None;
  let mut overlap = 0;
  let mut overlap_spans: Vec<Range<usize>> = Vec::new();
  for s in spans.iter().filter(|s| s.start_ms < window.end && s.end_ms > window.start) {
    for &id in &s.speakers {
      if id != target.speaker {
        if other.replace(id).is_some_and(|prev| prev != id) {
          return Ok(None);
        }
        let start = s.start_ms.max(target.start_ms);
        let stop = s.end_ms.min(target.end_ms);
        if start < stop {
          overlap += stop - start;
          let range = samples(start - window.start, stop - window.start);
          match overlap_spans.last_mut() {
            Some(prev) if prev.end == range.start => prev.end = range.end,
            _ => overlap_spans.push(range),
          }
        }
      }
    }
  }
  let Some(other) = other.filter(|_| overlap >= 100) else {
    return Ok(None);
  };
  let audio = &pcm[samples(window.start, window.end)];
  let region = samples(target.start_ms - window.start, target.end_ms - window.start);
  let power = energy(&audio[region.clone()]);
  if !energy(audio).is_finite() {
    bail!("non-finite audio in separation window")
  }
  if power < 1e-10 * region.len() as f64 {
    return Ok(None);
  }
  if !has_simultaneous_speech(audio, region.clone(), power, &overlap_spans) {
    return Ok(None);
  }
  let mut reference = enrollment(pcm, &spans, target.speaker, window.clone());
  if !usable_reference(&reference, 1000)? {
    reference.clear();
  }
  let competitor = competitor_reference(pcm, &spans, other, window)?;
  Ok(Some(Window { audio, region, power, reference, competitor }))
}

impl TargetSpeakerExtractor {
  /// Open a local GGUF from `scripts/convert-convtasnet.py`. Returns an error for
  /// unreadable files, incompatible metadata or missing or misshaped tensors.
  pub fn load(path: impl AsRef<Path>) -> Result<Self> {
    Ok(Self { network: network::Network::load(&Gguf::open(path.as_ref())?)? })
  }

  /// Estimate just the requested voice for a turn from [crate::RecoveredSpeech::interruptions].
  /// Pass the original 16 kHz mono recording and the same diarizer's turns. The returned
  /// samples cover exactly `target.start_ms..target.end_ms` with no padding. Their gain
  /// and polarity are fitted to the input mixture. Samples are not peak-limited.
  ///
  /// Returns `None` for unsupported durations (outside 160–2000 ms), missing or
  /// ambiguous overlap, silence or insufficient evidence. A selected estimate can
  /// still contain the other voice. Returns an error on invalid or out-of-bounds
  /// turns, an absent target, non-finite input in the window or voice reference,
  /// or embedding failure.
  pub fn extract(
    &self,
    voices: &SpeakerEmbedder,
    pcm: &[f32],
    turns: &[Turn],
    target: Turn,
  ) -> Result<Option<Vec<f32>>> {
    self.extract_with(voices, pcm, turns, target, |voice, _| voice.to_vec())
  }

  // The replay needs both stems. Normal extraction copies only the target.
  fn extract_with<T>(
    &self,
    voices: &SpeakerEmbedder,
    pcm: &[f32],
    turns: &[Turn],
    target: Turn,
    take: impl FnOnce(&[f32], &[f32]) -> T,
  ) -> Result<Option<T>> {
    let Some(Window { audio, region, power, reference, competitor }) = prepare(pcm, turns, target)?
    else {
      return Ok(None);
    };
    let mut stems = self.network.separate(audio);
    // Timing uses unscaled energy ratios over the full context.
    let concentration = |s: &[f32]| {
      let inside = energy(&s[region.clone()]);
      let outside = energy(&s[..region.start]) + energy(&s[region.end..]);
      10. * (inside / (outside + 1e-12)).log10()
    };
    let timing = if region.len() == audio.len() {
      0.
    } else {
      concentration(&stems[0]) - concentration(&stems[1])
    };
    let [first, second] = &mut stems;
    let (a, b) = (&mut first[region.clone()], &mut second[region.clone()]);
    let Some(levels) = restore_levels(&audio[region.clone()], a, b) else {
      return Ok(None);
    };
    if levels.iter().any(|&e| e < 0.001 * power || !e.is_finite()) {
      return Ok(None);
    }
    let (voice, rival) = if reference.is_empty() && competitor.is_empty() {
      (None, None)
    } else {
      let (x, y) = (voices.embed(a)?, voices.embed(b)?);
      let compare = |samples: &[f32]| -> Result<Option<f64>> {
        if samples.is_empty() {
          return Ok(None);
        }
        let v = voices.embed(samples)?;
        Ok(Some(cosine(&v, &x) - cosine(&v, &y)))
      };
      (compare(&reference)?, compare(&competitor)?)
    };
    let selected =
      choose(voice, timing, rival).filter(|&i| !weak_energy_match(i, voice, levels, power));
    Ok(selected.map(|i| take(&stems[i][region.clone()], &stems[1 - i][region])))
  }
}

#[cfg(all(test, feature = "hub"))]
mod selector;
#[cfg(test)]
mod tests;
