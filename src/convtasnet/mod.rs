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

// Positive evidence favors source zero. A voice confined to the interruption
// has a higher inside/outside power ratio than a speaker who keeps talking.
// Cap that cue so it can't overrule a strong voice match.
fn choose(voice: Option<f64>, timing_db: f64) -> Option<usize> {
  let score = match voice {
    Some(delta) => delta + 0.01 * timing_db.clamp(-10., 10.),
    None => 0.01 * timing_db,
  };
  (score.is_finite() && score.abs() >= 0.08).then_some(usize::from(score < 0.))
}

struct Window<'a> {
  audio: &'a [f32],
  region: Range<usize>,
  power: f64,
  reference: Vec<f32>,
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
  for s in spans.iter().filter(|s| s.start_ms < window.end && s.end_ms > window.start) {
    for &id in &s.speakers {
      if id != target.speaker {
        if other.replace(id).is_some_and(|prev| prev != id) {
          return Ok(None);
        }
        overlap += s.end_ms.min(target.end_ms).saturating_sub(s.start_ms.max(target.start_ms));
      }
    }
  }
  if overlap < 100 {
    return Ok(None);
  }
  let audio = &pcm[samples(window.start, window.end)];
  let region = samples(target.start_ms - window.start, target.end_ms - window.start);
  let power = energy(&audio[region.clone()]);
  if !energy(audio).is_finite() {
    bail!("non-finite audio in separation window")
  }
  if power < 1e-10 * region.len() as f64 {
    return Ok(None);
  }
  let reference = enrollment(pcm, &spans, target.speaker, window);
  if !energy(&reference).is_finite() {
    bail!("non-finite audio in speaker reference")
  }
  Ok(Some(Window { audio, region, power, reference }))
}

impl TargetSpeakerExtractor {
  /// Open a local GGUF from `scripts/convert-convtasnet.py`. Returns an error for
  /// unreadable files, incompatible metadata or missing or misshaped tensors.
  pub fn load(path: impl AsRef<Path>) -> Result<Self> {
    Ok(Self { network: network::Network::load(&Gguf::open(path.as_ref())?)? })
  }

  /// Estimate just the requested voice for a turn from [crate::RecoveredSpeech::interruptions].
  /// Pass the original 16 kHz mono recording and the same diarizer's turns. The returned
  /// samples cover exactly `target.start_ms..target.end_ms` with no padding.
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
    let Some(Window { audio, region, power, reference }) = prepare(pcm, turns, target)? else {
      return Ok(None);
    };
    let stems = self.network.separate(audio);
    let [a, b] = stems.each_ref().map(|s| &s[region.clone()]);
    if [energy(a), energy(b)].iter().any(|&e| e < 0.001 * power || !e.is_finite()) {
      return Ok(None);
    }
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
    let voice = if reference.len() >= 16000 && energy(&reference) > 1e-10 * reference.len() as f64 {
      let v = voices.embed(&reference)?;
      Some(cosine(&v, &voices.embed(a)?) - cosine(&v, &voices.embed(b)?))
    } else {
      None
    };
    Ok(choose(voice, timing).map(|i| stems[i][region].to_vec()))
  }
}

#[cfg(test)]
mod tests;
