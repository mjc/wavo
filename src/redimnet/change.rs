// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Adjacent speaker decisions. Anonymous labels from different models never share a namespace.

use super::SpeakerEmbedder;
use super::relink::{cosine, embed_jobs};
use super::types::{MAX_EMBED_SAMPLES, MIN_EMBED_SAMPLES};
use crate::error::{Result, bail};
use crate::{Turn, Utterance};

/// Strength of evidence for a local speaker decision. These are qualitative, uncalibrated grades.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ChangeConfidence {
  /// Only one source supports the decision, or evidence conflicts.
  Tentative,
  /// At least two sources agree without conflicting evidence.
  Corroborated,
}

/// Whether the next utterance has a different voice. No identity is assigned to either voice.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum SpeakerChange {
  /// Insufficient evidence. Keep the original boundary.
  Unknown,
  /// Evidence of one voice on both sides.
  Same(ChangeConfidence),
  /// Evidence of a handoff or interruption.
  Different(ChangeConfidence),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Vote {
  Same,
  Different,
}

fn compare(a: Option<u32>, b: Option<u32>) -> Option<Vote> {
  Some(if a? == b? { Vote::Same } else { Vote::Different })
}

// Require coverage of at least half the utterance and a clear lead over simultaneous speech.
// Nearest-turn fallback would borrow a neighbor's voice for an undetected short reply.
fn dominant(u: &Utterance, turns: &[Turn]) -> Option<u32> {
  let by = crate::speakers::overlaps(turns, u.start_ms, u.end_ms);
  let &(id, best) = by.iter().max_by_key(|(_, ms)| ms)?;
  let other = by.iter().filter(|(s, _)| *s != id).map(|(_, ms)| *ms).max().unwrap_or(0);
  (best >= (u.end_ms - u.start_ms).div_ceil(2) && other <= best / 2).then_some(id)
}

fn voice(a: Option<&[f32]>, b: Option<&[f32]>) -> Option<Vote> {
  // Leave a wide undecided band for short, noisy or mismatched clips.
  let similarity = cosine(a?, b?);
  if similarity >= 0.50 {
    Some(Vote::Same)
  } else if similarity <= 0.20 {
    Some(Vote::Different)
  } else {
    None
  }
}

fn decide(
  a: &Utterance,
  b: &Utterance,
  local: Option<Vote>,
  acoustic: Option<Vote>,
) -> SpeakerChange {
  use ChangeConfidence::{Corroborated, Tentative};
  use SpeakerChange::{Different, Same, Unknown};
  let label = compare(a.speaker, b.speaker);
  // An overlap or a quick answer can be shorter than the diarizer's minimum activity.
  // Dialogue context can protect a labeled reply but can never introduce a new speaker.
  let pause = b.start_ms.saturating_sub(a.end_ms);
  let brief = (a.end_ms - a.start_ms).min(b.end_ms - b.start_ms) < 1_000;
  let reply = pause <= 1_000
    && b.end_ms - b.start_ms <= 2_000
    && a.text.trim_end().ends_with(['?', '？', '؟']);
  let votes = [label, local, acoustic];
  let same = votes.iter().filter(|&&v| v == Some(Vote::Same)).count();
  let different = votes.iter().filter(|&&v| v == Some(Vote::Different)).count();
  match (same, different) {
    (0, 0) => Unknown,
    (0, 1) => Different(Tentative),
    (1, 0) => Same(Tentative),
    (0, _) => Different(Corroborated),
    (_, 0) => Same(Corroborated),
    _ if label == Some(Vote::Different) && (brief || reply || b.start_ms < a.end_ms) => {
      Different(Tentative)
    }
    _ if same > different => Same(Tentative),
    _ if different > same => Different(Tentative),
    // A low cosine alone may just mean noise or a new microphone.
    _ if local.is_none() && label == Some(Vote::Same) => Same(Tentative),
    _ => match local.or(acoustic) {
      Some(Vote::Different) => Different(Tentative),
      Some(Vote::Same) => Same(Tentative),
      None => Unknown,
    },
  }
}

pub(super) fn validate_utterances(pcm: &[f32], utterances: &[Utterance]) -> Result<()> {
  let mut previous_start = 0;
  for (i, u) in utterances.iter().enumerate() {
    if u.start_ms >= u.end_ms || u.end_ms as usize > pcm.len() / 16 || u.start_ms < previous_start {
      bail!("invalid speaker-change interval at utterance {i}");
    }
    previous_start = u.start_ms;
  }
  Ok(())
}

impl SpeakerEmbedder {
  /// Scores the boundary before each utterance after the first, in input order. Result `i`
  /// describes the pair `utterances[i..=i+1]` at `utterances[i+1].start_ms`. Leaves text,
  /// timestamps, and speaker IDs untouched. Split calls at resets of the diarizer's timeline.
  ///
  /// Supply mono 16 kHz PCM and time-ordered utterances from the same recording. Optional
  /// [diarizer](crate::Diarizer) turns use milliseconds on that timeline. Pass `&[]` without
  /// a diarizer. When labels and turns disagree or one is absent, compares voices on nearby
  /// non-overlapping utterances with at least one second of audio. No speaker dictionary needed.
  ///
  /// # Errors
  ///
  /// Returns an error for inverted, empty or unordered utterances, an invalid turn, an utterance
  /// outside the audio, or a failed voice embedding.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// # let pcm = vec![0.0f32; 16_000];
  /// # let transcript = wavo::Transcript::default();
  /// let voices = wavo::SpeakerEmbedder::load("redimnet2-plus-F32.gguf")?;
  /// let lines = &transcript.utterances;
  /// for (line, change) in lines.iter().skip(1).zip(voices.speaker_changes(&pcm, lines, &[])?) {
  ///   println!("{}ms {change:?}", line.start_ms);
  /// }
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn speaker_changes(
    &self,
    pcm: &[f32],
    utterances: &[Utterance],
    turns: &[Turn],
  ) -> Result<Vec<SpeakerChange>> {
    if turns.iter().any(|t| t.start_ms >= t.end_ms) {
      bail!("speaker changes need positive-duration turns");
    }
    validate_utterances(pcm, utterances)?;
    let mut sorted = turns.to_vec();
    sorted.sort_unstable_by_key(|t| t.start_ms);
    let mut active = sorted.as_slice();
    let mut local = Vec::with_capacity(utterances.len());
    let mut end = 0;
    let mut clips = Vec::with_capacity(utterances.len());
    for (i, u) in utterances.iter().enumerate() {
      // Overlapping turns can end out of order. Only discard an expired prefix.
      while active.first().is_some_and(|t| t.end_ms <= u.start_ms) {
        active = &active[1..];
      }
      let n = active.partition_point(|t| t.start_ms < u.end_ms);
      local.push(dominant(u, &active[..n]));
      let samples = &pcm[u.start_ms as usize * 16..u.end_ms as usize * 16];
      let clean = u.start_ms >= end && utterances.get(i + 1).is_none_or(|v| u.end_ms <= v.start_ms);
      let clip = &samples[..samples.len().min(MAX_EMBED_SAMPLES)];
      clips.push(
        (clean && clip.len() >= MIN_EMBED_SAMPLES && clip.iter().any(|x| x.abs() >= 1e-4))
          .then_some(clip),
      );
      end = end.max(u.end_ms);
    }
    let mut jobs = Vec::new();
    let mut embeddings = vec![None; utterances.len()];
    let mut boundaries = Vec::with_capacity(utterances.len().saturating_sub(1));
    for (i, pair) in utterances.windows(2).enumerate() {
      let vote = compare(local[i], local[i + 1]);
      let agree = vote.is_some() && vote == compare(pair[0].speaker, pair[1].speaker);
      boundaries.push((vote, agree));
      if !agree && let (Some(a), Some(b)) = (clips[i], clips[i + 1]) {
        if jobs.last().is_none_or(|&(idx, _)| idx != i) {
          jobs.push((i, a));
        }
        jobs.push((i + 1, b));
      }
    }
    embed_jobs(self, &jobs, &mut embeddings)?;
    Ok(
      boundaries
        .into_iter()
        .enumerate()
        .map(|(i, (local, agree))| {
          let acoustic = if agree {
            None
          } else {
            voice(embeddings[i].as_deref(), embeddings[i + 1].as_deref())
          };
          decide(&utterances[i], &utterances[i + 1], local, acoustic)
        })
        .collect(),
    )
  }
}
