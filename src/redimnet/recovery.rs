// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Local edits to a timed transcript. Diarizer IDs never become transcript IDs.

use std::ops::Range;

use super::change::validate_utterances;
use super::relink::cosine;
use crate::error::{Result, bail};
use crate::qwen3::normalize_token;
use crate::speakers::activity::{ActiveSpan, active_spans};
use crate::{
  Aligner, ChangeConfidence, Model, Options, SpeakerChange, SpeakerEmbedder, Timing, Turn,
  Utterance, Word,
};

/// An independent copy of a transcript after local speaker recovery.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RecoveredSpeech {
  /// Time-ordered speech in milliseconds. Split pieces and newly decoded speech have
  /// unknown speaker IDs and empty token ranges. Unchanged rows retain the original metadata.
  pub utterances: Vec<Utterance>,
  /// One decision per adjacent pair, as in [SpeakerEmbedder::speaker_changes].
  pub changes: Vec<SpeakerChange>,
  /// Brief overlapping voices that have no separate text. These use the input diarizer's
  /// IDs and millisecond timeline. They do not interrupt the primary speaker's text.
  pub interruptions: Vec<Turn>,
}

struct RecoveredLines {
  utterances: Vec<Utterance>,
  interruptions: Vec<Turn>,
  // Indices of the boundaries introduced by splitting an existing line.
  splits: Vec<usize>,
}

fn clip(pcm: &[f32], start: u32, end: u32) -> &[f32] {
  &pcm[start as usize * 16..end as usize * 16]
}

// Assign at most one diarizer onset to each existing boundary. In a rapid exchange a
// second onset can be closer to the same boundary than to either of its neighbors.
fn unmatched(lines: &[Utterance], turns: &[Turn]) -> Vec<Turn> {
  let changes: Vec<_> =
    turns.windows(2).filter(|w| w[0].speaker != w[1].speaker).map(|w| w[1]).collect();
  let mut taken = vec![false; changes.len()];
  for u in lines.iter().skip(1) {
    let first = changes.partition_point(|t| t.start_ms < u.start_ms.saturating_sub(400));
    let last = changes.partition_point(|t| t.start_ms <= u.start_ms.saturating_add(400));
    if let Some(i) =
      (first..last).filter(|&i| !taken[i]).min_by_key(|&i| changes[i].start_ms.abs_diff(u.start_ms))
    {
      taken[i] = true;
    }
  }
  changes.into_iter().zip(taken).filter_map(|(t, used)| (!used).then_some(t)).collect()
}

fn normalized(text: &str) -> String {
  normalize_token(text).to_lowercase()
}

// Decode only speech absent from the transcript. Requiring agreement under a context
// change filters unstable partial words and the neighboring speaker's trailing text.
fn retry_gap(
  pcm: &[f32],
  span: Range<u32>,
  before: Option<&Utterance>,
  after: Option<&Utterance>,
  decode: &impl Fn(&[f32]) -> Result<Vec<Word>>,
) -> Result<Option<Utterance>> {
  let audio_ms = u32::try_from(pcm.len() / 16).unwrap_or(u32::MAX);
  let read = |pad: u32| -> Result<Vec<Word>> {
    let start = span.start.saturating_sub(pad);
    let end = span.end.saturating_add(pad).min(audio_ms);
    let mut words = decode(clip(pcm, start, end))?;
    for w in &mut words {
      w.start_ms = w.start_ms.saturating_add(start);
      w.end_ms = w.end_ms.saturating_add(start).min(span.end);
    }
    words.retain(|w| {
      span.contains(&w.start_ms) && w.end_ms > w.start_ms && !normalized(&w.text).is_empty()
    });
    Ok(words)
  };
  let words = read(650)?;
  let (Some(first), Some(last)) = (words.first(), words.last()) else { return Ok(None) };
  if before
    .and_then(|u| u.text.split_whitespace().next_back())
    .is_some_and(|s| normalized(s) == normalized(&first.text))
    || after
      .and_then(|u| u.text.split_whitespace().next())
      .is_some_and(|s| normalized(s) == normalized(&last.text))
  {
    return Ok(None);
  }
  let check = read(120)?;
  if words.len() != check.len()
    || !words.iter().zip(check).all(|(a, b)| {
      a.start_ms.abs_diff(b.start_ms) <= 240 && normalized(&a.text) == normalized(&b.text)
    })
  {
    return Ok(None);
  }
  Ok(Some(Utterance {
    start_ms: first.start_ms,
    end_ms: last.end_ms,
    text: words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" "),
    ..Default::default()
  }))
}

// Only retry single-voice regions. An overlapping reply needs separation before it
// can be attributed, even if a recognizer can produce text for the mixture.
fn gaps(lines: &[Utterance], activity: &[ActiveSpan]) -> Vec<(usize, Range<u32>)> {
  let mut out = Vec::new();
  let mut covered = 0;
  let mut spans = activity;
  for (i, u) in lines.iter().enumerate() {
    if i > 0 && covered < u.start_ms {
      spans = &spans[spans.partition_point(|s| s.end_ms <= covered)..];
      for s in spans.iter().take_while(|s| s.start_ms < u.start_ms) {
        let start = s.start_ms.max(covered);
        let end = s.end_ms.min(u.start_ms);
        if s.speakers.len() == 1 && (200..=12_000).contains(&(end - start)) {
          out.push((i, start..end));
        }
      }
    }
    covered = covered.max(u.end_ms);
  }
  out
}

// A later voice joining a turn does not make that turn an interruption.
fn overlap(t: Turn, spans: &[ActiveSpan]) -> bool {
  let first = spans.partition_point(|s| s.end_ms <= t.start_ms);
  spans
    .get(first)
    .is_some_and(|s| s.start_ms == t.start_ms && s.speakers.len() > 1 && s.duration_ms() >= 100)
}

// Compare the voice on either side of an aligned word, ignoring silence and cross-talk.
// A tiny interjection followed by the same speaker resuming is not a new sentence.
fn dominant_voice(spans: &[ActiveSpan], start: u32, end: u32) -> Option<u32> {
  let first = spans.partition_point(|s| s.end_ms <= start);
  let mut totals = std::collections::BTreeMap::new();
  for span in spans[first..].iter().take_while(|s| s.start_ms < end) {
    if let [id] = span.speakers.as_slice() {
      *totals.entry(*id).or_insert(0u32) += span.end_ms.min(end) - span.start_ms.max(start);
    }
  }
  let (&id, &ms) = totals.iter().max_by_key(|(_, ms)| *ms)?;
  (ms >= 160 && totals.iter().all(|(&other, &n)| id == other || n <= ms / 2)).then_some(id)
}

fn handoff(spans: &[ActiveSpan], left: u32, at: u32, right: u32) -> bool {
  matches!((dominant_voice(spans,left,at),dominant_voice(spans,at,right)),(Some(a), Some(b)) if a!=b)
}

// Keep byte offsets into the original text. Normalized aligner input loses punctuation.
fn aligned_cuts(
  u: &Utterance,
  candidates: &[Turn],
  align: impl FnOnce(&[String]) -> Result<Vec<(u32, u32)>>,
) -> Result<Vec<(u32, usize)>> {
  if candidates.is_empty() || u.end_ms - u.start_ms > 55_000 || u.text.len() > 1200 {
    return Ok(Vec::new());
  }
  let (offsets, units): (Vec<_>, Vec<_>) = u
    .text
    .split_inclusive(char::is_whitespace)
    .scan(0, |offset, token| {
      let start = *offset;
      *offset += token.len();
      Some((start, normalize_token(token.trim_end())))
    })
    .filter(|(_, unit)| !unit.is_empty())
    .unzip();
  if units.len() < 2 || units.len() > 180 {
    return Ok(Vec::new());
  }
  let times = align(&units)?;
  let mut cuts: Vec<(u32, usize)> = Vec::new();
  for t in candidates {
    let next = times
      .windows(2)
      .enumerate()
      .filter_map(|(i, pair)| {
        let (a, b) = pair[0];
        let (c, d) = pair[1];
        let at = u.start_ms.checked_add(c)?;
        let last = cuts.last().map_or(u.start_ms, |&(at, _)| at);
        // With too little context for two embeddings, require an independent
        // phrase break. A backchannel can land in the middle of a word sequence.
        let phrase_break = c.saturating_sub(b) >= 120
          || u.text[..offsets[i + 1]]
            .trim_end()
            .ends_with([',', '.', '?', '!', '…', '。', '，', '？', '！']);
        let comparable = at.saturating_sub(last) >= 1000 && u.end_ms.saturating_sub(at) >= 1000;
        (a < b
          && b <= c
          && c < d
          && at < u.end_ms
          && at < t.end_ms
          && at.abs_diff(t.start_ms) <= 240
          && at > last
          && (phrase_break || comparable))
          .then_some((at, offsets[i + 1]))
      })
      .min_by_key(|(at, _)| at.abs_diff(t.start_ms));
    if let Some(cut) = next {
      cuts.push(cut)
    }
  }
  Ok(cuts)
}

impl SpeakerEmbedder {
  /// Recover handoffs in ordered, whitespace-delimited utterances from mono 16 kHz PCM.
  /// Supply turns from a single diarization run on the same timeline, a Qwen3 forced
  /// aligner, a word-timed retry model, and their shared language code. Original inputs
  /// are never modified. Only internal gaps are re-transcribed.
  ///
  /// # Errors
  ///
  /// Invalid or out-of-bounds timings, a retry model without word times, unsupported
  /// language, or an error from alignment, transcription or speaker embedding.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// # fn recover(pcm: &[f32], lines: &[wavo::Utterance], turns: &[wavo::Turn]) -> Result<(), wavo::Error> {
  /// let voices = wavo::SpeakerEmbedder::load("redimnet2-plus-F32.gguf")?;
  /// let align = wavo::Aligner::load_with("aligner.gguf", wavo::Backend::Auto)?;
  /// let asr = wavo::Model::load("parakeet-tdt-0.6b-v3-Q8_0.gguf")?;
  /// let result = voices.recover_speaker_changes(pcm, lines, turns, &align, &asr, "en")?;
  /// # Ok(()) }
  /// ```
  pub fn recover_speaker_changes(
    &self,
    pcm: &[f32],
    lines: &[Utterance],
    turns: &[Turn],
    aligner: &Aligner,
    asr: &Model,
    language: &str,
  ) -> Result<RecoveredSpeech> {
    let RecoveredLines { utterances, interruptions, splits } =
      self.recover_lines(pcm, lines, turns, aligner, asr, language)?;
    let mut changes = self.speaker_changes(pcm, &utterances, turns)?;
    for i in splits {
      changes[i] = SpeakerChange::Different(ChangeConfidence::Tentative);
    }
    Ok(RecoveredSpeech { utterances, changes, interruptions })
  }

  /// The HTTP response uses only the edited lines and interruption candidates.
  /// Skip the final pairwise embedding pass, retaining the same timing checks.
  #[cfg(feature = "cli")]
  #[doc(hidden)]
  pub fn _recover_utterances(
    &self,
    pcm: &[f32],
    lines: &[Utterance],
    turns: &[Turn],
    aligner: &Aligner,
    asr: &Model,
    language: &str,
  ) -> Result<(Vec<Utterance>, Vec<Turn>)> {
    let RecoveredLines { utterances, interruptions, .. } =
      self.recover_lines(pcm, lines, turns, aligner, asr, language)?;
    validate_utterances(pcm, &utterances)?;
    Ok((utterances, interruptions))
  }

  fn recover_lines(
    &self,
    pcm: &[f32],
    lines: &[Utterance],
    turns: &[Turn],
    aligner: &Aligner,
    asr: &Model,
    language: &str,
  ) -> Result<RecoveredLines> {
    if asr.family.arch().meta().timing != Timing::Word {
      bail!("speaker recovery requires word-timed ASR")
    }
    if !asr.languages().is_empty() && !asr.languages().iter().any(|x| x == language) {
      bail!("unsupported retry language {language:?}")
    }
    // Validate the language even on a recording with no uncertain regions.
    aligner.align_units(&[], &[], language)?;
    let opts = Options {
      language: asr.takes_language().then(|| language.to_string()),
      ..Default::default()
    };
    let audio_ms = u32::try_from(pcm.len() / 16).unwrap_or(u32::MAX);
    if turns.iter().any(|t| t.start_ms >= t.end_ms || t.end_ms > audio_ms)
      || validate_utterances(pcm, lines).is_err()
    {
      bail!("invalid speaker recovery timeline")
    }
    let mut turns = turns.to_vec();
    turns.sort_by_key(|t| t.start_ms);
    let activity = active_spans(&turns);
    let mut utterances = Vec::with_capacity(lines.len());
    let mut interruptions = Vec::new();
    let mut splits = Vec::new();
    let mut missing = gaps(lines, &activity).into_iter().peekable();
    let mut candidates = unmatched(lines, &turns).into_iter().peekable();
    let mut covered = 0;
    for (i, u) in lines.iter().enumerate() {
      // An overlapping MOSS line already owns some words here. Splitting its
      // neighbor can reorder both their text and the decisions at their starts.
      let next_start = lines.get(i + 1).map_or(u32::MAX, |v| v.start_ms);
      let isolated = u.start_ms >= covered && u.end_ms <= next_start;
      let previous_end = covered;
      covered = covered.max(u.end_ms);
      while missing.peek().is_some_and(|(j, _)| *j == i) {
        let (_, span) = missing.next().unwrap();
        if let Some(extra) = retry_gap(pcm, span, lines.get(i - 1), Some(u), &|samples| {
          Ok(asr.transcribe_with(samples, &opts)?.words())
        })? {
          utterances.push(extra);
        }
      }
      let mut internal = Vec::new();
      while candidates.peek().is_some_and(|t| t.start_ms < u.end_ms) {
        let t = candidates.next().unwrap();
        if t.start_ms <= u.start_ms || t.end_ms - t.start_ms < 160 {
          continue;
        }
        if overlap(t, &activity) {
          if t.end_ms - t.start_ms <= 2000 && t.start_ms >= previous_end && t.start_ms < next_start
          {
            interruptions.push(t)
          }
        } else if isolated {
          internal.push(t)
        }
      }
      let cuts = aligned_cuts(u, &internal, |units| {
        aligner.align_units(clip(pcm, u.start_ms, u.end_ms), units, language)
      })?;
      let mut start = u.start_ms;
      let mut byte = 0;
      for (at, offset) in cuts {
        let left = start.max(at.saturating_sub(1800));
        let right = u.end_ms.min(at.saturating_add(1800));
        if !handoff(&activity, left, at, right) {
          continue;
        }
        if at - left >= 1000 && right - at >= 1000 {
          let a = self.embed(clip(pcm, left, at))?;
          let b = self.embed(clip(pcm, at, right))?;
          if cosine(&a, &b) > 0.20 {
            continue;
          }
        }
        utterances.push(Utterance {
          start_ms: start,
          end_ms: at,
          text: u.text[byte..offset].trim().into(),
          ..Default::default()
        });
        splits.push(utterances.len() - 1);
        start = at;
        byte = offset;
      }
      utterances.push(if byte == 0 {
        u.clone()
      } else {
        Utterance {
          start_ms: start,
          end_ms: u.end_ms,
          text: u.text[byte..].trim().into(),
          ..Default::default()
        }
      });
    }
    Ok(RecoveredLines { utterances, interruptions, splits })
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn line(start_ms: u32, end_ms: u32, text: &str) -> Utterance {
    Utterance { start_ms, end_ms, text: text.into(), ..Default::default() }
  }

  fn turn(start_ms: u32, end_ms: u32, speaker: u32) -> Turn {
    Turn { start_ms, end_ms, speaker }
  }

  #[test]
  fn recovery_allows_overlap_but_rejects_invalid_intervals() {
    let pcm = [0.; 1600];
    let lines = [line(10, 100, "one"), line(20, 40, "two")];
    validate_utterances(&pcm, &lines).unwrap();
    assert!(validate_utterances(&pcm[..1599], &lines).is_err());
    for (start, end) in [(20, 20), (40, 20), (9, 40)] {
      assert!(validate_utterances(&pcm, &[lines[0].clone(), line(start, end, "two")]).is_err());
    }
  }

  #[test]
  fn rapid_onsets_share_at_most_one_existing_boundary() {
    let lines = [line(0, 1000, "one"), line(1000, 3000, "two")];
    let turns = [turn(0, 1000, 2), turn(980, 1190, 5), turn(1210, 3000, 2)];
    assert_eq!(unmatched(&lines, &turns), [turns[2]]);
    let spans = active_spans(&[turn(0, 3000, 2), turn(1000, 1200, 5)]);
    assert!(overlap(turn(1000, 1200, 5), &spans));
    assert!(!overlap(turn(1200, 1400, 2), &spans));
  }

  #[test]
  fn cuts_follow_words_and_keep_unicode_and_punctuation() {
    let u = line(2000, 5400, "Café?  — Oui! Voilà.");
    let cuts = aligned_cuts(&u, &[turn(3060, 3500, 2), turn(3420, 5000, 1)], |units| {
      assert_eq!(units, ["Café", "Oui", "Voilà"]);
      Ok(vec![(10, 800), (1000, 1300), (1450, 2000)])
    })
    .unwrap();
    assert_eq!(cuts.len(), 2);
    assert_eq!(cuts[0].0, 3000);
    assert_eq!(&u.text[..cuts[0].1], "Café?  — ");
    assert_eq!(&u.text[cuts[0].1..cuts[1].1], "Oui! ");
    assert_eq!(&u.text[cuts[1].1..], "Voilà.");
    assert!(aligned_cuts(&u, &[turn(3000, 5200, 2)], |_| Ok(vec![])).unwrap().is_empty());
    assert!(
      aligned_cuts(&u, &[turn(3000, 5200, 2)], |_| Ok(vec![(0, 100), (1600, 1900), (2100, 2300)]))
        .unwrap()
        .is_empty()
    );
  }

  #[test]
  fn brief_voice_needs_a_phrase_break_before_splitting_words() {
    let u = line(0, 1200, "components design.");
    let turns = [turn(700, 1200, 2)];
    assert!(aligned_cuts(&u, &turns, |_| Ok(vec![(0, 690), (700, 1150)])).unwrap().is_empty());
    assert_eq!(aligned_cuts(&u, &turns, |_| Ok(vec![(0, 530), (700, 1150)])).unwrap(), [(700, 11)]);
  }

  #[test]
  fn interruption_does_not_split_resuming_voice() {
    let spans = active_spans(&[turn(0, 1200, 1), turn(1200, 1440, 2), turn(1440, 2600, 1)]);
    assert!(!handoff(&spans, 0, 1440, 2600));
    assert!(handoff(&spans, 0, 1200, 1440));
    assert!(handoff(&spans, 1200, 1440, 2600));
    assert!(!handoff(&spans, 1300, 1440, 2600));
  }

  #[test]
  fn gap_retry_excludes_overlap_and_nested_utterances() {
    let lines = [line(0, 3000, "one"), line(1000, 2000, "two"), line(5000, 6000, "three")];
    let spans = active_spans(&[turn(0, 6000, 0), turn(3500, 4100, 1)]);
    assert_eq!(gaps(&lines, &spans), [(2, 3000..3500), (2, 4100..5000)]);
  }

  #[test]
  fn retries_require_stable_words_and_exclude_context() {
    let pcm = vec![0.; 48000];
    let decode = |audio: &[f32]| {
      let start = if audio.len() > 24000 { 750 } else { 220 };
      Ok(vec![
        Word { start_ms: 10, end_ms: 90, text: "context".into(), ..Default::default() },
        Word { start_ms: start, end_ms: start + 200, text: "Okay.".into(), ..Default::default() },
      ])
    };
    let result = retry_gap(&pcm, 1000..2000, None, None, &decode).unwrap().unwrap();
    assert_eq!(result, line(1100, 1300, "Okay."));
    assert!(
      retry_gap(&pcm, 1000..2000, Some(&line(0, 800, "okay?")), None, &decode).unwrap().is_none()
    );
    assert!(
      retry_gap(&pcm, 1000..2000, None, None, &|audio| {
        if audio.len() > 24000 { decode(audio) } else { Ok(vec![]) }
      })
      .unwrap()
      .is_none()
    );
  }
}
