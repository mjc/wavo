// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use std::collections::BTreeMap;

use crate::Turn;

/// Half-open span `[start_ms, end_ms)` with the sorted, deduplicated speakers active in it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ActiveSpan {
  pub(crate) start_ms: u32,
  pub(crate) end_ms: u32,
  pub(crate) speakers: Vec<u32>,
}

impl ActiveSpan {
  pub(crate) const fn duration_ms(&self) -> u32 {
    self.end_ms.saturating_sub(self.start_ms)
  }
}

/// Disjoint half-open spans covering all valid (`end_ms > start_ms`) turns without dropping
/// simultaneous speakers or allocating by speaker ID magnitude.
pub(crate) fn active_spans(turns: &[Turn]) -> Vec<ActiveSpan> {
  // Ends (0) sort before starts (1) so touching alternating turns do not create overlap.
  let mut events: Vec<(u32, u8, u32)> = Vec::with_capacity(turns.len().saturating_mul(2));
  for t in turns {
    if t.end_ms > t.start_ms {
      events.push((t.start_ms, 1, t.speaker));
      events.push((t.end_ms, 0, t.speaker));
    }
  }
  events.sort_unstable();

  let mut active: BTreeMap<u32, usize> = BTreeMap::new();
  let mut out: Vec<ActiveSpan> = Vec::new();
  let mut idx = 0;
  let mut prev_ms = 0;

  while idx < events.len() {
    let at_ms = events[idx].0;
    if !active.is_empty() && at_ms > prev_ms {
      let speakers: Vec<u32> = active.keys().copied().collect();
      match out.last_mut() {
        Some(last) if last.end_ms == prev_ms && last.speakers == speakers => last.end_ms = at_ms,
        _ => out.push(ActiveSpan { start_ms: prev_ms, end_ms: at_ms, speakers }),
      }
    }

    while idx < events.len() && events[idx].0 == at_ms {
      let (_, kind, speaker) = events[idx];
      if kind == 1 {
        *active.entry(speaker).or_insert(0) += 1;
      } else if let Some(count) = active.get_mut(&speaker) {
        if *count <= 1 {
          active.remove(&speaker);
        } else {
          *count -= 1;
        }
      }
      idx += 1;
    }
    prev_ms = at_ms;
  }

  out
}

#[cfg(test)]
mod tests {
  use super::*;
  fn turn(speaker: u32, start_ms: u32, end_ms: u32) -> Turn {
    Turn { speaker, start_ms, end_ms }
  }

  #[test]
  fn true_two_way_and_three_way_overlaps_retain_all_speakers() {
    let turns = [
      turn(0, 0, 1200),
      turn(1, 400, 1400),
      turn(2, 700, 1000),
      turn(0, 2000, 2600),
      turn(0, 2100, 2500), // duplicate turn for the same speaker is not overlap
    ];
    let spans = active_spans(&turns);
    assert_eq!(
      spans,
      [
        ActiveSpan { start_ms: 0, end_ms: 400, speakers: vec![0] },
        ActiveSpan { start_ms: 400, end_ms: 700, speakers: vec![0, 1] },
        ActiveSpan { start_ms: 700, end_ms: 1000, speakers: vec![0, 1, 2] },
        ActiveSpan { start_ms: 1000, end_ms: 1200, speakers: vec![0, 1] },
        ActiveSpan { start_ms: 1200, end_ms: 1400, speakers: vec![1] },
        ActiveSpan { start_ms: 2000, end_ms: 2600, speakers: vec![0] },
      ]
    );
  }
}
