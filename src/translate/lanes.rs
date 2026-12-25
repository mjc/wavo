// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Translation-specific prefix reuse and repetition-guard helpers.

/// Returns the longest prefix shared by all `prompts`, leaving every prompt at least its final
/// token (the first decode step's input).
pub(crate) fn common_prefix_len(prompts: &[&[u32]]) -> usize {
  let Some((first, rest)) = prompts.split_first() else { return 0 };
  let mut n = first.len();
  let mut last = first.len().saturating_sub(1);
  for p in rest {
    n = n.min(p.iter().zip(first.iter().take(n)).take_while(|(a, b)| a == b).count());
    last = last.min(p.len().saturating_sub(1));
  }
  n.min(last)
}

/// Appends `token` via [`crate::lanes::accept_token`] and trims a trailing repeated n-gram loop
/// (`min_p..=max_p` repeated `times` times) if a new token was appended. Returns whether the lane
/// should keep decoding.
pub(crate) fn accept_token_guarded(
  out: &mut Vec<u32>,
  token: u32,
  cap: usize,
  is_stop: impl FnMut(u32) -> bool,
  min_p: usize,
  max_p: usize,
  times: usize,
) -> bool {
  let prev_len = out.len();
  let keep = crate::lanes::accept_token(out, token, cap, is_stop);
  if out.len() > prev_len
    && let Some(trim_to) = repeat_loop_trim(out, min_p, max_p, times)
  {
    out.truncate(trim_to);
    return false;
  }
  keep
}

/// Detects a repeated n-gram loop at the tail of `out`.
///
/// If any n-gram of length `p` in `min_p..=max_p` repeats `times` consecutive times at the tail,
/// returns `Some(out.len() - (times - 1) * p)` to keep the first occurrence and trim the trailing
/// duplicates.
pub(crate) fn repeat_loop_trim(
  out: &[u32],
  min_p: usize,
  max_p: usize,
  times: usize,
) -> Option<usize> {
  if times < 2 {
    return None;
  }
  // An empty n-gram repeats trivially; it is no loop.
  for p in min_p.max(1)..=max_p {
    let need = p * times;
    if out.len() < need {
      continue;
    }
    let tail = &out[out.len() - need..];
    if (1..times).all(|t| tail[t * p..(t + 1) * p] == tail[0..p]) {
      return Some(out.len() - (times - 1) * p);
    }
  }
  None
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn common_prefix_len_keeps_last_token_per_prompt() {
    assert_eq!(common_prefix_len(&[]), 0);
    assert_eq!(common_prefix_len(&[&[1, 2, 3]]), 2);
    assert_eq!(common_prefix_len(&[&[1, 2, 3], &[1, 2, 3]]), 2);
    assert_eq!(common_prefix_len(&[&[1, 2, 3, 4], &[1, 2, 9]]), 2);
    assert_eq!(common_prefix_len(&[&[1, 2], &[1, 2, 3, 4]]), 1);
    assert_eq!(common_prefix_len(&[&[], &[1, 2]]), 0);
  }

  #[test]
  fn common_prefix_len_edges() {
    // One prompt keeps its last token for the first decode step.
    assert_eq!(common_prefix_len(&[&[7]]), 0);
    // An empty prompt leaves no shared prefix, wherever it sits.
    assert_eq!(common_prefix_len(&[&[], &[1, 2]]), 0);
    assert_eq!(common_prefix_len(&[&[1, 2], &[]]), 0);
    // A prompt that is a prefix of another: the shorter one's last token is kept.
    assert_eq!(common_prefix_len(&[&[1, 2, 3], &[1, 2]]), 1);
    // No shared prefix at all.
    assert_eq!(common_prefix_len(&[&[1, 2, 3], &[9, 2, 3]]), 0);
    // Mixed lengths share only the common head.
    assert_eq!(common_prefix_len(&[&[1, 2, 3, 4], &[1, 2, 9], &[1, 2, 3]]), 2);
  }

  #[test]
  fn repeat_loop_trim_trims_and_ignores_normal_text() {
    let t: Vec<u32> = [1, 2, 3, 4].into_iter().cycle().take(16).collect();
    assert_eq!(repeat_loop_trim(&t, 4, 12, 4), Some(4));
    let t: Vec<u32> = (10..18).cycle().take(32).collect();
    assert_eq!(repeat_loop_trim(&t, 4, 12, 4), Some(8));
    let three: Vec<u32> = [5, 6, 7, 8].into_iter().cycle().take(12).collect();
    assert_eq!(repeat_loop_trim(&three, 4, 12, 4), None);
    let normal: Vec<u32> = (0..40).collect();
    assert_eq!(repeat_loop_trim(&normal, 4, 12, 4), None);
    assert_eq!(repeat_loop_trim(&t, 4, 12, 1), None);
  }

  #[test]
  fn repeat_loop_trim_edges() {
    // An odd leading token stays; only the repeating tail goes.
    let t: Vec<u32> = [9, 5, 6, 5, 6, 5, 6].into();
    assert_eq!(repeat_loop_trim(&t, 2, 4, 3), Some(3));
    // Only the longest period matches.
    let t: Vec<u32> = [1, 2, 3, 4, 1, 2, 3, 4].into();
    assert_eq!(repeat_loop_trim(&t, 2, 4, 2), Some(4));
    // The first occurrence is kept, the repeats trimmed.
    let t: Vec<u32> = [1, 2, 1, 2, 1, 2].into();
    assert_eq!(repeat_loop_trim(&t, 2, 2, 3), Some(2));
    // Too few tokens, no loop, or one repeat: nothing to trim.
    assert_eq!(repeat_loop_trim(&[1, 2], 2, 4, 2), None);
    assert_eq!(repeat_loop_trim(&[1, 2, 3, 4, 5], 2, 4, 2), None);
    assert_eq!(repeat_loop_trim(&[1, 2, 1, 2], 2, 2, 1), None);
    // A zero-length n-gram is no loop.
    assert_eq!(repeat_loop_trim(&[1, 2, 3], 0, 2, 2), None);
  }

  #[test]
  fn accept_token_guarded_trims_and_stops_on_loop_even_at_cap() {
    let mut out = vec![1, 2, 1, 2, 1];
    assert!(!accept_token_guarded(&mut out, 2, 6, |id| id == 9, 2, 4, 3));
    assert_eq!(out, vec![1, 2]);

    // Stop token does not append or trigger trimming.
    let mut out = vec![1, 2, 1, 2, 1];
    assert!(!accept_token_guarded(&mut out, 9, 8, |id| id == 9, 2, 4, 3));
    assert_eq!(out, vec![1, 2, 1, 2, 1]);

    // Normal token continues.
    let mut out = vec![1, 2];
    assert!(accept_token_guarded(&mut out, 3, 8, |id| id == 9, 2, 4, 3));
    assert_eq!(out, vec![1, 2, 3]);
  }
}
