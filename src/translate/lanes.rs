// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Shared batched-decode scheduling and stopping helpers for translation families.

/// Schedules items longest-first (ties by caller index) into groups of at most `lanes` so each
/// group finishes together and wastes fewer decode steps on stopped lanes.
pub(crate) fn plan_lpt(keys: &[usize], lanes: usize) -> Vec<Vec<usize>> {
  let mut order: Vec<usize> = (0..keys.len()).collect();
  order.sort_by(|&a, &b| keys[b].cmp(&keys[a]).then(a.cmp(&b)));
  order.chunks(lanes.max(1)).map(|g| g.to_vec()).collect()
}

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

/// Appends `token` to `out` unless it stops the lane (`is_stop`, or `out` already at `cap`).
/// Returns whether the lane should keep decoding.
pub(crate) fn accept_token(
  out: &mut Vec<u32>,
  token: u32,
  cap: usize,
  mut is_stop: impl FnMut(u32) -> bool,
) -> bool {
  if out.len() >= cap || is_stop(token) {
    return false;
  }
  out.push(token);
  out.len() < cap
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn plan_lpt_groups_longest_first_and_preserves_tie_order() {
    assert_eq!(plan_lpt(&[10, 40, 20, 40, 5], 2), vec![vec![1, 3], vec![2, 0], vec![4]]);
    assert!(plan_lpt(&[], 4).is_empty());
  }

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
  fn accept_token_stops_on_eos_or_cap() {
    let mut out = Vec::new();
    let is_stop = |t: u32| t == 9;
    assert!(accept_token(&mut out, 1, 2, &is_stop));
    assert!(!accept_token(&mut out, 2, 2, &is_stop));
    assert_eq!(out, vec![1, 2]);
    assert!(!accept_token(&mut out, 3, 2, &is_stop));
    assert_eq!(out, vec![1, 2]);

    let mut out = Vec::new();
    assert!(!accept_token(&mut out, 9, 5, &is_stop));
    assert!(out.is_empty());
  }
}
