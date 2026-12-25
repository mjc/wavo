// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! CPU-only lane masks and LPT slot scheduling shared across batched decode loops.

use std::collections::VecDeque;
use std::convert::Infallible;

/// Maximum number of physical decode lanes representable in a [`LaneMask`].
pub(crate) const MAX_LANES: usize = 32;

/// Compact-to-physical lane map for up to 32 decode lanes, packed as one 32-bit bitmask matching
/// `qwen3_batch.wgsl::lane_phys` and `qwen35.wgsl::lane_phys`: compact row `i` is the `i`-th set
/// bit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LaneMask(u32);

impl LaneMask {
  /// Mask with no active lanes.
  pub(crate) const EMPTY: Self = Self(0);

  /// Mask of the active (`Some`) entries in `slots`.
  pub(crate) fn from_slots<T>(slots: &[Option<T>]) -> Self {
    assert!(slots.len() <= MAX_LANES, "lane mask supports at most {MAX_LANES} lanes");
    let mut bits = 0u32;
    for (i, slot) in slots.iter().enumerate() {
      if slot.is_some() {
        bits |= 1u32 << i;
      }
    }
    Self(bits)
  }

  /// Validates and packs strictly increasing physical lanes below `max_lanes` (at most 32).
  pub(crate) fn try_from_lanes_max(active_lanes: &[usize], max_lanes: usize) -> Option<Self> {
    if max_lanes > MAX_LANES || active_lanes.len() > max_lanes {
      return None;
    }
    let mut bits = 0u32;
    let mut prev = 0usize;
    for (ci, &phys) in active_lanes.iter().enumerate() {
      if phys >= max_lanes || (ci > 0 && prev >= phys) {
        return None;
      }
      bits |= 1u32 << phys;
      prev = phys;
    }
    Some(Self(bits))
  }

  /// Validates and packs strictly increasing physical lanes below 32.
  #[cfg(test)]
  pub(crate) fn try_from_lanes(active_lanes: &[usize]) -> Option<Self> {
    Self::try_from_lanes_max(active_lanes, MAX_LANES)
  }

  /// Packs strictly increasing physical lanes below `max_lanes` (at most 32).
  pub(crate) fn from_lanes_max(active_lanes: &[usize], max_lanes: usize) -> Self {
    Self::try_from_lanes_max(active_lanes, max_lanes).unwrap_or_else(|| {
      panic!("active lanes must be strictly increasing and below {max_lanes}, got {active_lanes:?}")
    })
  }

  /// Packs strictly increasing physical lanes below 32.
  #[cfg(test)]
  pub(crate) fn from_lanes(active_lanes: &[usize]) -> Self {
    Self::from_lanes_max(active_lanes, MAX_LANES)
  }

  /// Mask of the first `n` consecutive lanes `0..n` (`n <= 32`).
  pub(crate) fn first_n(n: usize) -> Self {
    assert!(n <= MAX_LANES, "lane mask supports at most {MAX_LANES} lanes, got {n}");
    Self(((1u64 << n) - 1) as u32)
  }

  /// Number of active lanes.
  pub(crate) const fn len(self) -> usize {
    self.0.count_ones() as usize
  }

  /// Whether no lanes are active.
  pub(crate) const fn is_empty(self) -> bool {
    self.0 == 0
  }

  /// Bitmask covering the compact rows `0..self.len()`.
  pub(crate) const fn compact_mask(self) -> u32 {
    ((1u64 << self.len()) - 1) as u32
  }

  /// Raw 32-bit bitmask over physical lanes.
  pub(crate) const fn physical_mask(self) -> u32 {
    self.0
  }

  /// Whether physical `lane` is active in this mask.
  pub(crate) const fn contains(self, lane: usize) -> bool {
    lane < MAX_LANES && (self.0 & (1u32 << lane)) != 0
  }

  /// Marks physical `lane` active (`lane < 32`).
  pub(crate) fn set(&mut self, lane: usize) {
    assert!(lane < MAX_LANES, "lane {lane} out of range for {MAX_LANES}-lane mask");
    self.0 |= 1u32 << lane;
  }

  /// Marks physical `lane` inactive (`lane < 32`).
  pub(crate) fn clear(&mut self, lane: usize) {
    assert!(lane < MAX_LANES, "lane {lane} out of range for {MAX_LANES}-lane mask");
    self.0 &= !(1u32 << lane);
  }

  /// Iterates active physical lane indices in ascending order.
  pub(crate) const fn iter(self) -> LaneIter {
    LaneIter(self.0)
  }

  /// Calls `f(compact_row, physical_lane)` for every active lane in ascending order.
  pub(crate) fn for_each_lane(self, mut f: impl FnMut(usize, usize)) {
    for (row, lane) in self.iter().enumerate() {
      f(row, lane);
    }
  }

  /// Writes active physical lane indices into `dst` in ascending order and returns the count.
  pub(crate) fn write_lanes(self, dst: &mut [usize]) -> usize {
    let n = self.len();
    assert!(dst.len() >= n, "destination slice ({}) smaller than active lanes ({n})", dst.len());
    for (row, lane) in self.iter().enumerate() {
      dst[row] = lane;
    }
    n
  }

  /// Packs active physical lanes below 8 in ascending order into consecutive 4-bit nibbles
  /// (`lane << (4 * compact_row)`). Returns `None` if any lane `>= 8` is set.
  #[cfg(test)]
  pub(crate) fn pack_nibbles(self) -> Option<u32> {
    if (self.0 & !0xff) != 0 {
      return None;
    }
    let mut packed = 0u32;
    self.for_each_lane(|ci, lane| {
      packed |= (lane as u32) << (4 * ci);
    });
    Some(packed)
  }
}

/// Ascending iterator over the physical lane indices set in a [`LaneMask`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct LaneIter(u32);

impl Iterator for LaneIter {
  type Item = usize;

  fn next(&mut self) -> Option<Self::Item> {
    if self.0 == 0 {
      return None;
    }
    let lane = self.0.trailing_zeros() as usize;
    self.0 &= self.0 - 1;
    Some(lane)
  }

  fn size_hint(&self) -> (usize, Option<usize>) {
    let n = self.0.count_ones() as usize;
    (n, Some(n))
  }
}

impl ExactSizeIterator for LaneIter {}

/// Per-lane state for an active batched-decode slot. Stored as `Option<ActiveLane>` so active
/// masks and lane metadata cannot fall out of sync.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ActiveLane {
  pub item: usize,
  pub cur_tok: u32,
  pub pos: usize,
  pub limit: usize,
}

/// Sorts `order` in place longest-first by `key` (ties by index).
pub(crate) fn sort_lpt_by(order: &mut [usize], key: impl Fn(usize) -> usize) {
  order.sort_by(|&a, &b| key(b).cmp(&key(a)).then(a.cmp(&b)));
}

/// Returns indices `0..len` sorted longest-first by `key` (ties by caller index).
pub(crate) fn sort_lpt(len: usize, key: impl Fn(usize) -> usize) -> Vec<usize> {
  let mut order: Vec<usize> = (0..len).collect();
  sort_lpt_by(&mut order, key);
  order
}

/// Fills empty `slots` from `queue` in order, calling `make(slot, item)` for each candidate until
/// it returns `Ok(Some(entry))`. Propagates the first `Err` and returns the filled slot indices.
pub(crate) fn try_refill_slots<T, E>(
  slots: &mut [Option<T>],
  queue: &mut VecDeque<usize>,
  mut make: impl FnMut(usize, usize) -> Result<Option<T>, E>,
) -> Result<Vec<usize>, E> {
  let mut filled = Vec::new();
  for (slot, entry) in slots.iter_mut().enumerate() {
    if entry.is_some() {
      continue;
    }
    while let Some(item) = queue.pop_front() {
      if let Some(val) = make(slot, item)? {
        *entry = Some(val);
        filled.push(slot);
        break;
      }
    }
  }
  Ok(filled)
}

/// Fills empty `slots` from `queue` in order, calling `make(slot, item)` for each candidate until
/// it returns `Some(entry)`. Returns the filled slot indices.
pub(crate) fn refill_slots<T>(
  slots: &mut [Option<T>],
  queue: &mut VecDeque<usize>,
  mut make: impl FnMut(usize, usize) -> Option<T>,
) -> Vec<usize> {
  match try_refill_slots::<T, Infallible>(slots, queue, |slot, item| Ok(make(slot, item))) {
    Ok(filled) => filled,
    Err(never) => match never {},
  }
}

/// Maximum decode steps shared by all active lanes, capped by `ahead`. Returns `0` when
/// `remaining` is empty or any lane has zero budget left.
pub(crate) fn batch_budget(ahead: usize, remaining: impl IntoIterator<Item = usize>) -> usize {
  remaining.into_iter().min().map_or(0, |m| ahead.min(m))
}

/// Maximum decode steps shared by all active [`ActiveLane`] slots, capped by `ahead` and
/// optionally by the KV-cache column limit `cols`.
pub(crate) fn active_budget(
  slots: &[Option<ActiveLane>],
  out: &[Vec<u32>],
  cols: Option<usize>,
  after: usize,
  ahead: usize,
) -> usize {
  batch_budget(
    ahead,
    slots.iter().filter_map(|&s| s).map(|st| {
      let rem = st.limit.saturating_sub(out[st.item].len().saturating_add(after));
      match cols {
        Some(c) => rem.min(c.saturating_sub(st.pos.saturating_add(after))),
        None => rem,
      }
    }),
  )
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

/// Fixed-width pool of decode slots paired with its pending item queue.
pub(crate) struct LaneScheduler<T> {
  slots: Vec<Option<T>>,
  queue: VecDeque<usize>,
}

impl<T> LaneScheduler<T> {
  /// Creates a scheduler with `lanes` empty slots and an already-ordered item queue.
  pub(crate) fn new(lanes: usize, order: Vec<usize>) -> Self {
    let slots = (0..lanes).map(|_| None).collect();
    Self { slots, queue: order.into() }
  }

  /// Creates a scheduler with `lanes` empty slots and `0..len` ordered longest-first by `key`.
  pub(crate) fn from_lpt(lanes: usize, len: usize, key: impl Fn(usize) -> usize) -> Self {
    Self::new(lanes, sort_lpt(len, key))
  }

  /// Active physical-lane mask for the current slots.
  pub(crate) fn active_mask(&self) -> LaneMask {
    LaneMask::from_slots(&self.slots)
  }

  /// Whether any queued item has not yet been assigned to a slot.
  pub(crate) fn has_queued(&self) -> bool {
    !self.queue.is_empty()
  }

  /// Whether any item is still queued or active in a slot.
  pub(crate) fn has_work(&self) -> bool {
    self.has_queued() || !self.active_mask().is_empty()
  }

  /// Shared view of the physical slots.
  pub(crate) fn slots(&self) -> &[Option<T>] {
    &self.slots
  }

  /// Mutable view of the physical slots.
  pub(crate) fn slots_mut(&mut self) -> &mut [Option<T>] {
    &mut self.slots
  }

  /// Returns a reference to the occupant of `lane`, if active.
  pub(crate) fn get(&self, lane: usize) -> Option<&T> {
    self.slots[lane].as_ref()
  }

  /// Removes and returns the occupant of `lane`, freeing the slot.
  pub(crate) fn take(&mut self, lane: usize) -> Option<T> {
    self.slots[lane].take()
  }

  /// Places `val` into physical `lane`.
  pub(crate) fn set(&mut self, lane: usize, val: T) {
    self.slots[lane] = Some(val);
  }

  /// Fills empty slots from the queue via [`refill_slots`].
  pub(crate) fn refill(&mut self, make: impl FnMut(usize, usize) -> Option<T>) -> Vec<usize> {
    refill_slots(&mut self.slots, &mut self.queue, make)
  }

  /// Fills empty slots from the queue via [`try_refill_slots`].
  pub(crate) fn try_refill<E>(
    &mut self,
    make: impl FnMut(usize, usize) -> Result<Option<T>, E>,
  ) -> Result<Vec<usize>, E> {
    try_refill_slots(&mut self.slots, &mut self.queue, make)
  }
}

impl LaneScheduler<ActiveLane> {
  /// Maximum decode steps shared by all active lanes, via [`active_budget`].
  pub(crate) fn budget(
    &self,
    out: &[Vec<u32>],
    cols: Option<usize>,
    after: usize,
    ahead: usize,
  ) -> usize {
    active_budget(&self.slots, out, cols, after, ahead)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn lane_mask_empty_full_and_bounds() {
    let empty = LaneMask::EMPTY;
    assert!(empty.is_empty());
    assert_eq!((empty.len(), empty.compact_mask(), empty.physical_mask()), (0, 0, 0));
    assert_eq!(empty.iter().collect::<Vec<_>>(), Vec::<usize>::new());
    assert_eq!(empty.iter().len(), 0);
    assert_eq!(empty.pack_nibbles(), Some(0));
    assert!(!empty.contains(0));
    assert!(!empty.contains(32));

    let full = LaneMask::first_n(32);
    assert!(!full.is_empty());
    assert_eq!(full.len(), 32);
    assert_eq!(full.compact_mask(), u32::MAX);
    assert_eq!(full.physical_mask(), u32::MAX);
    assert_eq!(full.iter().len(), 32);
    assert_eq!(full.iter().collect::<Vec<_>>(), (0..32).collect::<Vec<_>>());
    assert!(full.contains(0));
    assert!(full.contains(31));
    assert!(!full.contains(32));
    assert_eq!(full.pack_nibbles(), None);

    let first_zero = LaneMask::first_n(0);
    assert_eq!(first_zero, LaneMask::EMPTY);
    let first_eight = LaneMask::first_n(8);
    assert_eq!(first_eight.physical_mask(), 0xff);
    assert_eq!(first_eight.compact_mask(), 0xff);
    assert_eq!(first_eight.pack_nibbles(), Some(0x7654_3210));
  }

  #[test]
  fn lane_mask_set_clear_and_write_lanes() {
    let mut mask = LaneMask::EMPTY;
    mask.set(3);
    mask.set(0);
    mask.set(31);
    mask.set(12);
    assert_eq!(mask.len(), 4);
    assert_eq!(mask.compact_mask(), 0b1111);
    assert_eq!(mask.physical_mask(), (1 << 0) | (1 << 3) | (1 << 12) | (1 << 31));
    assert!(mask.contains(3));
    assert!(!mask.contains(4));

    let mut buf = [99usize; 6];
    let written = mask.write_lanes(&mut buf);
    assert_eq!(written, 4);
    assert_eq!(&buf[..4], &[0, 3, 12, 31]);

    mask.clear(3);
    mask.clear(31);
    mask.clear(7); // clearing an unset lane is a no-op
    assert_eq!(mask.iter().collect::<Vec<_>>(), vec![0, 12]);
  }

  #[test]
  fn lane_mask_validates_lanes_and_packs_nibbles() {
    assert_eq!(LaneMask::try_from_lanes(&[]), Some(LaneMask::EMPTY));
    assert_eq!(LaneMask::try_from_lanes(&[0, 3, 7]).unwrap().pack_nibbles(), Some(0x730));
    assert_eq!(LaneMask::try_from_lanes(&[1, 4, 7]).unwrap().pack_nibbles(), Some(0x741));
    // Lane >= 8 is valid in the 32-bit mask, but cannot fit in the 8-lane nibble format.
    let high = LaneMask::try_from_lanes(&[0, 8]).unwrap();
    assert_eq!(high.physical_mask(), (1 << 0) | (1 << 8));
    assert_eq!(high.pack_nibbles(), None);
    // Reject duplicates, unsorted order, out-of-range lanes, and excess counts.
    assert_eq!(LaneMask::try_from_lanes(&[2, 2]), None);
    assert_eq!(LaneMask::try_from_lanes(&[5, 3]), None);
    assert_eq!(LaneMask::try_from_lanes(&[0, 32]), None);
    let too_many: Vec<usize> = (0..33).collect();
    assert_eq!(LaneMask::try_from_lanes(&too_many), None);
    // Tighter `max_lanes` cap (e.g. 16 for Qwen3 batched attention).
    assert!(LaneMask::try_from_lanes_max(&[0, 15], 16).is_some());
    assert_eq!(LaneMask::try_from_lanes_max(&[0, 16], 16), None);
    assert_eq!(LaneMask::try_from_lanes_max(&[0, 1], 1), None);
    assert_eq!(LaneMask::try_from_lanes_max(&[0], 33), None);
  }

  #[test]
  fn lane_mask_from_slots_and_for_each_lane() {
    let lane = |item| Some(ActiveLane { item, cur_tok: 0, pos: 0, limit: 4 });
    let slots = [lane(0), None, lane(1), None, lane(2)];
    let mask = LaneMask::from_slots(&slots);
    assert_eq!(mask.physical_mask(), 0b10101);
    assert_eq!(mask.compact_mask(), 0b111);
    assert_eq!(mask.len(), 3);
    assert_eq!(mask.pack_nibbles(), Some((2 << 4) | (4 << 8)));
    let mut pairs = Vec::new();
    mask.for_each_lane(|col, l| pairs.push((col, l)));
    assert_eq!(pairs, vec![(0, 0), (1, 2), (2, 4)]);

    let all_none: [Option<ActiveLane>; 4] = [None; 4];
    assert_eq!(LaneMask::from_slots(&all_none), LaneMask::EMPTY);
    let all_full: [Option<usize>; 32] = std::array::from_fn(Some);
    assert_eq!(LaneMask::from_slots(&all_full), LaneMask::first_n(32));
  }

  #[test]
  fn sort_lpt_orders_longest_first_with_stable_ties() {
    assert_eq!(sort_lpt(0, |i| i), Vec::<usize>::new());
    let keys = [10, 40, 20, 40, 5];
    assert_eq!(sort_lpt(keys.len(), |i| keys[i]), vec![1, 3, 2, 0, 4]);
    let mut order = vec![4, 2, 0];
    sort_lpt_by(&mut order, |i| [10, 99, 10, 99, 30][i]);
    assert_eq!(order, vec![4, 0, 2]);
  }

  #[test]
  fn scheduler_allocates_refills_and_skips_rejected_items_in_order() {
    let keys = [10, 40, 0, 30, 20];
    let mut sched = LaneScheduler::<ActiveLane>::from_lpt(2, keys.len(), |i| keys[i]);
    assert!(sched.has_queued());
    assert!(sched.has_work());
    assert!(sched.active_mask().is_empty());

    // Initial fill skips nothing: picks 1 (40) then 3 (30).
    let filled = sched.refill(|_lane, item| {
      (keys[item] > 0).then_some(ActiveLane { item, cur_tok: item as u32, pos: 0, limit: 4 })
    });
    assert_eq!(filled, vec![0, 1]);
    assert_eq!(sched.get(0).unwrap().item, 1);
    assert_eq!(sched.get(1).unwrap().item, 3);
    assert_eq!(sched.active_mask().physical_mask(), 0b11);

    // Full slots leave the queue untouched.
    assert!(sched.refill(|_, _| panic!("must not pop when full")).is_empty());

    // Free slot 1: gets 4 (20), slot 0 stays on 1 (40).
    assert_eq!(sched.take(1).unwrap().item, 3);
    let filled = sched.refill(|_lane, item| {
      (keys[item] > 0).then_some(ActiveLane { item, cur_tok: item as u32, pos: 0, limit: 4 })
    });
    assert_eq!(filled, vec![1]);
    assert_eq!(sched.get(0).unwrap().item, 1);
    assert_eq!(sched.get(1).unwrap().item, 4);

    // Free slot 0: gets 0 (10), skipping 2 (0) when it is reached next.
    sched.take(0);
    let filled = sched.refill(|_lane, item| {
      (keys[item] > 0).then_some(ActiveLane { item, cur_tok: item as u32, pos: 0, limit: 4 })
    });
    assert_eq!(filled, vec![0]);
    assert_eq!(sched.get(0).unwrap().item, 0);
    assert!(sched.has_queued());

    // Free slot 1: item 2 is rejected and skipped, queue drains cleanly.
    sched.take(1);
    let filled = sched.refill(|_lane, item| {
      (keys[item] > 0).then_some(ActiveLane { item, cur_tok: item as u32, pos: 0, limit: 4 })
    });
    assert!(filled.is_empty());
    assert!(!sched.has_queued());
    assert!(sched.has_work());

    sched.take(0);
    assert!(!sched.has_work());
  }

  #[test]
  fn try_refill_propagates_errors_without_losing_active_lanes() {
    let mut sched = LaneScheduler::<usize>::new(2, vec![10, 20, 30]);
    let res =
      sched.try_refill(|slot, item| if slot == 1 { Err("prefill boom") } else { Ok(Some(item)) });
    assert_eq!(res, Err("prefill boom"));
    assert_eq!(sched.get(0), Some(&10));
    assert_eq!(sched.get(1), None);
    // The failing item was popped; the next queued item remains available.
    assert_eq!(sched.refill(|_, item| Some(item)), vec![1]);
    assert_eq!(sched.get(1), Some(&30));
  }

  #[test]
  fn budget_respects_empty_limit_cols_after_and_ahead() {
    assert_eq!(batch_budget(4, []), 0);
    assert_eq!(batch_budget(4, [10, 6]), 4);
    assert_eq!(batch_budget(4, [10, 2]), 2);
    assert_eq!(batch_budget(4, [10, 0]), 0);
    assert_eq!(batch_budget(0, [10, 5]), 0);

    let mut sched = LaneScheduler::<ActiveLane>::new(2, Vec::new());
    let out = vec![vec![1, 2], vec![3]];
    assert_eq!(sched.budget(&out, Some(10), 0, 4), 0);

    sched.set(0, ActiveLane { item: 0, cur_tok: 0, pos: 5, limit: 5 }); // rem 3
    sched.set(1, ActiveLane { item: 1, cur_tok: 0, pos: 7, limit: 10 }); // rem 9
    // Without cols cap, limited by lane 0's remaining token limit (3).
    assert_eq!(sched.budget(&out, None, 0, 4), 3);
    assert_eq!(sched.budget(&out, None, 1, 4), 2);
    assert_eq!(sched.budget(&out, None, 3, 4), 0);
    assert_eq!(sched.budget(&out, None, 100, 4), 0);
    // With cols = 9, lane 1 only has 9 - 7 = 2 columns left.
    assert_eq!(sched.budget(&out, Some(9), 0, 4), 2);
    assert_eq!(sched.budget(&out, Some(9), 1, 4), 1);
    assert_eq!(sched.budget(&out, Some(9), 2, 4), 0);
    // Larger cols cap leaves `ahead` as the bound.
    assert_eq!(sched.budget(&out, Some(32), 0, 2), 2);
  }

  #[test]
  fn accept_token_covers_eos_cap_and_zero_cap() {
    let stop = |t: u32| t == 9;

    let mut out = Vec::new();
    assert!(!accept_token(&mut out, 9, 8, stop));
    assert!(out.is_empty());

    let mut out = Vec::new();
    assert!(accept_token(&mut out, 1, 8, stop));
    assert!(!accept_token(&mut out, 9, 8, stop));
    assert_eq!(out, vec![1]);

    let mut out = Vec::new();
    assert!(accept_token(&mut out, 1, 2, stop));
    assert!(!accept_token(&mut out, 2, 2, stop));
    assert_eq!(out, vec![1, 2]);
    assert!(!accept_token(&mut out, 3, 2, stop));
    assert_eq!(out, vec![1, 2]);

    let mut out = Vec::new();
    assert!(!accept_token(&mut out, 1, 0, stop));
    assert!(out.is_empty());
  }
}
