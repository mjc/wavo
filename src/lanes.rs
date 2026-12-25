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
  #[cfg(test)]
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
  #[cfg(test)]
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
  #[cfg(test)]
  pub(crate) const fn contains(self, lane: usize) -> bool {
    lane < MAX_LANES && (self.0 & (1u32 << lane)) != 0
  }

  /// Marks physical `lane` active (`lane < 32`).
  #[cfg(test)]
  pub(crate) fn set(&mut self, lane: usize) {
    assert!(lane < MAX_LANES, "lane {lane} out of range for {MAX_LANES}-lane mask");
    self.0 |= 1u32 << lane;
  }

  /// Marks physical `lane` inactive (`lane < 32`).
  #[cfg(test)]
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

/// Maximum starting position across all active [`ActiveLane`] slots (`0` when empty).
pub(crate) fn active_max_pos(slots: &[Option<ActiveLane>]) -> usize {
  slots.iter().filter_map(|&s| s).map(|st| st.pos).max().unwrap_or(0)
}

/// Writes each lane's position (plus `advance`) as raw `u32` bits into `pos_bits`, storing `0.0`
/// for empty slots. Returns the maximum advanced position across active lanes.
pub(crate) fn write_active_positions(
  slots: &[Option<ActiveLane>],
  pos_bits: &mut [f32],
  advance: usize,
) -> usize {
  let mut max_pos = 0usize;
  for (lane, &slot) in slots.iter().enumerate() {
    match slot {
      Some(st) => {
        let p = st.pos + advance;
        max_pos = max_pos.max(p);
        pos_bits[lane] = f32::from_bits(p as u32);
      }
      None => pos_bits[lane] = 0.0,
    }
  }
  max_pos
}

/// Writes active lane tokens into `tok_bits` in ascending physical-lane order (matching `mask`).
pub(crate) fn write_active_tokens(
  slots: &[Option<ActiveLane>],
  mask: LaneMask,
  tok_bits: &mut [f32],
) {
  mask.for_each_lane(|ci, lane| {
    if let Some(st) = slots[lane] {
      tok_bits[ci] = f32::from_bits(st.cur_tok);
    }
  });
}

/// Snapshot of the active lanes and positions for a recorded speculative decode batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BatchPlan {
  /// Number of decode steps recorded in this batch (`>= 1`).
  pub steps: usize,
  /// Maximum starting position across active lanes.
  pub max_pos: usize,
  /// Physical-lane mask owned by this batch.
  pub mask: LaneMask,
  /// Ping-pong buffer index (`0` or `1`) holding this batch's inputs and outputs.
  pub ping: usize,
}

/// Family-specific hooks for [`drive_speculative`].
pub(crate) trait SpeculativeLoop {
  /// Recorded batch handle (e.g. `gpu::Recorded`, or a fake handle in unit tests).
  type Recorded;
  /// Readback output produced by executing a recorded batch.
  type Output;
  /// Error propagated from batch completion or slot refill.
  type Error;

  /// Current active physical-lane mask.
  fn active_mask(&self) -> LaneMask;

  /// Shared decode step budget across `mask` assuming `after` speculative steps are already
  /// recorded (`0` stops fresh recording or skips speculative recording).
  fn budget(&self, mask: LaneMask, after: usize) -> usize;

  /// Maximum starting position across currently active lanes (`0` when empty).
  fn max_pos(&self) -> usize;

  /// Records a fresh (non-chained) batch of `plan.steps` steps from current lane state.
  fn record_fresh(&mut self, plan: BatchPlan) -> Self::Recorded;

  /// Records a speculative batch of `plan.steps` steps chained off `prev`'s final output row.
  /// Returns `None` when the backend declines to speculate (e.g. KV-cache column limit).
  fn record_spec(&mut self, prev: BatchPlan, plan: BatchPlan) -> Option<Self::Recorded>;

  /// Runs optional CPU overlap work while the submitted batch executes, after speculative
  /// recording.
  fn on_wait(&mut self) {}

  /// Accepts `plan.steps` tokens for `plan.mask` from `output`, returning whether any lane
  /// stopped.
  fn accept(&mut self, plan: BatchPlan, output: &Self::Output) -> bool;

  /// Refills any freed slots from the pending queue, returning whether any lane was refilled.
  fn refill(&mut self) -> Result<bool, Self::Error>;
}

/// Drives a ping-pong speculative batched decode loop over `state`.
///
/// Each iteration executes either the verified pending speculative batch or a freshly recorded
/// batch, concurrently records the next speculative batch (and invokes
/// [`SpeculativeLoop::on_wait`]) inside `finish`, accepts the returned tokens, refills freed
/// slots, and keeps the speculative batch only when no lane stopped, no lane was refilled, the
/// active mask is unchanged, and both `budget` and `max_pos` match what was recorded.
pub(crate) fn drive_speculative<S: SpeculativeLoop>(
  state: &mut S,
  mut finish: impl FnMut(S::Recorded, &mut dyn FnMut()) -> Result<S::Output, S::Error>,
) -> Result<(), S::Error> {
  let mut pending: Option<(S::Recorded, BatchPlan)> = None;
  let mut ping = 0usize;

  loop {
    let cur_mask = state.active_mask();
    if cur_mask.is_empty() {
      break;
    }
    let (rec, cur_plan) = if let Some(p) = pending.take() {
      p
    } else {
      let steps = state.budget(cur_mask, 0);
      if steps == 0 {
        break;
      }
      let plan = BatchPlan { steps, max_pos: state.max_pos(), mask: cur_mask, ping };
      (state.record_fresh(plan), plan)
    };

    let mut next: Option<(S::Recorded, BatchPlan)> = None;
    let mut meanwhile = || {
      let next_steps = state.budget(cur_plan.mask, cur_plan.steps);
      if next_steps > 0 {
        let spec = BatchPlan {
          steps: next_steps,
          max_pos: cur_plan.max_pos + cur_plan.steps,
          mask: cur_plan.mask,
          ping: 1 - cur_plan.ping,
        };
        if let Some(rec2) = state.record_spec(cur_plan, spec) {
          next = Some((rec2, spec));
        }
      }
      state.on_wait();
    };
    let output = finish(rec, &mut meanwhile)?;

    let stopped = state.accept(cur_plan, &output);
    let refilled = state.refill()?;

    if let Some((nr_rec, nr)) = next {
      let after_mask = state.active_mask();
      let keep = !stopped
        && !refilled
        && !after_mask.is_empty()
        && after_mask == nr.mask
        && state.budget(after_mask, 0) == nr.steps
        && state.max_pos() == nr.max_pos;
      if keep {
        pending = Some((nr_rec, nr));
      } else {
        drop(nr_rec);
      }
    }
    ping = 1 - cur_plan.ping;
  }

  Ok(())
}

/// Single-lane greedy decode with a reusable stack buffer of up to `N` speculative tokens per
/// step (no per-batch `Vec` allocation).
///
/// Starting from `last` at `pos`, calls `step(token, pos + emitted, budget - emitted, &mut buf)`
/// where `step` writes up to `room.min(N)` next tokens into `buf` and returns how many it wrote.
/// Calls `accept(next)` for each returned token; stops when `accept` returns `false`, `emitted`
/// reaches `budget`, or `step` writes `0` tokens.
pub(crate) fn greedy_spec<const N: usize, E>(
  last: u32,
  pos: usize,
  budget: usize,
  mut step: impl FnMut(u32, usize, usize, &mut [u32; N]) -> Result<usize, E>,
  mut accept: impl FnMut(u32) -> bool,
) -> Result<(), E> {
  let mut buf = [0u32; N];
  let mut token = last;
  let mut emitted = 0usize;
  while emitted < budget {
    let room = budget - emitted;
    let n = step(token, pos + emitted, room, &mut buf)?;
    if n == 0 {
      break;
    }
    assert!(n <= N && n <= room, "step returned {n} tokens for room {room} and buffer {N}");
    for &next in &buf[..n] {
      if !accept(next) {
        return Ok(());
      }
      emitted += 1;
      token = next;
    }
  }
  Ok(())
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
  #[cfg(test)]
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

  /// Maximum starting position across all active lanes, via [`active_max_pos`].
  pub(crate) fn max_pos(&self) -> usize {
    active_max_pos(&self.slots)
  }

  /// Writes active lane positions (plus `advance`) into `pos_bits`, via [`write_active_positions`].
  pub(crate) fn write_positions(&self, pos_bits: &mut [f32], advance: usize) -> usize {
    write_active_positions(&self.slots, pos_bits, advance)
  }

  /// Writes active lane tokens in compact order into `tok_bits`, via [`write_active_tokens`].
  pub(crate) fn write_tokens(&self, mask: LaneMask, tok_bits: &mut [f32]) {
    write_active_tokens(&self.slots, mask, tok_bits);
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

  #[test]
  fn greedy_spec_covers_batches_stop_empty_and_budget() {
    // Chains batches using the last emitted token and stops at EOS mid-batch.
    let mut calls = Vec::new();
    let mut out = Vec::new();
    greedy_spec::<4, ()>(
      10,
      5,
      6,
      |tok, pos, room, buf| {
        calls.push((tok, pos, room));
        let n = room.min(3);
        for (i, slot) in buf[..n].iter_mut().enumerate() {
          let next = tok + i as u32 + 1;
          *slot = if next == 15 { 99 } else { next };
        }
        Ok(n)
      },
      |next| {
        if next == 99 {
          return false;
        }
        out.push(next);
        true
      },
    )
    .unwrap();
    assert_eq!(out, vec![11, 12, 13, 14]);
    assert_eq!(calls, vec![(10, 5, 6), (13, 8, 3)]);

    // Stops at budget without calling `step` again.
    let mut calls = Vec::new();
    let mut out = Vec::new();
    greedy_spec::<4, ()>(
      0,
      2,
      3,
      |tok, pos, room, buf| {
        calls.push((tok, pos, room));
        let n = room.min(2);
        for (i, slot) in buf[..n].iter_mut().enumerate() {
          *slot = tok + i as u32 + 1;
        }
        Ok(n)
      },
      |next| {
        out.push(next);
        true
      },
    )
    .unwrap();
    assert_eq!(out, vec![1, 2, 3]);
    assert_eq!(calls, vec![(0, 2, 3), (2, 4, 1)]);

    // Zero tokens from `step` and zero budget both stop cleanly.
    let mut out = Vec::new();
    greedy_spec::<4, ()>(
      1,
      0,
      4,
      |_, _, _, _| Ok(0),
      |next| {
        out.push(next);
        true
      },
    )
    .unwrap();
    assert!(out.is_empty());
    greedy_spec::<4, ()>(1, 0, 0, |_, _, _, _| panic!("must not step"), |_| true).unwrap();
  }

  #[test]
  fn write_active_positions_and_tokens_match_compact_and_physical_layouts() {
    let mut sched = LaneScheduler::<ActiveLane>::new(4, Vec::new());
    sched.set(1, ActiveLane { item: 0, cur_tok: 42, pos: 5, limit: 10 });
    sched.set(3, ActiveLane { item: 1, cur_tok: 99, pos: 8, limit: 10 });
    assert_eq!(sched.max_pos(), 8);

    let mut pos_bits = [1.0f32; 4];
    assert_eq!(sched.write_positions(&mut pos_bits, 0), 8);
    assert_eq!(pos_bits.map(f32::to_bits), [0, 5, 0, 8]);
    assert_eq!(sched.write_positions(&mut pos_bits, 3), 11);
    assert_eq!(pos_bits.map(f32::to_bits), [0, 8, 0, 11]);

    let mask = sched.active_mask();
    let mut tok_bits = [0.0f32; 4];
    sched.write_tokens(mask, &mut tok_bits);
    assert_eq!([tok_bits[0].to_bits(), tok_bits[1].to_bits()], [42, 99]);

    let empty = LaneScheduler::<ActiveLane>::new(2, Vec::new());
    assert_eq!(empty.max_pos(), 0);
  }

  #[derive(Clone, Debug, PartialEq, Eq)]
  struct FakeRec {
    id: usize,
    spec_from: Option<usize>,
    plan: BatchPlan,
  }

  #[derive(Clone, Debug, PartialEq, Eq)]
  enum LoopEvent {
    Fresh(BatchPlan),
    Spec { prev: BatchPlan, plan: BatchPlan },
    Wait,
    DropUnfinished(usize),
    Accept(BatchPlan),
    Refill(bool),
  }

  struct TrackedRec {
    rec: FakeRec,
    consumed: bool,
    dropped: std::rc::Rc<std::cell::RefCell<Vec<usize>>>,
  }

  impl Drop for TrackedRec {
    fn drop(&mut self) {
      if !self.consumed {
        self.dropped.borrow_mut().push(self.rec.id);
      }
    }
  }

  type AcceptHook<'a> = Box<dyn FnMut(&mut SimLoop<'a>, BatchPlan)>;

  /// Simulated batched decoder mirroring `gpu: &Gpu` split from `state: &mut S`.
  struct SimLoop<'a> {
    sched: LaneScheduler<ActiveLane>,
    prompts: &'a [Vec<u32>],
    caps: Vec<usize>,
    out: Vec<Vec<u32>>,
    ahead: usize,
    cols: Option<usize>,
    stop_tok: u32,
    next_id: usize,
    dropped: std::rc::Rc<std::cell::RefCell<Vec<usize>>>,
    events: Vec<LoopEvent>,
    fail_refill_at: Option<usize>,
    refill_calls: usize,
    spec_max_cols: Option<usize>,
    probes: VecDeque<(usize, u32, usize)>,
    on_accept_hook: Option<AcceptHook<'a>>,
    /// Pre-computed outputs for each recorded batch id, modeling GPU output buffers.
    outputs: std::rc::Rc<std::cell::RefCell<std::collections::BTreeMap<usize, Vec<u32>>>>,
    scripted_tokens: std::collections::BTreeMap<usize, VecDeque<u32>>,
  }

  impl<'a> SimLoop<'a> {
    fn new(
      lanes: usize,
      prompts: &'a [Vec<u32>],
      caps: Vec<usize>,
      ahead: usize,
      stop_tok: u32,
    ) -> Self {
      let len = prompts.len();
      let mut s = Self {
        sched: LaneScheduler::from_lpt(lanes, len, |i| prompts[i].len()),
        prompts,
        caps,
        out: vec![Vec::new(); len],
        ahead,
        cols: None,
        stop_tok,
        next_id: 1,
        dropped: std::rc::Rc::default(),
        events: Vec::new(),
        fail_refill_at: None,
        refill_calls: 0,
        spec_max_cols: None,
        probes: VecDeque::new(),
        on_accept_hook: None,
        outputs: std::rc::Rc::default(),
        scripted_tokens: std::collections::BTreeMap::default(),
      };
      let _ = s.refill_inner().unwrap();
      s
    }

    fn synth_output(&mut self, id: usize, plan: BatchPlan, advance_from_prev: usize) {
      let na = plan.mask.len();
      let mut buf = vec![0u32; (plan.steps + 1) * na];
      plan.mask.for_each_lane(|ci, lane| {
        let st = self.sched.get(lane).unwrap();
        for s in 0..plan.steps {
          let step_pos = st.pos + advance_from_prev + s + 1;
          let tok = self
            .scripted_tokens
            .get_mut(&st.item)
            .and_then(VecDeque::pop_front)
            .unwrap_or(((st.item + 1) * 100 + step_pos) as u32);
          buf[(s + 1) * na + ci] = tok;
        }
      });
      self.outputs.borrow_mut().insert(id, buf);
    }

    fn refill_inner(&mut self) -> Result<bool, &'static str> {
      let mut filled_probe = false;
      for slot in self.sched.slots_mut() {
        if slot.is_none()
          && let Some((item, tok, limit)) = self.probes.pop_front()
          && limit > 0
        {
          *slot = Some(ActiveLane { item, cur_tok: tok, pos: 0, limit });
          filled_probe = true;
        }
      }
      let filled = self.sched.try_refill(|_lane, item| {
        let prompt = &self.prompts[item];
        let limit = self.caps[item];
        if prompt.is_empty() || limit == 0 {
          return Ok(None);
        }
        Ok(Some(ActiveLane {
          item,
          cur_tok: *prompt.last().unwrap(),
          pos: prompt.len() - 1,
          limit,
        }))
      })?;
      Ok(filled_probe || !filled.is_empty())
    }

    fn drain_dropped(&mut self) {
      let ids: Vec<usize> = self.dropped.borrow_mut().drain(..).collect();
      for id in ids {
        self.events.push(LoopEvent::DropUnfinished(id));
      }
    }
  }

  impl SpeculativeLoop for SimLoop<'_> {
    type Recorded = TrackedRec;
    type Output = Vec<u32>;
    type Error = &'static str;

    fn active_mask(&self) -> LaneMask {
      self.sched.active_mask()
    }

    fn budget(&self, _mask: LaneMask, after: usize) -> usize {
      self.sched.budget(&self.out, self.cols, after, self.ahead)
    }

    fn max_pos(&self) -> usize {
      self.sched.max_pos()
    }

    fn record_fresh(&mut self, plan: BatchPlan) -> Self::Recorded {
      let id = self.next_id;
      self.next_id += 1;
      self.events.push(LoopEvent::Fresh(plan));
      self.synth_output(id, plan, 0);
      TrackedRec {
        rec: FakeRec { id, spec_from: None, plan },
        consumed: false,
        dropped: self.dropped.clone(),
      }
    }

    fn record_spec(&mut self, prev: BatchPlan, plan: BatchPlan) -> Option<Self::Recorded> {
      if let Some(max_cols) = self.spec_max_cols
        && plan.max_pos + plan.steps >= max_cols
      {
        return None;
      }
      let id = self.next_id;
      self.next_id += 1;
      self.events.push(LoopEvent::Spec { prev, plan });
      self.synth_output(id, plan, prev.steps);
      Some(TrackedRec {
        rec: FakeRec { id, spec_from: Some(prev.ping), plan },
        consumed: false,
        dropped: self.dropped.clone(),
      })
    }

    fn on_wait(&mut self) {
      self.events.push(LoopEvent::Wait);
    }

    fn accept(&mut self, plan: BatchPlan, output: &Self::Output) -> bool {
      self.events.push(LoopEvent::Accept(plan));
      let na = plan.mask.len();
      let mut stopped = false;
      plan.mask.for_each_lane(|ci, lane| {
        let Some(mut st) = self.sched.take(lane) else { return };
        let mut keep = true;
        for s in 0..plan.steps {
          let tok = output[(s + 1) * na + ci];
          if !accept_token(&mut self.out[st.item], tok, st.limit, |id| id == self.stop_tok) {
            stopped = true;
            keep = false;
            break;
          }
          st.cur_tok = tok;
          st.pos += 1;
        }
        if keep {
          self.sched.set(lane, st);
        }
      });
      if let Some(mut hook) = self.on_accept_hook.take() {
        hook(self, plan);
      }
      stopped
    }

    fn refill(&mut self) -> Result<bool, Self::Error> {
      self.refill_calls += 1;
      if self.fail_refill_at == Some(self.refill_calls) {
        return Err("refill failed");
      }
      let refilled = self.refill_inner()?;
      self.events.push(LoopEvent::Refill(refilled));
      Ok(refilled)
    }
  }

  #[test]
  fn drive_speculative_handles_empty_and_zero_budget() {
    let prompts: Vec<Vec<u32>> = Vec::new();
    let mut sim = SimLoop::new(4, &prompts, vec![], 4, 999);
    let outs = sim.outputs.clone();
    drive_speculative(&mut sim, |mut r, m| {
      r.consumed = true;
      m();
      Ok(outs.borrow_mut().remove(&r.rec.id).unwrap())
    })
    .unwrap();
    assert!(sim.events.is_empty());

    let prompts = vec![vec![1, 2], vec![3, 4]];
    let mut sim = SimLoop::new(2, &prompts, vec![0, 0], 4, 999);
    let outs = sim.outputs.clone();
    drive_speculative(&mut sim, |mut r, m| {
      r.consumed = true;
      m();
      Ok(outs.borrow_mut().remove(&r.rec.id).unwrap())
    })
    .unwrap();
    assert!(sim.events.is_empty());
  }

  #[test]
  fn drive_speculative_chains_single_lane_and_flips_ping_pong() {
    let prompts = vec![vec![1, 2, 3]];
    let mut sim = SimLoop::new(1, &prompts, vec![5], 2, 999);
    let outs = sim.outputs.clone();
    drive_speculative(&mut sim, |mut r, m| {
      r.consumed = true;
      m();
      Ok(outs.borrow_mut().remove(&r.rec.id).unwrap())
    })
    .unwrap();
    sim.drain_dropped();

    assert_eq!(sim.out[0], vec![103, 104, 105, 106, 107]);
    // Batch 1: fresh(steps=2, pos=2, ping=0), spec(steps=2, pos=4, ping=1)
    // Batch 2: uses spec ping=1, spec(steps=1, pos=6, ping=0)
    // Batch 3: uses spec ping=0, no spec (budget after=0)
    assert_eq!(
      sim.events,
      vec![
        LoopEvent::Fresh(BatchPlan { steps: 2, max_pos: 2, mask: LaneMask::first_n(1), ping: 0 }),
        LoopEvent::Spec {
          prev: BatchPlan { steps: 2, max_pos: 2, mask: LaneMask::first_n(1), ping: 0 },
          plan: BatchPlan { steps: 2, max_pos: 4, mask: LaneMask::first_n(1), ping: 1 },
        },
        LoopEvent::Wait,
        LoopEvent::Accept(BatchPlan { steps: 2, max_pos: 2, mask: LaneMask::first_n(1), ping: 0 }),
        LoopEvent::Refill(false),
        LoopEvent::Spec {
          prev: BatchPlan { steps: 2, max_pos: 4, mask: LaneMask::first_n(1), ping: 1 },
          plan: BatchPlan { steps: 1, max_pos: 6, mask: LaneMask::first_n(1), ping: 0 },
        },
        LoopEvent::Wait,
        LoopEvent::Accept(BatchPlan { steps: 2, max_pos: 4, mask: LaneMask::first_n(1), ping: 1 }),
        LoopEvent::Refill(false),
        LoopEvent::Wait,
        LoopEvent::Accept(BatchPlan { steps: 1, max_pos: 6, mask: LaneMask::first_n(1), ping: 0 }),
        LoopEvent::Refill(false),
      ]
    );
  }

  #[test]
  fn drive_speculative_rolls_back_on_eos_and_refills_in_lpt_order() {
    // 3 prompts across 2 lanes: LPT picks item 1 (len 4) then item 2 (len 3); item 0 (len 2)
    // waits in queue. Item 2 hits EOS on step 2 of the first batch, dropping the speculative
    // batch and refilling slot 1 with item 0.
    let prompts = vec![vec![1, 2], vec![10, 20, 30, 40], vec![5, 6, 7]];
    let mut sim = SimLoop::new(2, &prompts, vec![2, 4, 4], 2, 999);
    sim.scripted_tokens.insert(2, VecDeque::from([303, 999]));
    let outs = sim.outputs.clone();
    drive_speculative(&mut sim, |mut r, m| {
      r.consumed = true;
      m();
      Ok(outs.borrow_mut().remove(&r.rec.id).unwrap())
    })
    .unwrap();
    sim.drain_dropped();

    assert_eq!(sim.out[0], vec![102, 103]);
    assert_eq!(sim.out[1], vec![204, 205, 206, 207]);
    assert_eq!(sim.out[2], vec![303]);
    // Speculative batch id=2 must be dropped (never consumed) after item 2 stopped + refilled.
    assert!(sim.events.contains(&LoopEvent::DropUnfinished(2)));
    assert!(sim.events.contains(&LoopEvent::Refill(true)));
  }

  #[test]
  fn drive_speculative_declined_spec_falls_back_to_fresh_on_flipped_ping() {
    let prompts = vec![vec![1, 2]];
    let mut sim = SimLoop::new(1, &prompts, vec![4], 2, 999);
    // Allow pos 1+2=3 < 4, decline spec at pos 3+2=5 >= 4.
    sim.spec_max_cols = Some(4);
    let outs = sim.outputs.clone();
    drive_speculative(&mut sim, |mut r, m| {
      r.consumed = true;
      m();
      Ok(outs.borrow_mut().remove(&r.rec.id).unwrap())
    })
    .unwrap();
    sim.drain_dropped();

    assert_eq!(sim.out[0], vec![102, 103, 104, 105]);
    assert_eq!(sim.events.iter().filter(|e| matches!(e, LoopEvent::Fresh(_))).count(), 2);
    assert!(sim.events.contains(&LoopEvent::Fresh(BatchPlan {
      steps: 2,
      max_pos: 1,
      mask: LaneMask::first_n(1),
      ping: 0,
    })));
    assert!(sim.events.contains(&LoopEvent::Fresh(BatchPlan {
      steps: 2,
      max_pos: 3,
      mask: LaneMask::first_n(1),
      ping: 1,
    })));
    // `on_wait` still runs even when `record_spec` declines.
    assert_eq!(sim.events.iter().filter(|e| matches!(e, LoopEvent::Wait)).count(), 2);
  }

  #[test]
  fn drive_speculative_rolls_back_on_max_pos_or_budget_mismatch() {
    let prompts = vec![vec![1, 2], vec![3, 4]];
    let mut sim = SimLoop::new(2, &prompts, vec![4, 4], 2, 999);
    // Simulate a lane position jump after the first accept without changing mask or stopping.
    sim.on_accept_hook = Some(Box::new(|s, _| {
      let mut st = s.sched.take(0).unwrap();
      st.pos += 1;
      s.sched.set(0, st);
    }));
    let outs = sim.outputs.clone();
    drive_speculative(&mut sim, |mut r, m| {
      r.consumed = true;
      m();
      Ok(outs.borrow_mut().remove(&r.rec.id).unwrap())
    })
    .unwrap();
    sim.drain_dropped();

    assert!(sim.events.contains(&LoopEvent::DropUnfinished(2)));
    assert_eq!(sim.events.iter().filter(|e| matches!(e, LoopEvent::Fresh(_))).count(), 2);

    // Budget mismatch: shrinking lane 0's cap after accept invalidates the spec batch's step count.
    let prompts = vec![vec![1, 2], vec![3, 4]];
    let mut sim = SimLoop::new(2, &prompts, vec![4, 4], 2, 999);
    sim.on_accept_hook = Some(Box::new(|s, _| {
      let mut st = s.sched.take(0).unwrap();
      st.limit = 3; // remaining drops from 2 to 1 while spec batch recorded steps=2
      s.sched.set(0, st);
    }));
    let outs = sim.outputs.clone();
    drive_speculative(&mut sim, |mut r, m| {
      r.consumed = true;
      m();
      Ok(outs.borrow_mut().remove(&r.rec.id).unwrap())
    })
    .unwrap();
    sim.drain_dropped();
    assert!(sim.events.contains(&LoopEvent::DropUnfinished(2)));
    assert_eq!(sim.out[0], vec![102, 103, 104]);
  }

  #[test]
  fn drive_speculative_handles_probe_window_transitions_and_errors() {
    let prompts = vec![vec![1, 2, 3], vec![4, 5]];
    let mut sim = SimLoop::new(2, &prompts, vec![2, 2], 2, 999);
    // Reserve item slot 2 for a piggybacked probe injected when lane 0 finishes.
    sim.out.push(Vec::new());
    sim.probes.push_back((2, 77, 1));
    let outs = sim.outputs.clone();
    drive_speculative(&mut sim, |mut r, m| {
      r.consumed = true;
      m();
      Ok(outs.borrow_mut().remove(&r.rec.id).unwrap())
    })
    .unwrap();
    sim.drain_dropped();
    assert_eq!(sim.out[0], vec![103, 104]);
    assert_eq!(sim.out[1], vec![202, 203]);
    assert_eq!(sim.out[2], vec![301]);

    // Error in finish propagates immediately and drops any recorded speculative batch.
    let prompts = vec![vec![1, 2]];
    let mut sim = SimLoop::new(1, &prompts, vec![4], 2, 999);
    let err = drive_speculative(&mut sim, |mut r, m| {
      r.consumed = true;
      m();
      Err::<Vec<u32>, _>("gpu boom")
    });
    assert_eq!(err, Err("gpu boom"));
    sim.drain_dropped();
    assert!(sim.events.contains(&LoopEvent::DropUnfinished(2)));
    assert!(sim.out[0].is_empty());

    // Error in refill propagates after accepting current batch and drops pending spec batch.
    let prompts = vec![vec![1, 2]];
    let mut sim = SimLoop::new(1, &prompts, vec![6], 2, 999);
    sim.fail_refill_at = Some(1);
    let outs = sim.outputs.clone();
    let err = drive_speculative(&mut sim, |mut r, m| {
      r.consumed = true;
      m();
      Ok(outs.borrow_mut().remove(&r.rec.id).unwrap())
    });
    assert_eq!(err, Err("refill failed"));
    sim.drain_dropped();
    assert_eq!(sim.out[0], vec![102, 103]);
    assert!(sim.events.contains(&LoopEvent::DropUnfinished(2)));
  }
}
