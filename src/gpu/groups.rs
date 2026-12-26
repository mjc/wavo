// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Bind-group cache keyed by layout and buffer handles.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};

use wgpu::BindGroup;

use super::Buffer;

/// Passes the precomputed `FxHasher` `u64` straight into `HashMap` without `RandomState`
/// (`SipHasher13`) re-hashing it on every dispatch.
#[derive(Default)]
struct IdentityHasher(u64);

impl Hasher for IdentityHasher {
  #[inline]
  fn finish(&self) -> u64 {
    self.0
  }

  #[inline]
  fn write(&mut self, bytes: &[u8]) {
    let mut h = FxHasher(self.0);
    h.write(bytes);
    self.0 = h.finish();
  }

  #[inline]
  fn write_u64(&mut self, i: u64) {
    self.0 = i;
  }
}

/// Minimal non-cryptographic hasher for internal `BindGroup` lookups (avoids `SipHasher13`
/// overhead on every dispatch; collisions are still resolved by full key + buffer comparison).
#[derive(Default)]
struct FxHasher(u64);

impl FxHasher {
  const K: u64 = 0x517c_c1b7_2722_0a95;

  #[inline]
  fn word(&mut self, w: u64) {
    self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(Self::K);
  }
}

impl Hasher for FxHasher {
  #[inline]
  fn finish(&self) -> u64 {
    self.0
  }

  #[inline]
  fn write(&mut self, mut bytes: &[u8]) {
    while bytes.len() >= 8 {
      let (head, rest) = bytes.split_at(8);
      self.word(u64::from_ne_bytes(head.try_into().expect("8 bytes")));
      bytes = rest;
    }
    if bytes.len() >= 4 {
      let (head, rest) = bytes.split_at(4);
      self.word(u32::from_ne_bytes(head.try_into().expect("4 bytes")) as u64);
      bytes = rest;
    }
    if bytes.len() >= 2 {
      let (head, rest) = bytes.split_at(2);
      self.word(u16::from_ne_bytes(head.try_into().expect("2 bytes")) as u64);
      bytes = rest;
    }
    if let Some(&b) = bytes.first() {
      self.word(b as u64);
    }
  }

  #[inline]
  fn write_u8(&mut self, i: u8) {
    self.word(i as u64);
  }

  #[inline]
  fn write_u64(&mut self, i: u64) {
    self.word(i);
  }

  #[inline]
  fn write_usize(&mut self, i: usize) {
    self.word(i as u64);
  }
}

/// Buffers of one cached bind group, the common case of at most `INLINE_BUFFERS` inline and the
/// rest spilled, so a cache hit allocates nothing and follows one pointer.
const INLINE_BUFFERS: usize = 8;

struct GroupBuffers {
  inline: [Option<Buffer>; INLINE_BUFFERS],
  spill: Vec<Buffer>,
}

impl GroupBuffers {
  fn new(buffers: &[&Buffer]) -> Self {
    let mut inline = [const { None }; INLINE_BUFFERS];
    let mut spill = Vec::new();
    for (i, &b) in buffers.iter().enumerate() {
      match inline.get_mut(i) {
        Some(slot) => *slot = Some(b.clone()),
        None => spill.push(b.clone()),
      }
    }
    Self { inline, spill }
  }

  fn iter(&self) -> impl Iterator<Item = &Buffer> {
    self.inline.iter().flatten().chain(&self.spill)
  }
}

/// One cached bind group and the shared layout it was made for.
struct GroupEntry {
  layout: wgpu::BindGroupLayout,
  buffers: GroupBuffers,
  bind_group: BindGroup,
}

impl GroupEntry {
  fn matches(&self, layout: &wgpu::BindGroupLayout, buffers: &[&Buffer]) -> bool {
    &self.layout == layout && self.buffers.iter().eq(buffers.iter().copied())
  }
}

/// A hash bucket: its first entry inline, later ones (a hash collision) in `more`.
struct GroupBucket {
  head: GroupEntry,
  more: Vec<GroupEntry>,
}

/// Cached `BindGroup`s keyed by `(shared_bind_group_layout, buffer handles)` with a
/// zero-allocation hash lookup on cache hits. Reused across `AHEAD` steps, `M8/M4/M2` transitions,
/// waves, and `Pass::mark`.
#[derive(Default)]
pub struct Groups {
  map: HashMap<u64, GroupBucket, BuildHasherDefault<IdentityHasher>>,
  entries: usize,
}

impl Groups {
  pub fn new() -> Self {
    Self::default()
  }

  pub fn clear(&mut self) {
    self.map.clear();
    self.entries = 0;
  }

  #[inline]
  fn hash_key(layout: &wgpu::BindGroupLayout, buffers: &[&Buffer]) -> u64 {
    let mut h = FxHasher::default();
    layout.hash(&mut h);
    h.write_usize(buffers.len());
    for b in buffers {
      b.hash(&mut h);
    }
    h.finish()
  }

  pub(super) fn get(
    &self,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&Buffer],
  ) -> Option<&BindGroup> {
    let hash = Self::hash_key(layout, buffers);
    let bucket = self.map.get(&hash)?;
    if bucket.head.matches(layout, buffers) {
      return Some(&bucket.head.bind_group);
    }
    bucket.more.iter().find(|e| e.matches(layout, buffers)).map(|e| &e.bind_group)
  }

  pub(super) fn insert(
    &mut self,
    layout: wgpu::BindGroupLayout,
    buffers: &[&Buffer],
    bg: BindGroup,
  ) -> &BindGroup {
    use std::collections::hash_map::Entry;
    if self.entries >= 2048 {
      self.clear();
    }
    let hash = Self::hash_key(&layout, buffers);
    self.entries += 1;
    let entry = GroupEntry { layout, buffers: GroupBuffers::new(buffers), bind_group: bg };
    match self.map.entry(hash) {
      Entry::Occupied(slot) => slot.into_mut().more.push(entry),
      Entry::Vacant(slot) => {
        slot.insert(GroupBucket { head: entry, more: Vec::new() });
      }
    }
    let bucket = self.map.get(&hash).expect("just inserted");
    bucket.more.last().map_or(&bucket.head.bind_group, |e| &e.bind_group)
  }
}
