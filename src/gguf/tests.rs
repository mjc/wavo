// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use half::f16;

use super::*;

/// A GGUF file in memory, for tests: metadata, then tensors whose data is zeros, or the bytes
/// given.
#[derive(Default)]
pub(crate) struct Builder {
  meta: Vec<u8>,
  keys: u64,
  tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)>,
}

impl Builder {
  fn key(&mut self, key: &str, ty: u32) -> &mut Vec<u8> {
    self.keys += 1;
    string(&mut self.meta, key);
    self.meta.extend(ty.to_le_bytes());
    &mut self.meta
  }

  pub(crate) fn str(mut self, key: &str, v: &str) -> Self {
    string(self.key(key, 8), v);
    self
  }

  pub(crate) fn u32(mut self, key: &str, v: u32) -> Self {
    self.key(key, 4).extend(v.to_le_bytes());
    self
  }

  pub(crate) fn u64(mut self, key: &str, v: u64) -> Self {
    self.key(key, 10).extend(v.to_le_bytes());
    self
  }

  pub(crate) fn f32(mut self, key: &str, v: f32) -> Self {
    self.key(key, 6).extend(v.to_le_bytes());
    self
  }

  pub(crate) fn bool(mut self, key: &str, v: bool) -> Self {
    self.key(key, 7).push(v as u8);
    self
  }

  pub(crate) fn strs(mut self, key: &str, v: &[&str]) -> Self {
    let out = self.key(key, 9);
    out.extend(8u32.to_le_bytes());
    out.extend((v.len() as u64).to_le_bytes());
    v.iter().for_each(|s| string(out, s));
    self
  }

  pub(crate) fn u32s(mut self, key: &str, v: &[u32]) -> Self {
    let out = self.key(key, 9);
    out.extend(4u32.to_le_bytes());
    out.extend((v.len() as u64).to_le_bytes());
    v.iter().for_each(|x| out.extend(x.to_le_bytes()));
    self
  }

  pub(crate) fn i32s(mut self, key: &str, v: &[i32]) -> Self {
    let out = self.key(key, 9);
    out.extend(5u32.to_le_bytes());
    out.extend((v.len() as u64).to_le_bytes());
    v.iter().for_each(|x| out.extend(x.to_le_bytes()));
    self
  }

  /// An F32 tensor of zeros.
  pub(crate) fn tensor(self, name: &str, dims: &[usize]) -> Self {
    let bytes = vec![0; dims.iter().product::<usize>() * 4];
    self.raw(name, dims, 0, bytes)
  }

  /// A tensor of ggml type `ty` and its bytes.
  pub(crate) fn raw(mut self, name: &str, dims: &[usize], ty: u32, data: Vec<u8>) -> Self {
    self.tensors.push((name.into(), dims.to_vec(), ty, data));
    self
  }

  pub(crate) fn build(self) -> Vec<u8> {
    let mut f = b"GGUF".to_vec();
    f.extend(3u32.to_le_bytes());
    f.extend((self.tensors.len() as u64).to_le_bytes());
    f.extend(self.keys.to_le_bytes());
    f.extend(&self.meta);
    let mut offset = 0;
    for (name, dims, ty, data) in &self.tensors {
      string(&mut f, name);
      f.extend((dims.len() as u32).to_le_bytes());
      dims.iter().for_each(|d| f.extend((*d as u64).to_le_bytes()));
      f.extend(ty.to_le_bytes());
      f.extend((offset as u64).to_le_bytes());
      offset += data.len().next_multiple_of(32);
    }
    for (_, _, _, data) in &self.tensors {
      f.resize(f.len().next_multiple_of(32), 0);
      f.extend(data);
    }
    f
  }
}

fn string(out: &mut Vec<u8>, s: &str) {
  out.extend((s.len() as u64).to_le_bytes());
  out.extend(s.as_bytes());
}

/// A file with a u32, a string array, a bool, a negative i32, an i32 array and an f32, and an
/// F32 + a Q8_0 tensor.
fn sample() -> Vec<u8> {
  let mut q = f16::from_f32(0.5).to_le_bytes().to_vec();
  q.extend((0..32).map(|i| (i as i8 - 16) as u8));
  let w = [1.5f32, -2.0].iter().flat_map(|x| x.to_le_bytes()).collect();
  let mut f = Builder::default().u32("a.n", 7).strs("a.tokens", &["▁x", "y"]).bool("a.flag", true);
  f.key("a.left", 5).extend((-1i32).to_le_bytes());
  f.i32s("a.durations", &[0, 2, -4])
    .f32("a.alpha", 0.97)
    .raw("w", &[2, 1], 0, w)
    .raw("q", &[32], 8, q)
    .build()
}

/// The `Gguf` of a whole file `f`.
pub(crate) fn parse(f: Vec<u8>) -> Result<Gguf> {
  let len = f.len() as u64;
  let p = super::parse(&f, len).map_err(Parse::into_error)?;
  Ok(Gguf::new(None, f, p))
}

/// The error of parsing `f` whole.
fn error(f: &[u8]) -> String {
  match super::parse(f, f.len() as u64) {
    Err(Parse::Bad(e)) => e.to_string(),
    Err(Parse::Short(n)) => panic!("short at {n} of a whole file"),
    Ok(_) => panic!("parsed"),
  }
}

/// The offset of the end of the metadata in `sample()`, where the tensor infos start.
fn infos(f: &[u8]) -> usize {
  f.windows(9).position(|w| w == b"\x01\0\0\0\0\0\0\0w").unwrap()
}

#[test]
fn reads_metadata_and_tensors() {
  let g = parse(sample()).unwrap();
  assert_eq!(g.get::<u32>("a.n").unwrap(), 7);
  assert_eq!(g.get::<i32>("a.n").unwrap(), 7);
  assert!(g.get::<u32>("missing").is_err());
  assert!(g.get::<&str>("a.n").is_err());
  assert_eq!(g.array::<&str>("a.tokens").unwrap(), ["▁x", "y"]);
  assert!(g.get::<bool>("a.flag").unwrap());
  assert_eq!(g.optional::<bool>("a.flag").unwrap(), Some(true));
  assert_eq!(g.optional::<bool>("missing").unwrap(), None);
  assert!(g.optional::<&str>("a.flag").is_err());
  assert_eq!(g.get::<i32>("a.left").unwrap(), -1);
  assert!(g.get::<u32>("a.left").is_err());
  assert_eq!(g.array::<i32>("a.durations").unwrap(), [0, 2, -4]);
  assert!(g.array::<u32>("a.durations").is_err());
  assert_eq!(g.optional_array::<i32>("a.durations").unwrap(), [0, 2, -4]);
  assert!(g.optional_array::<i32>("missing").unwrap().is_empty());
  assert!(g.optional_array::<u32>("a.durations").is_err());
  assert_eq!(g.get::<f32>("a.alpha").unwrap(), 0.97);

  assert_eq!(g.tensor("w", &[2, 1]).unwrap().to_f32().unwrap(), [1.5, -2.0]);
  assert!(g.tensor("w", &[1, 2]).is_err());

  let q = g.tensor("q", &[32]).unwrap();
  assert_eq!(q.ty, Type::Q8_0);
  let expected: Vec<f32> = (0..32).map(|i| (i - 16) as f32 * 0.5).collect();
  assert_eq!(q.to_f32().unwrap(), expected);

  let mut pieces = Vec::new();
  q.read(16, |offset, piece| pieces.push((offset, piece.len()))).unwrap();
  assert_eq!(pieces, [(0, 16), (16, 16), (32, 2)]);
}

/// A u64 metadata value is an i64: `i64::MAX` reads, one more is an error, not a negative.
#[test]
fn u64_metadata_past_i64_max() {
  let g = parse(Builder::default().u64("a.max", i64::MAX as u64).build()).unwrap();
  assert!(matches!(g.value("a.max").unwrap().1, Value::Int(v) if v == i64::MAX));

  let g = parse(Builder::default().u64("a.over", i64::MAX as u64 + 1).build()).unwrap();
  let e = g.value("a.over").err().unwrap().to_string();
  assert!(e.contains("past i64::MAX"), "{e}");
}

/// One descriptor serves parallel readers: each thread reads its tensor's exact bytes, past
/// the header read, by position.
#[test]
fn concurrent_positioned_reads() {
  const N: usize = 8;
  const BYTES: usize = 200_000;
  let data = |i: usize| -> Vec<u8> { (0..BYTES).map(|j| (i * 37 + j * 13) as u8).collect() };
  let mut f = Builder::default();
  fn check<T: Send + Sync>() {}
  for i in 0..N {
    f = f.raw(&format!("t{i}"), &[BYTES / 4], 0, data(i));
  }
  let path = std::env::temp_dir().join(format!("wavo-{}-concurrent.gguf", std::process::id()));
  std::fs::write(&path, f.build()).unwrap();
  let g = std::sync::Arc::new(Gguf::open(&path).unwrap());

  check::<Gguf>();
  // The last tensor is past the header read, so its reads use the file.
  assert!(g.data + g.tensors["t7"].offset >= g.head.len());

  let threads: Vec<_> = (0..N)
    .map(|i| {
      let g = g.clone();
      std::thread::spawn(move || {
        let mut got = Vec::new();
        let t = g.tensor(&format!("t{i}"), &[BYTES / 4]).unwrap();
        t.read(4096, |_, piece| got.extend_from_slice(piece)).unwrap();
        assert_eq!(got, data(i), "tensor {i}");
      })
    })
    .collect();
  for t in threads {
    t.join().unwrap();
  }
  drop(g);
  std::fs::remove_file(&path).unwrap();
}

/// One Q5_0 block: f16 scale, high bits of `codes`, then the low nibbles. `codes` are 0..31.
fn q5_block(codes: [u8; 32], scale: f32) -> [u8; 22] {
  let mut qh = 0u32;
  let mut qs = [0u8; 16];
  for j in 0..16 {
    qs[j] = (codes[j] & 0x0f) | (codes[j + 16] << 4);
    qh |= ((codes[j] >> 4) as u32) << j;
    qh |= ((codes[j + 16] >> 4) as u32) << (j + 16);
  }
  let mut block = [0u8; 22];
  block[0..2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
  block[2..6].copy_from_slice(&qh.to_le_bytes());
  block[6..22].copy_from_slice(&qs);
  block
}

/// The shader's group load: four codes at `group`, from the 24-byte pack.
fn q5_group(packed: &[u8; 24], group: usize) -> [u8; 4] {
  let bit = group * 20;
  let byte = bit >> 3;
  let i = byte >> 2;
  let s = (byte & 3) * 8;
  let mut word = u32::from_le_bytes(packed[i * 4..][..4].try_into().unwrap());
  if s != 0 {
    let hi = u32::from_le_bytes(packed[(i + 1) * 4..][..4].try_into().unwrap());
    word = (word >> s) | (hi << (32 - s));
  }
  word >>= bit & 7;
  [
    (word & 31) as u8,
    ((word >> 5) & 31) as u8,
    ((word >> 10) & 31) as u8,
    ((word >> 15) & 31) as u8,
  ]
}

#[test]
fn bf16_reads_as_the_high_half_of_f32() {
  let bits: [u16; 4] = [0x3f80, 0xc000, 0x0000, 0x4049];
  let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
  let g = Gguf::with_tensors(&[("b", &[4], Type::BF16, &bytes)]);
  let t = g.tensor("b", &[4]).unwrap();
  assert_eq!(t.ty, Type::BF16);
  let got = t.to_f32().unwrap();
  let want: Vec<f32> = bits.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
  assert_eq!(got, want);
  assert_eq!(got[0], 1.0);
  assert_eq!(got[1], -2.0);
}

#[test]
fn q5_0_round_trips() {
  let codes = std::array::from_fn(|i| i as u8);
  let block = q5_block(codes, 0.5);
  let g = Gguf::with_tensors(&[("q", &[32], Type::Q5_0, &block)]);
  let expected: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.5).collect();
  assert_eq!(g.tensor("q", &[32]).unwrap().to_f32().unwrap(), expected);

  // −16..15 is an exact grid: the scale is 1 and the codes are 0..31.
  let grid: Vec<f32> = (0i32..32).map(|i| (i - 16) as f32).collect();
  assert_eq!(quantize_q5_0(&grid), q5_block(codes, 1.0));
  let mut off_grid = grid.clone();
  off_grid[1] = 2.7;
  let q = quantize_q5_0(&off_grid);
  let g = Gguf::with_tensors(&[("o", &[32], Type::Q5_0, &q)]);
  assert_eq!(g.tensor("o", &[32]).unwrap().to_f32().unwrap()[1], 3.0);

  let packed = q5_packed(&block);
  for group in 0..8 {
    assert_eq!(&q5_group(&packed, group), &codes[group * 4..group * 4 + 4]);
  }

  let zeros = quantize_q5_0(&[0.0; 32]);
  let z: &[u8; 22] = zeros.as_slice().try_into().unwrap();
  assert_eq!(q5_codes(z), [16; 32]);
  assert_eq!(f16::from_le_bytes([zeros[0], zeros[1]]).to_f32(), 0.0);
  let g = Gguf::with_tensors(&[("z", &[32], Type::Q5_0, &zeros)]);
  assert_eq!(g.tensor("z", &[32]).unwrap().to_f32().unwrap(), vec![0.0; 32]);

  // The first of two equal magnitudes wins, so the scale is negative and −8 clips to −7.5.
  let mut tied = [0.0; 32];
  tied[0] = 8.0;
  tied[1] = -8.0;
  let q = quantize_q5_0(&tied);
  let g = Gguf::with_tensors(&[("t", &[32], Type::Q5_0, &q)]);
  let got = g.tensor("t", &[32]).unwrap().to_f32().unwrap();
  assert_eq!(got[0], 8.0);
  assert_eq!(got[1], -7.5);
}

#[test]
fn q5_0_second_half_high_bits() {
  let codes: [u8; 32] = std::array::from_fn(|i| ((i * 7) % 32) as u8);
  let block = q5_block(codes, 0.5);
  let g = Gguf::with_tensors(&[("q", &[32], Type::Q5_0, &block)]);
  let expected: Vec<f32> = codes.iter().map(|&c| (c as f32 - 16.0) * 0.5).collect();
  assert_eq!(g.tensor("q", &[32]).unwrap().to_f32().unwrap(), expected);
}

/// One Q4_0 block: f16 scale, then weight `j` in the low nibble and `j + 16` in the high one.
fn q4_0_block(codes: [u8; 32], scale: f32) -> [u8; 18] {
  let mut block = [0u8; 18];
  block[0..2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
  for j in 0..16 {
    block[2 + j] = (codes[j] & 0x0f) | (codes[j + 16] << 4);
  }
  block
}

/// One Q4_1 block: f16 scale, f16 minimum, then the same nibbles.
fn q4_1_block(codes: [u8; 32], scale: f32, min: f32) -> [u8; 20] {
  let mut block = [0u8; 20];
  block[0..2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
  block[2..4].copy_from_slice(&f16::from_f32(min).to_le_bytes());
  for j in 0..16 {
    block[4 + j] = (codes[j] & 0x0f) | (codes[j + 16] << 4);
  }
  block
}

/// One Q5_1 block: f16 scale, f16 minimum, high bits, then the low nibbles.
fn q5_1_block(codes: [u8; 32], scale: f32, min: f32) -> [u8; 24] {
  let mut qh = 0u32;
  let mut qs = [0u8; 16];
  for j in 0..16 {
    qs[j] = (codes[j] & 0x0f) | (codes[j + 16] << 4);
    qh |= ((codes[j] >> 4) as u32) << j;
    qh |= ((codes[j + 16] >> 4) as u32) << (j + 16);
  }
  let mut block = [0u8; 24];
  block[0..2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
  block[2..4].copy_from_slice(&f16::from_f32(min).to_le_bytes());
  block[4..8].copy_from_slice(&qh.to_le_bytes());
  block[8..24].copy_from_slice(&qs);
  block
}

/// The shader's Q4 group load: four codes at `group`, from the 16-byte pack.
fn q4_group(packed: &[u8; 16], group: usize) -> [u8; 4] {
  let local = group * 4;
  let word = u32::from_le_bytes(packed[local / 8 * 4..][..4].try_into().unwrap());
  let bits = (word >> ((local % 8) * 4)) & 0xffff;
  [(bits & 15) as u8, ((bits >> 4) & 15) as u8, ((bits >> 8) & 15) as u8, ((bits >> 12) & 15) as u8]
}

#[test]
fn q4_0_round_trips() {
  let codes = std::array::from_fn(|i| (i % 16) as u8);
  let block = q4_0_block(codes, 0.5);
  let g = Gguf::with_tensors(&[("q", &[32], Type::Q4_0, &block)]);
  let expected: Vec<f32> = (0..32).map(|i| ((i % 16) as f32 - 8.0) * 0.5).collect();
  assert_eq!(g.tensor("q", &[32]).unwrap().to_f32().unwrap(), expected);
  let distinct: [u8; 32] = std::array::from_fn(|i| if i < 16 { i as u8 } else { (31 - i) as u8 });
  let distinct_block = q4_0_block(distinct, 0.5);
  let g = Gguf::with_tensors(&[("q", &[32], Type::Q4_0, &distinct_block)]);
  let expected: Vec<f32> = distinct.iter().map(|&c| (c as f32 - 8.0) * 0.5).collect();
  assert_eq!(g.tensor("q", &[32]).unwrap().to_f32().unwrap(), expected);

  // −8..7 twice is an exact grid: the scale is 1 and each half is codes 0..15.
  let grid: Vec<f32> = (0..32).map(|i| (i % 16) as f32 - 8.0).collect();
  assert_eq!(quantize_q4_0(&grid), q4_0_block(codes, 1.0));
  let packed = q4_0_packed(quantize_q4_0(&grid).as_slice().try_into().unwrap());
  for group in 0..8 {
    assert_eq!(&q4_group(&packed, group), &codes[group * 4..group * 4 + 4]);
  }

  let zeros = quantize_q4_0(&[0.0; 32]);
  let z: &[u8; 18] = zeros.as_slice().try_into().unwrap();
  assert_eq!(q4_codes(z[2..].try_into().unwrap()), [8; 32]);
  assert_eq!(f16::from_le_bytes([zeros[0], zeros[1]]).to_f32(), 0.0);
  let g = Gguf::with_tensors(&[("z", &[32], Type::Q4_0, &zeros)]);
  assert_eq!(g.tensor("z", &[32]).unwrap().to_f32().unwrap(), vec![0.0; 32]);

  // The first of two equal magnitudes wins, so the scale is negative and −8 clips to −7.
  let mut tied = [0.0; 32];
  tied[0] = 8.0;
  tied[1] = -8.0;
  let got = Gguf::with_tensors(&[("t", &[32], Type::Q4_0, &quantize_q4_0(&tied))])
    .tensor("t", &[32])
    .unwrap()
    .to_f32()
    .unwrap();
  assert_eq!(got[0], 8.0);
  assert_eq!(got[1], -7.0);
}

#[test]
fn q4_1_round_trips() {
  let codes = std::array::from_fn(|i| (i % 16) as u8);
  let block = q4_1_block(codes, 1.0, -1.0);
  let g = Gguf::with_tensors(&[("q", &[32], Type::Q4_1, &block)]);
  let expected: Vec<f32> = (0..32).map(|i| (i % 16) as f32 - 1.0).collect();
  assert_eq!(g.tensor("q", &[32]).unwrap().to_f32().unwrap(), expected);
  let distinct: [u8; 32] = std::array::from_fn(|i| if i < 16 { i as u8 } else { (31 - i) as u8 });
  let distinct_block = q4_1_block(distinct, 0.5, -2.0);
  let g = Gguf::with_tensors(&[("q", &[32], Type::Q4_1, &distinct_block)]);
  let expected: Vec<f32> = distinct.iter().map(|&c| c as f32 * 0.5 - 2.0).collect();
  assert_eq!(g.tensor("q", &[32]).unwrap().to_f32().unwrap(), expected);

  let grid: Vec<f32> = (0..32).map(|i| (i % 16) as f32 - 1.0).collect();
  assert_eq!(quantize_q4_1(&grid), block);
  let packed = q4_1_packed(quantize_q4_1(&grid).as_slice().try_into().unwrap());
  for group in 0..8 {
    assert_eq!(&q4_group(&packed, group), &codes[group * 4..group * 4 + 4]);
  }

  // A constant block stores that value as the minimum and a zero scale.
  let flat = quantize_q4_1(&[2.5; 32]);
  let g = Gguf::with_tensors(&[("f", &[32], Type::Q4_1, &flat)]);
  assert_eq!(g.tensor("f", &[32]).unwrap().to_f32().unwrap(), vec![2.5; 32]);
}

#[test]
fn q5_1_round_trips() {
  let codes = std::array::from_fn(|i| i as u8);
  let block = q5_1_block(codes, 0.5, -2.0);
  let g = Gguf::with_tensors(&[("q", &[32], Type::Q5_1, &block)]);
  let expected: Vec<f32> = (0..32).map(|i| i as f32 * 0.5 - 2.0).collect();
  assert_eq!(g.tensor("q", &[32]).unwrap().to_f32().unwrap(), expected);

  // 0..31 is an exact grid at scale 1 and minimum 0. −2 + 0.5·code is the other exact grid.
  let grid: Vec<f32> = (0..32).map(|i| i as f32).collect();
  assert_eq!(quantize_q5_1(&grid), q5_1_block(codes, 1.0, 0.0));
  let shifted: Vec<f32> = (0..32).map(|i| i as f32 * 0.5 - 2.0).collect();
  assert_eq!(quantize_q5_1(&shifted), block);
  let packed = q5_1_packed(block.as_slice().try_into().unwrap());
  for group in 0..8 {
    assert_eq!(&q5_group(&packed, group), &codes[group * 4..group * 4 + 4]);
  }

  let flat = quantize_q5_1(&[2.5; 32]);
  let g = Gguf::with_tensors(&[("f", &[32], Type::Q5_1, &flat)]);
  assert_eq!(g.tensor("f", &[32]).unwrap().to_f32().unwrap(), vec![2.5; 32]);
}

/// Two Q8_0 rows on the exact −16..15 grid become Q5_0. A one-dimensional Q8_0 block stays,
/// because its row length is 1, and an F32 tensor is copied. `general.file_type` 7 becomes 8.
#[test]
fn write_q5_0_repacks_rows() {
  let grid: [i8; 32] = std::array::from_fn(|i| i as i8 - 16);
  let mut q8 = [0u8; 34];
  q8[..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
  for (i, v) in grid.iter().enumerate() {
    q8[2 + i] = *v as u8;
  }
  let weights = q8.repeat(2);
  let floats = [1.5f32, -2.0];
  let mut data = Vec::new();
  let place = |data: &mut Vec<u8>| {
    let at = data.len().next_multiple_of(32);
    data.resize(at, 0);
    at as u64
  };
  let w_at = place(&mut data);
  data.extend(&weights);
  let kept_at = place(&mut data);
  data.extend(q8);
  let bias_at = place(&mut data);
  data.extend(floats.iter().flat_map(|v| v.to_le_bytes()));

  let mut f = b"GGUF".to_vec();
  f.extend(3u32.to_le_bytes());
  f.extend(3u64.to_le_bytes());
  f.extend(1u64.to_le_bytes());
  string(&mut f, "general.file_type");
  f.extend(4u32.to_le_bytes());
  f.extend(7u32.to_le_bytes());
  let info = |f: &mut Vec<u8>, name: &str, dims: &[u64], ty: u32, at: u64| {
    string(f, name);
    f.extend((dims.len() as u32).to_le_bytes());
    for d in dims {
      f.extend(d.to_le_bytes());
    }
    f.extend(ty.to_le_bytes());
    f.extend(at.to_le_bytes());
  };
  info(&mut f, "w", &[32, 2], 8, w_at);
  info(&mut f, "kept", &[32], 8, kept_at);
  info(&mut f, "bias", &[2], 0, bias_at);
  f.resize(f.len().next_multiple_of(32), 0);
  f.extend(data);

  let dir = std::env::temp_dir();
  let src = dir.join(format!("wavo-q5-src-{}", std::process::id()));
  let dst = dir.join(format!("wavo-q5-dst-{}", std::process::id()));
  std::fs::write(&src, &f).unwrap();
  let wrote = write_q5_0(&src, &dst).unwrap();
  let g = Gguf::open(&dst).unwrap();
  assert_eq!((wrote.converted, wrote.elements), (1, 64));
  assert_eq!(wrote.src_bytes, std::fs::metadata(&src).unwrap().len());
  assert_eq!(wrote.dst_bytes, std::fs::metadata(&dst).unwrap().len());
  assert!(wrote.dst_bytes < wrote.src_bytes);
  assert_eq!(g.get::<u32>("general.file_type").unwrap(), 8);
  let expected: Vec<f32> = grid.iter().map(|&v| v as f32).cycle().take(64).collect();
  assert_eq!(g.tensor("w", &[32, 2]).unwrap().ty, Type::Q5_0);
  assert_eq!(g.tensor("w", &[32, 2]).unwrap().to_f32().unwrap(), expected);
  assert_eq!(g.tensor("kept", &[32]).unwrap().ty, Type::Q8_0);
  assert_eq!(g.tensor("kept", &[32]).unwrap().to_f32().unwrap(), &expected[..32]);
  assert_eq!(g.tensor("bias", &[2]).unwrap().to_f32().unwrap(), floats);
  drop(g);
  std::fs::remove_file(src).unwrap();
  std::fs::remove_file(dst).unwrap();
}

/// Eight Q8_0 rows on the −16..15 grid become one Q4_K block. A tensor named in `q5` stays
/// Q5_0, a 64-weight tensor is too short for Q4_K and stays Q5_0, a one-dimensional block is
/// copied, and an F32 tensor is copied. `general.file_type` 7 becomes 15 for that mix and 14
/// when every converted tensor is Q4_K.
#[test]
fn write_q4_k_repacks_blocks() {
  let grid: [i8; 32] = std::array::from_fn(|i| i as i8 - 16);
  let mut q8 = [0u8; 34];
  q8[..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
  for (i, v) in grid.iter().enumerate() {
    q8[2 + i] = *v as u8;
  }
  let weights = q8.repeat(8);
  let tail = q8.repeat(2);
  let floats = [1.5f32, -2.0];
  let values = |n: usize| grid.iter().map(|&v| v as f32).cycle().take(n).collect::<Vec<_>>();
  let dequant = |ty: Type, dims: &[usize], bytes: &[u8]| {
    Gguf::with_tensors(&[("t", dims, ty, bytes)]).tensor("t", dims).unwrap().to_f32().unwrap()
  };
  let q4 = dequant(Type::Q4_K, &[32, 8], &quantize_q4_k(&values(256)));
  let q5_wide = dequant(Type::Q5_0, &[32, 8], &quantize_q5_0(&values(256)));
  let q5_tail = dequant(Type::Q5_0, &[32, 2], &quantize_q5_0(&values(64)));

  let build = |parts: &[(&str, &[u64], u32, &[u8])]| {
    let mut data = Vec::new();
    let mut placed = Vec::new();
    for (name, dims, ty, bytes) in parts {
      let at = data.len().next_multiple_of(32);
      data.resize(at, 0);
      placed.push((*name, *dims, *ty, at as u64));
      data.extend(*bytes);
    }
    let mut f = b"GGUF".to_vec();
    f.extend(3u32.to_le_bytes());
    f.extend((parts.len() as u64).to_le_bytes());
    f.extend(1u64.to_le_bytes());
    string(&mut f, "general.file_type");
    f.extend(4u32.to_le_bytes());
    f.extend(7u32.to_le_bytes());
    for (name, dims, ty, at) in placed {
      string(&mut f, name);
      f.extend((dims.len() as u32).to_le_bytes());
      for d in dims {
        f.extend(d.to_le_bytes());
      }
      f.extend(ty.to_le_bytes());
      f.extend(at.to_le_bytes());
    }
    f.resize(f.len().next_multiple_of(32), 0);
    f.extend(data);
    f
  };
  let open = |bytes: &[u8], tag: &str, q5: fn(&str) -> bool| {
    let dir = std::env::temp_dir();
    let src = dir.join(format!("wavo-q4-src-{tag}-{}", std::process::id()));
    let dst = dir.join(format!("wavo-q4-dst-{tag}-{}", std::process::id()));
    std::fs::write(&src, bytes).unwrap();
    let wrote = write_q4_k(&src, &dst, q5).unwrap();
    let g = Gguf::open(&dst).unwrap();
    assert_eq!(wrote.src_bytes, std::fs::metadata(&src).unwrap().len());
    assert_eq!(wrote.dst_bytes, std::fs::metadata(&dst).unwrap().len());
    assert!(wrote.dst_bytes < wrote.src_bytes);
    (wrote, g, src, dst)
  };

  let mixed = build(&[
    ("narrow", &[32, 8], 8, &weights),
    ("wide", &[32, 8], 8, &weights),
    ("tail", &[32, 2], 8, &tail),
    ("kept", &[32], 8, &q8),
    ("bias", &[2], 0, &floats.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()),
  ]);
  let (wrote, g, src, dst) = open(&mixed, "mix", |name| name == "wide");
  assert_eq!((wrote.q4, wrote.q4_elements), (1, 256));
  assert_eq!((wrote.q5, wrote.q5_elements), (2, 256 + 64));
  assert_eq!(g.get::<u32>("general.file_type").unwrap(), 15);
  assert_eq!(g.tensor("narrow", &[32, 8]).unwrap().ty, Type::Q4_K);
  assert_eq!(g.tensor("narrow", &[32, 8]).unwrap().to_f32().unwrap(), q4);
  assert_eq!(g.tensor("wide", &[32, 8]).unwrap().ty, Type::Q5_0);
  assert_eq!(g.tensor("wide", &[32, 8]).unwrap().to_f32().unwrap(), q5_wide);
  assert_eq!(g.tensor("tail", &[32, 2]).unwrap().ty, Type::Q5_0);
  assert_eq!(g.tensor("tail", &[32, 2]).unwrap().to_f32().unwrap(), q5_tail);
  assert_eq!(g.tensor("kept", &[32]).unwrap().ty, Type::Q8_0);
  assert_eq!(g.tensor("kept", &[32]).unwrap().to_f32().unwrap(), values(32));
  assert_eq!(g.tensor("bias", &[2]).unwrap().to_f32().unwrap(), floats);

  let only = build(&[("narrow", &[32, 8], 8, &weights)]);
  let (wrote, g, only_src, only_dst) = open(&only, "q4", |_| false);
  assert_eq!((wrote.q4, wrote.q5), (1, 0));
  assert_eq!(g.get::<u32>("general.file_type").unwrap(), 14);
  assert_eq!(g.tensor("narrow", &[32, 8]).unwrap().ty, Type::Q4_K);
  drop(g);
  for p in [src, dst, only_src, only_dst] {
    std::fs::remove_file(p).unwrap();
  }
}

#[test]
fn q4_k_round_trips() {
  let scale = [1u8, 2, 3, 4, 5, 6, 7, 8];
  let min = [0u8, 1, 0, 1, 0, 1, 0, 1];
  let codes = std::array::from_fn(|i| (i % 16) as u8);
  let mut block = [0u8; 144];
  block[..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
  block[2..4].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
  block[4..16].copy_from_slice(&pack_scales_k4(&scale, &min));
  block[16..].copy_from_slice(&pack_qs_k4(&codes));
  for j in 0..8 {
    assert_eq!(scale_min_k4(block[4..16].try_into().unwrap(), j), (scale[j], min[j]));
  }
  let scales = q4k_scales(&block);
  assert_eq!(&scales[4..12], &scale);
  assert_eq!(&scales[12..20], &min);
  let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
  let min_d = f16::from_le_bytes([block[2], block[3]]).to_f32();
  for (j, (dj, mj)) in q4k_group_dm(&block).into_iter().enumerate() {
    assert_eq!((dj, mj), (d * scale[j] as f32, min_d * min[j] as f32));
  }
  assert_eq!(q4k_dm_bytes(&block)[0..4], (d * scale[0] as f32).to_le_bytes());
  let packed = q4k_packed(&block);
  for group in 0..64 {
    let local = group * 4;
    let word = u32::from_le_bytes(packed[local / 8 * 4..][..4].try_into().unwrap());
    let bits = (word >> ((local % 8) * 4)) & 0xffff;
    let got = [
      (bits & 15) as u8,
      ((bits >> 4) & 15) as u8,
      ((bits >> 8) & 15) as u8,
      ((bits >> 12) & 15) as u8,
    ];
    assert_eq!(got, codes[local..local + 4]);
  }
  let g = Gguf::with_tensors(&[("q", &[256], Type::Q4_K, &block)]);
  let expected: Vec<f32> = (0..256)
    .map(|i| 0.5 * scale[i / 32] as f32 * codes[i] as f32 - 0.25 * min[i / 32] as f32)
    .collect();
  assert_eq!(g.tensor("q", &[256]).unwrap().to_f32().unwrap(), expected);

  let zeros = quantize_q4_k(&[0.0; 256]);
  assert_eq!(zeros, vec![0u8; 144]);
  let g = Gguf::with_tensors(&[("z", &[256], Type::Q4_K, &zeros)]);
  assert_eq!(g.tensor("z", &[256]).unwrap().to_f32().unwrap(), vec![0.0; 256]);
}

/// A hand-built Q6_K block: 6-bit codes minus 32, times an i8 scale, times the f16 superblock
/// scale. The GPU pack stores those signed codes in weight order.
#[test]
fn q6_k_round_trips() {
  let codes: [i8; 256] = std::array::from_fn(|i| ((i * 3) % 64) as i8 - 32);
  let scales: [i8; 16] = std::array::from_fn(|i| (i as i8) * 3 - 20);
  let mut block = [0u8; 210];
  for ip in 0..2 {
    for il in 0..32 {
      let at = 128 * ip + il;
      let c = |i: usize| (codes[i] as i16 + 32) as u8;
      let (c0, c32, c64, c96) = (c(at), c(at + 32), c(at + 64), c(at + 96));
      block[64 * ip + il] = (c0 & 0x0f) | ((c64 & 0x0f) << 4);
      block[64 * ip + 32 + il] = (c32 & 0x0f) | ((c96 & 0x0f) << 4);
      block[128 + 32 * ip + il] =
        (c0 >> 4) | ((c32 >> 4) << 2) | ((c64 >> 4) << 4) | ((c96 >> 4) << 6);
    }
  }
  for (i, s) in scales.iter().enumerate() {
    block[192 + i] = *s as u8;
  }
  block[208..210].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());

  assert_eq!(q6k_codes(&block), codes);
  let packed = q6k_packed(&block);
  assert_eq!(packed, codes.map(|c| c as u8));
  let rec = q6k_scales(&block);
  assert_eq!(&rec[..2], &f16::from_f32(0.5).to_le_bytes());
  assert_eq!(&rec[2..18], &scales.map(|s| s as u8));
  assert_eq!(&rec[18..], &[0, 0]);

  let g = Gguf::with_tensors(&[("q", &[256], Type::Q6_K, &block)]);
  let d = f16::from_f32(0.5).to_f32();
  let expected: Vec<f32> = (0..256).map(|i| d * scales[i / 16] as f32 * codes[i] as f32).collect();
  assert_eq!(g.tensor("q", &[256]).unwrap().to_f32().unwrap(), expected);
}

/// A hand-built Q5_K block: codes 0..31, a 6-bit scale and minimum per 32 weights, and the f16
/// superblock scale and minimum. The low nibble of each pair of groups is the first 32 weights
/// and the high nibble the next 32. Bit `g` of `qh[l]` is the fifth bit of lane `l` in group `g`.
#[test]
fn q5_k_round_trips() {
  let codes: [u8; 256] = std::array::from_fn(|i| ((i * 3) % 32) as u8);
  let scale = [1u8, 2, 3, 4, 21, 22, 45, 63];
  let min = [0u8, 1, 5, 7, 17, 33, 40, 62];
  let block = q5k_block(0.5, 0.25, &scale, &min, &codes);

  assert_eq!(q5k_codes(&block), codes);
  let rec = q5k_scales(&block);
  let d = f16::from_f32(0.5);
  let dmin = f16::from_f32(0.25);
  assert_eq!(&rec[..2], &d.to_le_bytes());
  assert_eq!(&rec[2..4], &dmin.to_le_bytes());
  assert_eq!(&rec[4..12], &scale);
  assert_eq!(&rec[12..20], &min);

  let g = Gguf::with_tensors(&[("q", &[256], Type::Q5_K, &block)]);
  let (d, dmin) = (d.to_f32(), dmin.to_f32());
  let expected: Vec<f32> = (0..256)
    .map(|i| d * scale[i / 32] as f32 * codes[i] as f32 - dmin * min[i / 32] as f32)
    .collect();
  assert_eq!(g.tensor("q", &[256]).unwrap().to_f32().unwrap(), expected);
}

/// A diagonal inverse leaves every weight where it was, so the bytes match round-to-nearest.
#[test]
fn q4_k_gptq_identity_matches_round_to_nearest() {
  let row = 64;
  let w: Vec<f32> = (0..256).map(|i| ((i * 3) % 19) as f32 - 9.0).collect();
  let mut hinv = vec![0.0; row * row];
  for i in 0..row {
    hinv[i * row + i] = 1.0;
  }
  assert_eq!(quantize_q4_k_gptq(&w, row, &hinv), quantize_q4_k(&w));
}

/// With a single 32-column group per row, off-diagonal `hinv` entries still compensate later
/// columns inside the group instead of degrading to round-to-nearest.
#[test]
fn q4_k_gptq_compensates_within_group() {
  let row = 32;
  let w: Vec<f32> = (0..256).map(|i| ((i * 3) % 19) as f32 * 0.37 - 3.3).collect();
  let mut hinv = vec![0.0; row * row];
  for i in 0..row {
    hinv[i * row + i] = 1.0;
  }
  hinv[1..row].fill(0.5);
  assert_ne!(quantize_q4_k_gptq(&w, row, &hinv), quantize_q4_k(&w));
}

/// A non-uniform channel weight changes the packed block. The 6-bit snap can still raise the
/// error of one column, so this checks the bytes, not a single-column score.
#[test]
fn q4_k_weighted_differs_from_round_to_nearest() {
  let row = 32;
  let w: Vec<f32> =
    (0..256).map(|i| if i % row == 0 { 7.0 } else { ((i % 15) as f32 - 7.0) * 0.1 }).collect();
  let mut channel_w = vec![0.01; row];
  channel_w[0] = 100.0;
  let weighted = quantize_q4_k_weighted(&w, row, &channel_w);
  assert_eq!(weighted.len(), 144);
  assert_ne!(weighted, quantize_q4_k(&w));
}

/// Every prefix of a file is an error on its own, and asks for more of the file while the header
/// goes on; past the header, the tensors' data is missing.
#[test]
fn rejects_truncated_files() {
  let f = sample();
  let (mut end, mut needs) = (None, Vec::new());
  for n in 0..f.len() {
    assert!(super::parse(&f[..n], n as u64).is_err(), "{n} bytes");
    match super::parse(&f[..n], f.len() as u64) {
      Err(Parse::Short(need)) => {
        assert!(end.is_none() && need > n, "{n}: {need}");
        needs.push(need);
      }
      Ok(_) => _ = end.get_or_insert(n),
      Err(Parse::Bad(e)) => panic!("{n}: {e}"),
    }
  }
  let end = end.unwrap();
  assert!(needs.iter().all(|&need| need <= end) && end <= super::parse(&f, 1 << 20).unwrap().data);
  let short = error(&f[..f.len() - 1]);
  assert_eq!(short, "invalid model: tensor q runs past the end of the file");
}

/// No byte of a corrupted header panics or reads past the file.
#[test]
fn survives_any_corrupted_byte() {
  let f = sample();
  for i in 0..super::parse(&f, f.len() as u64).unwrap().data {
    for x in [0x01, 0x80, 0xff] {
      let mut bad = f.clone();
      bad[i] ^= x;
      if let Ok(g) = parse(bad) {
        for key in g.meta.keys() {
          let _ = (g.value(key).is_ok(), g.array::<&str>(key).is_ok(), g.array::<i32>(key).is_ok());
        }
        for (name, t) in &g.tensors {
          if let Ok(t) = g.tensor(name, &t.dims.clone()) {
            t.to_f32().unwrap();
          }
        }
      }
    }
  }
}

#[test]
fn rejects_corrupt_counts_and_lengths() {
  let f = sample();
  let set = |at: usize, v: u64| {
    let mut f = f.clone();
    f[at..at + 8].copy_from_slice(&v.to_le_bytes());
    error(&f)
  };
  assert!(set(16, u64::MAX).contains("more than"), "keys");
  assert!(set(8, 1 << 40).contains("more than"), "tensors");
  // The first key's length, and the first array's count (`a.tokens` after `a.n`'s 19 bytes).
  assert!(set(24, u64::MAX).contains("runs past the end"), "{}", set(24, u64::MAX));
  let count = 24 + 19 + 8 + 8 + 4 + 4;
  assert_eq!(f[count], 2);
  assert!(set(count, u64::MAX).contains("strings runs past"), "{}", set(count, u64::MAX));
  let count = f.windows(11).position(|w| w == b"a.durations").unwrap() + 11 + 4 + 4;
  assert!(set(count, u64::MAX / 2).contains("runs past the end"));
  assert!(set(count, 1 << 62).contains("runs past the end"));

  // `w`'s dims, its offset, and the type of `q`.
  let w = infos(&f);
  assert!(set(w + 9 + 4, u64::MAX).contains("corrupt tensor info"), "{}", set(w + 13, u64::MAX));
  assert!(set(w + 9 + 4, 1 << 40).contains("runs past the end"));
  assert!(set(w + 9 + 4 + 16 + 4, 7).contains("not a multiple of the alignment"));
  assert!(set(w + 9 + 4 + 16 + 4, 1 << 20).contains("runs past the end"));
  let mut n_dims = f.clone();
  n_dims[w + 9] = 5;
  assert!(error(&n_dims).contains("5 dimensions"));
}

#[test]
fn rejects_corrupt_structure() {
  let tensor = |b: Builder| b.raw("w", &[32], 0, vec![0; 128]);
  let mut nested = Builder::default();
  let out = nested.key("a", 9);
  out.extend(9u32.to_le_bytes());
  out.extend(1u64.to_le_bytes());
  assert_eq!(error(&nested.build()), "invalid model: arrays of arrays are not supported");
  let mut unknown = Builder::default();
  unknown.key("a", 13).push(0);
  assert_eq!(error(&unknown.build()), "invalid model: unknown GGUF value type 13");
  let twice = Builder::default().u32("a", 1).u32("a", 2).build();
  assert_eq!(error(&twice), "invalid model: metadata key a twice");
  let twice = tensor(tensor(Builder::default())).build();
  assert_eq!(error(&twice), "invalid model: tensor w twice");
  for align in [0, 3, 1 << 20] {
    let f = tensor(Builder::default().u32("general.alignment", align)).build();
    assert!(error(&f).contains("not a power of two"), "{align}");
  }
  // Q8_0 rows of whole 32-weight blocks only.
  let q8 = Builder::default().raw("q", &[33], 8, vec![0; 64]).build();
  assert!(error(&q8).contains("corrupt tensor info"), "{}", error(&q8));
  let dims = Builder::default().raw("w", &[1 << 32, 1 << 32, 1 << 32], 0, Vec::new()).build();
  assert!(error(&dims).contains("corrupt tensor info"));
  // Q8_0 bytes past `usize`: n / 32 · 34 wraps to 16 unchecked.
  let q8 = Builder::default().raw("q", &[17361641481138401536], 8, Vec::new()).build();
  assert!(error(&q8).contains("corrupt tensor info"), "{}", error(&q8));
  // A tensor without dims, or with an empty one, which loaders would index or divide by.
  for dims in [&[][..], &[0], &[32, 0]] {
    let f = Builder::default().raw("w", dims, 0, Vec::new()).build();
    assert_eq!(error(&f), format!("invalid model: tensor w: shape {dims:?}"));
  }
  let mut version = sample();
  version[4] = 2;
  assert_eq!(error(&version), "invalid model: unsupported GGUF version 2");
  assert_eq!(error(b"GGUG\x03\0\0\0"), "invalid model: not a GGUF file");
}

/// A header of more than `MAX_HEADER` fails before it is read; a type wavo doesn't read fails
/// only when its tensor is.
#[test]
fn limits_and_other_types() {
  let mut f = Builder::default().str("a", "").build();
  let at = 24 + 8 + 1 + 4;
  f[at..at + 8].copy_from_slice(&(100u64 << 20).to_le_bytes());
  match super::parse(&f, 1 << 30) {
    Err(Parse::Bad(e)) => assert!(e.to_string().contains("over 64 MiB"), "{e}"),
    _ => panic!("parsed"),
  }

  let f = Builder::default().raw("k", &[256], 10, vec![0; 84]).tensor("w", &[2]).build();
  let g = parse(f).unwrap();
  let e = g.tensor("k", &[256]).err().unwrap().to_string();
  assert_eq!(
    e,
    "invalid model: tensor k is Q2_K: wavo reads F32, F16, BF16, Q8_0, Q5_0, Q4_0, Q4_1, Q5_1, Q4_K, Q5_K and Q6_K"
  );
  assert!(g.tensor("w", &[2]).is_ok());
}

/// A header of 3 MiB and a tensor of 2 floats, after the architecture.
fn long() -> Vec<u8> {
  let long = "x".repeat(3 << 20);
  let f = Builder::default().str("general.architecture", "gigaam").str("a", &long).raw(
    "w",
    &[2],
    0,
    [1.5f32, -2.0].iter().flat_map(|x| x.to_le_bytes()).collect(),
  );
  f.build()
}

/// `open` reads past its first MiB when the header is longer, and rejects empty or truncated
/// files cleanly without looping.
#[test]
fn long_headers() {
  let path = std::env::temp_dir().join(format!("wavo-{}-long.gguf", std::process::id()));
  std::fs::write(&path, long()).unwrap();
  let g = Gguf::open(&path).unwrap();
  assert_eq!(g.get::<&str>("a").unwrap().len(), 3 << 20);
  assert_eq!(g.tensor("w", &[2]).unwrap().to_f32().unwrap(), [1.5, -2.0]);
  #[cfg(feature = "hub")]
  assert_eq!(g.without_data().tensor("w", &[2]).unwrap().to_f32().unwrap(), [0.0, 0.0]);

  for bytes in [&[][..], &b"GGUF\x03\0\0\0"[..]] {
    std::fs::write(&path, bytes).unwrap();
    assert!(Gguf::open(&path).is_err());
  }
  // `without_data` took `g` above when the hub feature is on, closing its file already.
  #[cfg(not(feature = "hub"))]
  drop(g);
  std::fs::remove_file(&path).unwrap();
}

/// `peek` finds a key in a part of a header, and a header alone reads its tensors as zeros.
#[cfg(feature = "hub")]
#[test]
fn headers_alone() {
  let f = long();
  let len = f.len() as u64;
  assert_eq!(peek(&f[..200], len, "general.architecture").as_deref(), Some("gigaam"));
  assert_eq!(peek(&f[..200], len, "a"), None);
  let mut n = FIRST;
  let g = loop {
    match Gguf::from_head(&f[..n], len) {
      Ok(g) => break g,
      Err(Parse::Short(need)) => (need > n).then(|| n = need).unwrap(),
      Err(Parse::Bad(e)) => panic!("{e}"),
    }
  };
  let w = g.tensor("w", &[2]).unwrap();
  assert!(!w.has_data());
  assert_eq!(w.to_f32().unwrap(), [0.0, 0.0]);
  let mut called = false;
  w.read(8, |_, _| called = true).unwrap();
  assert!(!called);
}
