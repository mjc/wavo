// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Declarative GPU weight-format table shared across upload packing and validation.

use super::GemmWeight;
use crate::gguf::{
  Type, q4_0_packed, q4_1_packed, q4k_dm_bytes, q4k_packed, q5_1_packed, q5_packed, q5k_codes,
  q5k_scales, q6k_packed, q6k_scales,
};

/// Device data bytes of the largest packed block, for callers' staging arrays.
pub(super) const MAX_DATA_BYTES: usize = 256;

/// Device scale/metadata bytes of the largest packed block, for callers' staging arrays.
pub(super) const MAX_SCALE_BYTES: usize = 64;

/// Unpacks one file block into its device data and scale/metadata bytes.
pub(super) type PackBlock = fn(&[u8], &mut [u8], &mut [u8]);

/// Physical file-block and device-buffer layout for one packed quantized weight format.
#[derive(Clone, Copy, Debug)]
pub(super) struct FormatSpec {
  pub ty: Type,
  pub gemm: GemmWeight,
  /// Weights per block in the GGUF file.
  pub elems: usize,
  /// Bytes per block in the GGUF file.
  pub file_bytes: usize,
  /// Bytes per block written into the device quantized-code buffer.
  pub data_bytes: usize,
  /// Bytes per block written into the device scale/metadata buffer.
  pub scale_bytes: usize,
  /// Writes one file block into the device data and scale/metadata buffers.
  pub pack: PackBlock,
}

fn pack_q4_0(blk: &[u8], data: &mut [u8], scale: &mut [u8]) {
  let q: &[u8; 18] = blk.try_into().unwrap();
  data.copy_from_slice(&q4_0_packed(q));
  scale.copy_from_slice(&q[..2]);
}

fn pack_q4_1(blk: &[u8], data: &mut [u8], scale: &mut [u8]) {
  let q: &[u8; 20] = blk.try_into().unwrap();
  data.copy_from_slice(&q4_1_packed(q));
  scale.copy_from_slice(&q[..4]);
}

fn pack_q5_0(blk: &[u8], data: &mut [u8], scale: &mut [u8]) {
  let q: &[u8; 22] = blk.try_into().unwrap();
  data.copy_from_slice(&q5_packed(q));
  scale.copy_from_slice(&q[..2]);
}

fn pack_q5_1(blk: &[u8], data: &mut [u8], scale: &mut [u8]) {
  let q: &[u8; 24] = blk.try_into().unwrap();
  data.copy_from_slice(&q5_1_packed(q));
  scale.copy_from_slice(&q[..4]);
}

fn pack_q4_k(blk: &[u8], data: &mut [u8], scale: &mut [u8]) {
  let q: &[u8; 144] = blk.try_into().unwrap();
  data.copy_from_slice(&q4k_packed(q));
  scale.copy_from_slice(&q4k_dm_bytes(q));
}

fn pack_q5_k(blk: &[u8], data: &mut [u8], scale: &mut [u8]) {
  let q: &[u8; 176] = blk.try_into().unwrap();
  data.copy_from_slice(&q5k_codes(q));
  scale.copy_from_slice(&q5k_scales(q));
}

fn pack_q6_k(blk: &[u8], data: &mut [u8], scale: &mut [u8]) {
  let q: &[u8; 210] = blk.try_into().unwrap();
  data.copy_from_slice(&q6k_packed(q));
  scale.copy_from_slice(&q6k_scales(q));
}

const Q4_0: FormatSpec = FormatSpec {
  ty: Type::Q4_0,
  gemm: GemmWeight::Q4_0,
  elems: 32,
  file_bytes: 18,
  data_bytes: 16,
  scale_bytes: 2,
  pack: pack_q4_0,
};

const Q4_1: FormatSpec = FormatSpec {
  ty: Type::Q4_1,
  gemm: GemmWeight::Q4_1,
  elems: 32,
  file_bytes: 20,
  data_bytes: 16,
  scale_bytes: 4,
  pack: pack_q4_1,
};

const Q5_0: FormatSpec = FormatSpec {
  ty: Type::Q5_0,
  gemm: GemmWeight::Q5_0,
  elems: 32,
  file_bytes: 22,
  data_bytes: 24,
  scale_bytes: 2,
  pack: pack_q5_0,
};

const Q5_1: FormatSpec = FormatSpec {
  ty: Type::Q5_1,
  gemm: GemmWeight::Q5_1,
  elems: 32,
  file_bytes: 24,
  data_bytes: 24,
  scale_bytes: 4,
  pack: pack_q5_1,
};

const Q4_K: FormatSpec = FormatSpec {
  ty: Type::Q4_K,
  gemm: GemmWeight::Q4_K,
  elems: 256,
  file_bytes: 144,
  data_bytes: 128,
  scale_bytes: 64,
  pack: pack_q4_k,
};

const Q5_K: FormatSpec = FormatSpec {
  ty: Type::Q5_K,
  gemm: GemmWeight::Q5_K,
  elems: 256,
  file_bytes: 176,
  data_bytes: 256,
  scale_bytes: 20,
  pack: pack_q5_k,
};

const Q6_K: FormatSpec = FormatSpec {
  ty: Type::Q6_K,
  gemm: GemmWeight::Q6_K,
  elems: 256,
  file_bytes: 210,
  data_bytes: 256,
  scale_bytes: 20,
  pack: pack_q6_k,
};

/// Checked device layouts for all packed block/super-block formats uploaded by `Gpu`.
#[cfg(test)]
pub(super) const PACKED_FORMATS: [FormatSpec; 7] = [Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K];

/// Layout description for a packed weight format, `None` for the formats stored as they are.
pub(super) const fn packed_spec(ty: Type) -> Option<FormatSpec> {
  match ty {
    Type::Q4_0 => Some(Q4_0),
    Type::Q4_1 => Some(Q4_1),
    Type::Q5_0 => Some(Q5_0),
    Type::Q5_1 => Some(Q5_1),
    Type::Q4_K => Some(Q4_K),
    Type::Q5_K => Some(Q5_K),
    Type::Q6_K => Some(Q6_K),
    Type::F32 | Type::F16 | Type::BF16 | Type::Q8_0 => None,
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn packed_formats_cover_every_packed_type_with_distinct_wtypes() {
    for (i, w) in GemmWeight::ALL.iter().enumerate() {
      assert_eq!(*w as usize, i, "GemmWeight::ALL out of order at {w:?}");
    }
    let mut seen = [false; super::super::WEIGHT_TYPES];
    for spec in PACKED_FORMATS {
      let got = packed_spec(spec.ty).expect("packed format spec");
      assert_eq!(
        (got.ty, got.gemm, got.elems, got.file_bytes, got.data_bytes, got.scale_bytes),
        (spec.ty, spec.gemm, spec.elems, spec.file_bytes, spec.data_bytes, spec.scale_bytes)
      );
      assert!(spec.elems.is_multiple_of(32));
      assert!(spec.file_bytes > 0 && spec.data_bytes > 0 && spec.scale_bytes > 0);
      assert!(!seen[spec.gemm as usize], "duplicate GemmWeight {:?}", spec.gemm);
      seen[spec.gemm as usize] = true;
    }
    assert_eq!(PACKED_FORMATS.iter().map(|s| s.data_bytes).max(), Some(MAX_DATA_BYTES));
    assert_eq!(PACKED_FORMATS.iter().map(|s| s.scale_bytes).max(), Some(MAX_SCALE_BYTES));
    assert!(packed_spec(Type::F32).is_none());
    assert!(packed_spec(Type::F16).is_none());
    assert!(packed_spec(Type::Q8_0).is_none());
    assert!(packed_spec(Type::BF16).is_none());
  }
}
