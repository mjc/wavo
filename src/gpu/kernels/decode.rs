// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Decoder attention, split-attention combine, and F16 KV cache packer interfaces and slots.

use super::{
  ATTEND_KEYS_CONST, HALF, KV_DOT_K_T, KV_V_ACC, RED128, REDUCE128, REDUCE128_SG, REDUCE256,
  REDUCE256_SG,
};
use crate::gpu::kernel::{Caps, OpSlot, SgPair, interface, kernels};

interface! {
  /// Causal GQA attention over transposed F16 K/V cache (`decode_attend`).
  pub(in crate::gpu) DecodeAttend,
  DecodeAttendParams {
    n: u32,
    dim: u32,
    scale: f32,
    cols: u32,
    group: u32,
    src: u32,
    stride: u32,
    kv_off: u32,
  },
  DecodeAttendBind {
    at_q: read f32,
    at_kv: read u32,
    at_part: read_write f32,
    at_o: read_write f32,
  },
}

interface! {
  /// Split-attention combine for `decode_attend` (`decode_combine`).
  pub(in crate::gpu) DecodeCombine,
  params: DecodeAttend,
  DecodeCombineBind {
    cb_part: read f32,
    cb_o: read_write f32,
  },
}

interface! {
  /// Packs K (transposed) and V (row-major) F32 rows into an F16 KV cache (`decode_pack`).
  pub(in crate::gpu) DecodePack,
  DecodePackParams {
    rows: u32,
    dim: u32,
    cols: u32,
    col: u32,
    src: u32,
    stride: u32,
    kv_off: u32,
  },
  DecodePackBind {
    pk_x: read f32,
    pk_y: read_write u32,
  },
}

kernels! {
  /// Decoder causal GQA attention (`decode_attend.wgsl`).
  pair DecodeAttendKernel = "decode_attend" / DecodeAttendSgKernel = "decode_attend_sg": DecodeAttend {
    body: "decode_attend.wgsl",
    uses: [ATTEND_KEYS_CONST, HALF, KV_DOT_K_T, KV_V_ACC],
    portable: [REDUCE256],
    subgroup: [REDUCE256_SG],
    wg: 256,
    axis: (),
    grid: |p| [p.n.div_ceil(256), 1, 1],
  }
  /// Decoder split-attention combine (`decode_combine.wgsl`).
  pair DecodeCombineKernel = "decode_combine" / DecodeCombineSgKernel = "decode_combine_sg": DecodeCombine {
    body: "decode_combine.wgsl",
    uses: [ATTEND_KEYS_CONST, RED128],
    portable: [REDUCE128],
    subgroup: [REDUCE128_SG],
    wg: 128,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable decoder transposed F16 K/V cache packer (`decode_pack.wgsl`).
  DecodePackKernel = "decode_pack": DecodePack {
    body: "decode_pack.wgsl",
    uses: [HALF],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| {
      if p.rows == 1 {
        [p.dim.div_ceil(256), 1, 1]
      } else {
        [p.rows.div_ceil(16), p.dim.div_ceil(16), 1]
      }
    },
  }
}

/// Shared explicit layouts and lazy pipeline caches for decoder attention/KV kernels.
pub(in crate::gpu) struct Decode {
  pub(in crate::gpu) sg: bool,
  pub(in crate::gpu) attend: SgPair<DecodeAttendKernel, DecodeAttendSgKernel>,
  pub(in crate::gpu) combine: SgPair<DecodeCombineKernel, DecodeCombineSgKernel>,
  pub(in crate::gpu) pack: OpSlot<DecodePackKernel>,
}

impl Decode {
  /// Allocates explicit layouts without compiling shaders; pipelines compile lazily on first use.
  pub(in crate::gpu) fn new(device: &wgpu::Device, sg: bool) -> Self {
    Self {
      sg,
      attend: SgPair::new(device),
      combine: SgPair::new(device),
      pack: OpSlot::new(device),
    }
  }
}
