// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Decoder attention, split-attention combine, and F16 KV cache packer interfaces and slots.
use super::{
  ATTEND_KEYS_CONST, COMBINE_WEIGHTS, HALF, KV_DOT_K_T, KV_V_ACC, REDUCE_WG, REDUCE_WG_SG,
};
use crate::gpu::kernel::{Caps, OpSlot, SgPair, bundle, kernels, section};

kernels! {
  /// Causal GQA attention over transposed F16 K/V cache (`decode_attend`).
  pair DecodeAttendKernel = "decode_attend" / DecodeAttendSgKernel = "decode_attend_sg": DecodeAttend {
    params: DecodeAttendParams {
      n: u32,
      dim: u32,
      scale: f32,
      cols: u32,
      group: u32,
      src: u32,
      stride: u32,
      kv_off: u32,
    },
    binds: DecodeAttendBind {
      at_q: read f32,
      at_kv: read u32,
      at_part: read_write f32,
      at_o: read_write f32,
    },
    body: section!("kernels/decode", "decode_attend"),
    uses: [ATTEND_KEYS_CONST, HALF, KV_DOT_K_T, KV_V_ACC],
    portable: [REDUCE_WG],
    subgroup: [REDUCE_WG_SG],
    wg: 256,
    axis: (),
    grid: |p| [p.n.div_ceil(256), 1, 1],
  }

  /// Split-attention combine for `decode_attend` (`decode_combine`).
  pair DecodeCombineKernel = "decode_combine" / DecodeCombineSgKernel = "decode_combine_sg": DecodeCombine {
    params: DecodeAttend,
    binds: DecodeCombineBind {
      cb_part: read f32,
      cb_o: read_write f32,
    },
    body: section!("kernels/decode", "decode_combine"),
    uses: [ATTEND_KEYS_CONST, COMBINE_WEIGHTS],
    portable: [REDUCE_WG],
    subgroup: [REDUCE_WG_SG],
    wg: 128,
    axis: (),
    grid: |_| [1, 1, 1],
  }

  /// Packs K (transposed) and V (row-major) F32 rows into an F16 KV cache (`decode_pack`).
  DecodePackKernel = "decode_pack": DecodePack {
    params: DecodePackParams {
      rows: u32,
      dim: u32,
      cols: u32,
      col: u32,
      src: u32,
      stride: u32,
      kv_off: u32,
    },
    binds: DecodePackBind {
      pk_x: read f32,
      pk_y: read_write u32,
    },
    body: section!("kernels/decode", "decode_pack"),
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

bundle! {
  /// Shared explicit layouts and lazy pipeline caches for decoder attention/KV kernels.
  Decode(device; sg: bool) {
    attend: SgPair<DecodeAttendKernel, DecodeAttendSgKernel>,
    combine: SgPair<DecodeCombineKernel, DecodeCombineSgKernel>,
    pack: OpSlot<DecodePackKernel>,
  }
}
