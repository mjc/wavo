// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Batched single-step Qwen3/MOSS decoder kernel interfaces, shared fragments, packed bit-fields,
//! and lazy pipeline slots.
use super::gemm::{GEMM_RED256, GEMM_SUM64, GEMM_SUM64_SG};
use super::{
  ATTEND_KEYS_CONST, COMBINE_WEIGHTS, HALF, KV_DOT_K, KV_V_ACC, LANE_PHYS, REDUCE_WG, REDUCE_WG_SG,
  ROPE,
};
use crate::gpu::kernel::{Frag, SgPair, Source, bundle, kernels, packed, section};

/// Second workgroup reduction scratch buffer for paired 256-thread reductions.
pub(super) static Q3B_RED2: Frag =
  Frag { src: Source::inline("var<workgroup> red2: array<f32, 256>;"), uses: &[] };
/// Portable max reduction over each 32-thread half of a 64-thread workgroup (uses `red`).
pub(in crate::gpu) static Q3B_MAX32: Frag =
  Frag { src: section!("kernels/qwen3_batch", "q3b_max32"), uses: &[] };
/// Portable `max32` wrapper over `max32_fallback`.
pub(super) static Q3B_MAX32_PORTABLE: Frag = Frag {
  src: Source::inline("fn max32(v: f32, lid: u32) -> f32 { return max32_fallback(v, lid); }"),
  uses: &[&Q3B_MAX32],
};
/// Subgroup max reduction over each 32-thread half of a 64-thread workgroup (uses `red`).
pub(in crate::gpu) static Q3B_MAX32_SG: Frag =
  Frag { src: section!("kernels/qwen3_batch", "q3b_max32_sg"), uses: &[&Q3B_MAX32] };
/// Portable paired 256-thread dynamic reduction (`reduce256_pair`).
pub(in crate::gpu) static Q3B_REDUCE256_PAIR: Frag = Frag {
  src: section!("kernels/qwen3_batch", "q3b_reduce256_pair"),
  uses: &[&REDUCE_WG, &Q3B_RED2],
};
/// Subgroup paired 256-thread dynamic reduction (`reduce256_pair`).
pub(in crate::gpu) static Q3B_REDUCE256_PAIR_SG: Frag = Frag {
  src: section!("kernels/qwen3_batch", "q3b_reduce256_pair_sg"),
  uses: &[&REDUCE_WG_SG, &Q3B_RED2],
};
/// Shared workgroup score buffers (`att_s`, `s1`) for paired batched attention.
pub(super) static Q3B_SCORES: Frag = Frag {
  src: Source::inline(
    "var<workgroup> att_s: array<f32, 256>;\nvar<workgroup> s1: array<f32, 256>;",
  ),
  uses: &[],
};
/// Shared Q/K RMSNorm + RoPE helper for `qkv_norm_pack_b*` (calls `sum64`).
pub(super) static Q3B_NORM_ROPE: Frag =
  Frag { src: section!("kernels/qwen3_batch", "q3b_norm_rope"), uses: &[&ROPE] };
/// Shared per-32-element Q8_0 KV quantization helper (calls `max32`).
pub(super) static Q3B_Q8_PACK: Frag =
  Frag { src: section!("kernels/qwen3_batch", "q3b_q8_pack"), uses: &[&HALF] };
/// Paired 8-wide unrolled F16 K dot product over `att_q`, `q1`, and transposed `at_kv`.
pub(super) static Q3B_KV_DOT_K_PAIR: Frag =
  Frag { src: section!("kernels/qwen3_batch", "q3b_kv_dot_k_pair"), uses: &[] };
/// Paired 4-wide unrolled F16 V accumulation over `att_s`, `s1`, and `at_kv`.
pub(super) static Q3B_KV_V_ACC_PAIR: Frag =
  Frag { src: section!("kernels/qwen3_batch", "q3b_kv_v_acc_pair"), uses: &[] };
/// F16 KV cache pack hook for `q3b_qkv_norm_pack`.
pub(super) static Q3B_QKV_PACK_F16: Frag =
  Frag { src: section!("kernels/qwen3_batch", "q3b_qkv_pack_f16"), uses: &[&HALF] };
/// Q8_0 KV cache pack hook for `q3b_qkv_norm_pack`.
pub(super) static Q3B_QKV_PACK_Q8: Frag =
  Frag { src: section!("kernels/qwen3_batch", "q3b_qkv_pack_q8"), uses: &[&Q3B_Q8_PACK] };
/// F16 KV cache loader/store hooks for `q3b_attend`.
pub(super) static Q3B_ATTEND_IO_F16: Frag = Frag {
  src: section!("kernels/qwen3_batch", "q3b_attend_io_f16"),
  uses: &[&HALF, &KV_DOT_K, &Q3B_KV_DOT_K_PAIR, &KV_V_ACC, &Q3B_KV_V_ACC_PAIR],
};
/// Q8_0 KV cache loader/store hooks for `q3b_attend`.
pub(super) static Q3B_ATTEND_IO_Q8: Frag =
  Frag { src: section!("kernels/qwen3_batch", "q3b_attend_io_q8"), uses: &[&HALF, &Q3B_SCORES] };

packed!(
  /// Packed `(rope_dim: 0..30, no_norm: 30..31, rope_first: 31..32)` for `q3b_qkv_norm_pack*`.
  pub(in crate::gpu) Q3bRopeSpec("q3b_rs") = Q3B_ROPE_SPEC {
    rope_dim: 0..30,
    no_norm: 30..31,
    rope_first: 31..32,
  }
);

packed!(
  /// Packed `(heads: 0..16, tpw: 16..32)` for `q3b_attend*` and `q3b_combine`.
  pub(in crate::gpu) Q3bHeadsTpw("q3b_ht") = Q3B_HEADS_TPW {
    heads: 0..16,
    tpw: 16..32,
  }
);

kernels! {
  /// Batched Q/K RMSNorm + RoPE + F16 KV cache pack (`q3b_qkv_norm_pack`).
  pair Q3bQkvNormPackKernel = "q3b_qkv_norm_pack" / Q3bQkvNormPackSgKernel = "q3b_qkv_norm_pack_sg": Q3bQkv {
    params: Q3bQkvParams {
      heads: u32,
      kv_heads: u32,
      hd: u32,
      eps: f32,
      cols: u32,
      stride: u32,
      lane_map: u32,
      rope: Q3bRopeSpec,
    },
    binds: Q3bQkvBind {
      qnp_x: read_write f32,
      qnp_w: read f32,
      qnp_rope: read f32,
      qnp_kv: read_write u32,
      qnp_pos: read u32,
    },
    body: section!("kernels/qwen3_batch", "q3b_qkv_norm_pack"),
    uses: [LANE_PHYS, Q3B_ROPE_SPEC, Q3B_NORM_ROPE, Q3B_QKV_PACK_F16],
    portable: [GEMM_SUM64],
    subgroup: [GEMM_SUM64_SG],
    wg: 64,
    axis: (),
    grid: |p| [p.heads + 2 * p.kv_heads, 1, 1],
  }

  /// Batched Q/K RMSNorm + RoPE + Q8_0 KV cache pack (`q3b_qkv_norm_pack_q8`).
  pair Q3bQkvNormPackQ8Kernel = "q3b_qkv_norm_pack_q8" / Q3bQkvNormPackQ8SgKernel = "q3b_qkv_norm_pack_q8_sg": Q3bQkvQ8 {
    params: Q3bQkv,
    binds: Q3bQkvQ8Bind {
      qnp_x: read_write f32,
      qnp_w: read f32,
      qnp_rope: read f32,
      qnp_kv: read_write u32,
      qnp_pos: read u32,
      qnp_sc: read_write u32,
    },
    body: section!("kernels/qwen3_batch", "q3b_qkv_norm_pack"),
    uses: [LANE_PHYS, Q3B_ROPE_SPEC, Q3B_NORM_ROPE, Q3B_QKV_PACK_Q8],
    portable: [GEMM_SUM64, Q3B_MAX32_PORTABLE],
    subgroup: [GEMM_RED256, GEMM_SUM64_SG, Q3B_MAX32_SG],
    wg: 64,
    axis: (),
    grid: |p| [p.heads + 2 * p.kv_heads, 1, 1],
  }

  /// GQA-paired batched attention over contiguous F16 KV cache (`q3b_attend`).
  pair Q3bAttendKernel = "q3b_attend" / Q3bAttendSgKernel = "q3b_attend_sg": Q3bAttend {
    params: Q3bAttendParams {
      max_n: u32,
      hd: u32,
      scale: f32,
      cols: u32,
      group: u32,
      stride: u32,
      lane_map: u32,
      heads_tpw: Q3bHeadsTpw,
    },
    binds: Q3bAttendBind {
      at_q: read f32,
      at_kv: read u32,
      at_part: read_write f32,
      at_o: read_write f32,
      at_pos: read u32,
    },
    body: section!("kernels/qwen3_batch", "q3b_attend"),
    uses: [LANE_PHYS, Q3B_HEADS_TPW, ATTEND_KEYS_CONST, Q3B_SCORES, Q3B_ATTEND_IO_F16],
    portable: [Q3B_REDUCE256_PAIR],
    subgroup: [Q3B_REDUCE256_PAIR_SG],
    wg: 256,
    axis: (),
    grid: |p| [p.max_n.div_ceil(p.heads_tpw.tpw().max(1) * 256), 1, 1],
  }

  /// GQA-paired batched attention over per-32-element Q8_0 KV cache (`q3b_attend_q8`).
  pair Q3bAttendQ8Kernel = "q3b_attend_q8" / Q3bAttendQ8SgKernel = "q3b_attend_q8_sg": Q3bAttendQ8 {
    params: Q3bAttend,
    binds: Q3bAttendQ8Bind {
      at_q: read f32,
      at_kv: read u32,
      at_part: read_write f32,
      at_o: read_write f32,
      at_pos: read u32,
      at_sc: read u32,
    },
    body: section!("kernels/qwen3_batch", "q3b_attend"),
    uses: [LANE_PHYS, Q3B_HEADS_TPW, ATTEND_KEYS_CONST, Q3B_ATTEND_IO_Q8],
    portable: [Q3B_REDUCE256_PAIR],
    subgroup: [Q3B_REDUCE256_PAIR_SG],
    wg: 256,
    axis: (),
    grid: |p| [p.max_n.div_ceil(p.heads_tpw.tpw().max(1) * 256), 1, 1],
  }

  /// Split-attention combine for `q3b_attend` and `q3b_attend_q8` (`q3b_combine`).
  pair Q3bCombineKernel = "q3b_combine" / Q3bCombineSgKernel = "q3b_combine_sg": Q3bCombine {
    params: Q3bAttend,
    binds: Q3bCombineBind {
      cb_part: read f32,
      cb_o: read_write f32,
    },
    body: section!("kernels/qwen3_batch", "q3b_combine"),
    uses: [Q3B_HEADS_TPW, ATTEND_KEYS_CONST, COMBINE_WEIGHTS],
    portable: [REDUCE_WG],
    subgroup: [REDUCE_WG_SG],
    wg: 128,
    axis: (),
    grid: |_| [1, 1, 1],
  }

  /// Quantizes F32 K/V rows into per-32-element Q8_0 KV cache (`q3b_pack_q8_at`).
  pair Q3bPackQ8AtKernel = "q3b_pack_q8_at" / Q3bPackQ8AtSgKernel = "q3b_pack_q8_at_sg": Q3bPackQ8 {
    params: Q3bPackQ8Params {
      rows: u32,
      kv_heads: u32,
      hd: u32,
      cols: u32,
      pos: u32,
      src_off: u32,
      stride: u32,
      lane: u32,
    },
    binds: Q3bPackQ8Bind {
      pq8_x: read f32,
      pq8_kv: read_write u32,
      pq8_sc: read_write u32,
    },
    body: section!("kernels/qwen3_batch", "q3b_pack_q8_at"),
    uses: [GEMM_RED256, Q3B_Q8_PACK],
    portable: [Q3B_MAX32_PORTABLE],
    subgroup: [Q3B_MAX32_SG],
    wg: 64,
    axis: (),
    grid: |p| [p.rows, 2 * p.kv_heads * (p.hd / 32).div_ceil(2), 1],
  }
}

bundle! {
  /// Shared explicit layouts and lazy pipeline caches for batched Qwen3/MOSS kernels.
  Qwen3Batch(device; sg: bool) {
    qkv_norm_pack: SgPair<Q3bQkvNormPackKernel, Q3bQkvNormPackSgKernel>,
    qkv_norm_pack_q8: SgPair<Q3bQkvNormPackQ8Kernel, Q3bQkvNormPackQ8SgKernel>,
    attend: SgPair<Q3bAttendKernel, Q3bAttendSgKernel>,
    attend_q8: SgPair<Q3bAttendQ8Kernel, Q3bAttendQ8SgKernel>,
    combine: SgPair<Q3bCombineKernel, Q3bCombineSgKernel>,
    pack_q8_at: SgPair<Q3bPackQ8AtKernel, Q3bPackQ8AtSgKernel>,
  }
}
