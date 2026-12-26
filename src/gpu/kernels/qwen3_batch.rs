// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Batched single-step Qwen3/MOSS decoder kernel interfaces, shared fragments, packed bit-fields,
//! and lazy pipeline slots.

use super::gemm::{GEMM_RED256, GEMM_SUM64, GEMM_SUM64_SG};
use super::{
  ATTEND_KEYS_CONST, HALF, KV_DOT_K_T, KV_V_ACC, LANE_PHYS, RED128, REDUCE128, REDUCE128_SG,
  REDUCE256, REDUCE256_SG, ROPE,
};
use crate::gpu::kernel::{Frag, SgPair, interface, kernels, packed};

/// Second workgroup reduction scratch buffer for paired 256-thread reductions.
pub(super) static Q3B_RED2: Frag = Frag { src: "var<workgroup> red2: array<f32, 256>;", uses: &[] };
/// Portable max reduction over each 32-thread half of a 64-thread workgroup (uses `red`).
pub(super) static Q3B_MAX32: Frag = Frag { src: include_str!("q3b_max32.wgsl"), uses: &[] };
/// Subgroup max reduction over each 32-thread half of a 64-thread workgroup (uses `red`).
pub(super) static Q3B_MAX32_SG: Frag = Frag { src: include_str!("q3b_max32_sg.wgsl"), uses: &[] };
/// Portable paired 256-thread dynamic reduction (`reduce256_pair`).
pub(super) static Q3B_REDUCE256_PAIR: Frag =
  Frag { src: include_str!("q3b_reduce256_pair.wgsl"), uses: &[&REDUCE256, &Q3B_RED2] };
/// Subgroup paired 256-thread dynamic reduction (`reduce256_pair`).
pub(super) static Q3B_REDUCE256_PAIR_SG: Frag =
  Frag { src: include_str!("q3b_reduce256_pair_sg.wgsl"), uses: &[&REDUCE256_SG, &Q3B_RED2] };
/// Shared workgroup score buffers (`att_s`, `s1`) for paired batched attention.
pub(super) static Q3B_SCORES: Frag = Frag {
  src: "var<workgroup> att_s: array<f32, 256>;\nvar<workgroup> s1: array<f32, 256>;",
  uses: &[],
};
/// Shared Q/K RMSNorm + RoPE helper for `qkv_norm_pack_b*` (calls `sum64`).
pub(super) static Q3B_NORM_ROPE: Frag =
  Frag { src: include_str!("q3b_norm_rope.wgsl"), uses: &[&ROPE] };
/// Shared per-32-element Q8_0 KV quantization helper (calls `max32`).
pub(super) static Q3B_Q8_PACK: Frag =
  Frag { src: include_str!("q3b_q8_pack.wgsl"), uses: &[&HALF] };
/// Paired 8-wide unrolled F16 K dot product over `att_q`, `q1`, and transposed `at_kv`.
pub(super) static Q3B_KV_DOT_K_PAIR: Frag =
  Frag { src: include_str!("q3b_kv_dot_k_pair.wgsl"), uses: &[] };
/// Paired 4-wide unrolled F16 V accumulation over `att_s`, `s1`, and `at_kv`.
pub(super) static Q3B_KV_V_ACC_PAIR: Frag =
  Frag { src: include_str!("q3b_kv_v_acc_pair.wgsl"), uses: &[] };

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

interface! {
  /// Batched Q/K RMSNorm + RoPE + F16 KV cache pack (`q3b_qkv_norm_pack`).
  pub(in crate::gpu) Q3bQkv,
  Q3bQkvParams {
    heads: u32,
    kv_heads: u32,
    hd: u32,
    eps: f32,
    cols: u32,
    stride: u32,
    lane_map: u32,
    rope: Q3bRopeSpec,
  },
  Q3bQkvBind {
    qnp_x: read_write f32,
    qnp_w: read f32,
    qnp_rope: read f32,
    qnp_kv: read_write u32,
    qnp_pos: read u32,
  },
}

interface! {
  /// Batched Q/K RMSNorm + RoPE + Q8_0 KV cache pack (`q3b_qkv_norm_pack_q8`).
  pub(in crate::gpu) Q3bQkvQ8,
  params: Q3bQkv,
  Q3bQkvQ8Bind {
    qnp_x: read_write f32,
    qnp_w: read f32,
    qnp_rope: read f32,
    qnp_kv: read_write u32,
    qnp_pos: read u32,
    qnp_sc: read_write u32,
  },
}

interface! {
  /// GQA-paired batched attention over contiguous F16 KV cache (`q3b_attend`).
  pub(in crate::gpu) Q3bAttend,
  Q3bAttendParams {
    max_n: u32,
    hd: u32,
    scale: f32,
    cols: u32,
    group: u32,
    stride: u32,
    lane_map: u32,
    heads_tpw: Q3bHeadsTpw,
  },
  Q3bAttendBind {
    at_q: read f32,
    at_kv: read u32,
    at_part: read_write f32,
    at_o: read_write f32,
    at_pos: read u32,
  },
}

interface! {
  /// GQA-paired batched attention over per-32-element Q8_0 KV cache (`q3b_attend_q8`).
  pub(in crate::gpu) Q3bAttendQ8,
  params: Q3bAttend,
  Q3bAttendQ8Bind {
    at_q: read f32,
    at_kv: read u32,
    at_part: read_write f32,
    at_o: read_write f32,
    at_pos: read u32,
    at_sc: read u32,
  },
}

interface! {
  /// Split-attention combine for `q3b_attend` and `q3b_attend_q8` (`q3b_combine`).
  pub(in crate::gpu) Q3bCombine,
  params: Q3bAttend,
  Q3bCombineBind {
    cb_part: read f32,
    cb_o: read_write f32,
  },
}

interface! {
  /// Quantizes F32 K/V rows into per-32-element Q8_0 KV cache (`q3b_pack_q8_at`).
  pub(in crate::gpu) Q3bPackQ8,
  Q3bPackQ8Params {
    rows: u32,
    kv_heads: u32,
    hd: u32,
    cols: u32,
    pos: u32,
    src_off: u32,
    stride: u32,
    lane: u32,
  },
  Q3bPackQ8Bind {
    pq8_x: read f32,
    pq8_kv: read_write u32,
    pq8_sc: read_write u32,
  },
}

kernels! {
  /// Batched Qwen3/MOSS Q/K norm, RoPE, and F16 KV pack (`q3b_qkv_norm_pack.wgsl`).
  pair Q3bQkvNormPackKernel = "q3b_qkv_norm_pack" / Q3bQkvNormPackSgKernel = "q3b_qkv_norm_pack_sg": Q3bQkv {
    body: "q3b_qkv_norm_pack.wgsl",
    uses: [LANE_PHYS, Q3B_ROPE_SPEC, HALF, Q3B_NORM_ROPE],
    portable: [GEMM_SUM64],
    subgroup: [GEMM_SUM64_SG],
    wg: 64,
    axis: (),
    grid: |p| [p.heads + 2 * p.kv_heads, 1, 1],
  }
  /// Batched Qwen3/MOSS Q/K norm, RoPE, and Q8_0 KV pack (`q3b_qkv_norm_pack_q8.wgsl`).
  pair Q3bQkvNormPackQ8Kernel = "q3b_qkv_norm_pack_q8" / Q3bQkvNormPackQ8SgKernel = "q3b_qkv_norm_pack_q8_sg": Q3bQkvQ8 {
    body: "q3b_qkv_norm_pack_q8.wgsl",
    uses: [LANE_PHYS, Q3B_ROPE_SPEC, Q3B_NORM_ROPE, Q3B_Q8_PACK],
    portable: [GEMM_SUM64, Q3B_MAX32],
    subgroup: [GEMM_RED256, GEMM_SUM64_SG, Q3B_MAX32_SG],
    wg: 64,
    axis: (),
    grid: |p| [p.heads + 2 * p.kv_heads, 1, 1],
  }
  /// Batched Qwen3/MOSS F16 GQA-paired attention (`q3b_attend.wgsl`).
  pair Q3bAttendKernel = "q3b_attend" / Q3bAttendSgKernel = "q3b_attend_sg": Q3bAttend {
    body: "q3b_attend.wgsl",
    uses: [
      LANE_PHYS,
      Q3B_HEADS_TPW,
      ATTEND_KEYS_CONST,
      HALF,
      Q3B_SCORES,
      KV_DOT_K_T,
      Q3B_KV_DOT_K_PAIR,
      KV_V_ACC,
      Q3B_KV_V_ACC_PAIR,
    ],
    portable: [Q3B_REDUCE256_PAIR],
    subgroup: [Q3B_REDUCE256_PAIR_SG],
    wg: 256,
    axis: (),
    grid: |p| [p.max_n.div_ceil(p.heads_tpw.tpw().max(1) * 256), 1, 1],
  }
  /// Batched Qwen3/MOSS Q8_0 GQA-paired attention (`q3b_attend_q8.wgsl`).
  pair Q3bAttendQ8Kernel = "q3b_attend_q8" / Q3bAttendQ8SgKernel = "q3b_attend_q8_sg": Q3bAttendQ8 {
    body: "q3b_attend_q8.wgsl",
    uses: [LANE_PHYS, Q3B_HEADS_TPW, ATTEND_KEYS_CONST, HALF, Q3B_SCORES],
    portable: [Q3B_REDUCE256_PAIR],
    subgroup: [Q3B_REDUCE256_PAIR_SG],
    wg: 256,
    axis: (),
    grid: |p| [p.max_n.div_ceil(p.heads_tpw.tpw().max(1) * 256), 1, 1],
  }
  /// Batched Qwen3/MOSS split-attention combine (`q3b_combine.wgsl`).
  pair Q3bCombineKernel = "q3b_combine" / Q3bCombineSgKernel = "q3b_combine_sg": Q3bCombine {
    body: "q3b_combine.wgsl",
    uses: [Q3B_HEADS_TPW, ATTEND_KEYS_CONST, RED128],
    portable: [REDUCE128],
    subgroup: [REDUCE128_SG],
    wg: 128,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Qwen3/MOSS Q8_0 KV row packer (`q3b_pack_q8_at.wgsl`).
  pair Q3bPackQ8AtKernel = "q3b_pack_q8_at" / Q3bPackQ8AtSgKernel = "q3b_pack_q8_at_sg": Q3bPackQ8 {
    body: "q3b_pack_q8_at.wgsl",
    uses: [GEMM_RED256, Q3B_Q8_PACK],
    portable: [Q3B_MAX32],
    subgroup: [Q3B_MAX32_SG],
    wg: 64,
    axis: (),
    grid: |p| [p.rows, 2 * p.kv_heads * (p.hd / 32).div_ceil(2), 1],
  }
}

/// Shared explicit layouts and lazy pipeline caches for batched Qwen3/MOSS kernels.
pub(in crate::gpu) struct Qwen3Batch {
  pub(in crate::gpu) sg: bool,
  pub(in crate::gpu) qkv_norm_pack: SgPair<Q3bQkvNormPackKernel, Q3bQkvNormPackSgKernel>,
  pub(in crate::gpu) qkv_norm_pack_q8: SgPair<Q3bQkvNormPackQ8Kernel, Q3bQkvNormPackQ8SgKernel>,
  pub(in crate::gpu) attend: SgPair<Q3bAttendKernel, Q3bAttendSgKernel>,
  pub(in crate::gpu) attend_q8: SgPair<Q3bAttendQ8Kernel, Q3bAttendQ8SgKernel>,
  pub(in crate::gpu) combine: SgPair<Q3bCombineKernel, Q3bCombineSgKernel>,
  pub(in crate::gpu) pack_q8_at: SgPair<Q3bPackQ8AtKernel, Q3bPackQ8AtSgKernel>,
}

impl Qwen3Batch {
  /// Allocates explicit layouts without compiling shaders; pipelines compile lazily on first use.
  pub(in crate::gpu) fn new(device: &wgpu::Device, sg: bool) -> Self {
    Self {
      sg,
      qkv_norm_pack: SgPair::new(device),
      qkv_norm_pack_q8: SgPair::new(device),
      attend: SgPair::new(device),
      attend_q8: SgPair::new(device),
      combine: SgPair::new(device),
      pack_q8_at: SgPair::new(device),
    }
  }
}
