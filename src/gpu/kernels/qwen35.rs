// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Qwen3.5 hybrid Gated DeltaNet + gated full-attention kernel interfaces, shared fragments,
//! packed bit-fields, and lazy pipeline slots.

use super::gemm::{GEMM_GROUP_SUM, GEMM_GROUP_SUM_SG, GEMM_SUM64, GEMM_SUM64_SG};
use super::{
  ACTIVATIONS, ARGMAX, ATTEND_KEYS_CONST, HALF, KV_DOT_K_T, KV_V_ACC, LANE_PHYS, REDUCE_WG,
  REDUCE_WG_SG, ROPE,
};
use crate::gpu::kernel::{Caps, Frag, OpSlot, SgPair, interface, kernels, packed};

/// Shared Gated DeltaNet recurrence step helpers (calls `group_sum`).
pub(super) static Q35_GDN_STEP: Frag = Frag { src: include_str!("q35_gdn_step.wgsl"), uses: &[] };
/// Shared full-attention Q/K RMSNorm + partial NeoX RoPE + F16 KV pack helper (calls `sum64`).
pub(super) static Q35_ATTN_PREP_IMPL: Frag =
  Frag { src: include_str!("q35_attn_prep_impl.wgsl"), uses: &[&HALF, &ROPE] };
/// Shared causal gated GQA attention helper (calls `reduce`, `kv_dot_k`, `kv_v_acc`, `sigmoid`).
pub(super) static Q35_ATTEND_IMPL: Frag = Frag {
  src: include_str!("q35_attend_impl.wgsl"),
  uses: &[&ATTEND_KEYS_CONST, &KV_DOT_K_T, &KV_V_ACC, &ACTIVATIONS],
};
/// Shared gated split-attention combine helper (calls `reduce`, `sigmoid`).
pub(super) static Q35_COMBINE_GATED_ROW: Frag = Frag {
  src: include_str!("q35_combine_gated_row.wgsl"),
  uses: &[&ATTEND_KEYS_CONST, &ACTIVATIONS],
};

packed!(
  /// Packed `(rows: 0..31, reset: 31..32)` for `q35_gdn_recur`.
  pub(in crate::gpu) Q35RowsReset("q35_rr") = Q35_ROWS_RESET {
    rows: 0..31,
    reset: 31..32,
  }
);

packed!(
  /// Packed `(num_v_heads: 0..16, lane: 16..32)` for `q35_gdn_recur`.
  pub(in crate::gpu) Q35HeadLane("q35_hl") = Q35_HEAD_LANE {
    num_v_heads: 0..16,
    lane: 16..32,
  }
);

packed!(
  /// Packed `(stride: 0..16, off: 16..32)` for `q35_gdn_recur` and `q35_gdn_recur_b`.
  pub(in crate::gpu) Q35BaLayout("q35_ba") = Q35_BA_LAYOUT {
    stride: 0..16,
    off: 16..32,
  }
);

packed!(pub(in crate::gpu) Q35HeadCounts("q35_hc") = Q35_HEAD_COUNTS {
  heads: 0..16,
  kv_heads: 16..32,
});

packed!(
  /// Packed `(hd: 0..16, rope_dim: 16..32)` for `q35_attn_prep` and `q35_attn_prep_b`.
  pub(in crate::gpu) Q35HeadRope("q35_hr") = Q35_HEAD_ROPE {
    hd: 0..16,
    rope_dim: 16..32,
  }
);

interface! {
  /// Causal depthwise conv1d + SiLU (`q35_conv_silu`).
  pub(in crate::gpu) Q35Conv,
  Q35ConvParams {
    rows: u32,
    conv_dim: u32,
    conv_k: u32,
    in_stride: u32,
    start_row: u32,
    state_off: u32,
    reset: u32,
  },
  Q35ConvBind {
    cs_in: read f32,
    cs_w: read f32,
    cs_state: read_write f32,
    cs_out: read_write f32,
  },
}

interface! {
  /// Fused Q/K L2 norm + decay/beta prep (`q35_gdn_prep`).
  pub(in crate::gpu) Q35GdnPrep,
  Q35GdnPrepParams {
    conv_dim: u32,
    num_k_heads: u32,
    head_k_dim: u32,
    num_v_heads: u32,
    ba_stride: u32,
    eps: f32,
    ba_off: u32,
  },
  Q35GdnPrepBind {
    gp_qkv: read_write f32,
    gp_ba: read_write f32,
    gp_dt_a: read f32,
  },
}

interface! {
  /// Gated DeltaNet recurrence (`q35_gdn_recur`).
  pub(in crate::gpu) Q35GdnRecur,
  Q35GdnRecurParams {
    rows_reset: Q35RowsReset,
    conv_dim: u32,
    num_k_heads: u32,
    hd: u32,
    head_lane: Q35HeadLane,
    ba: Q35BaLayout,
    scale: f32,
    start_row: u32,
  },
  Q35GdnRecurBind {
    gr_qkv: read f32,
    gr_ba: read f32,
    gr_state: read_write f32,
    gr_out: read_write f32,
  },
}

interface! {
  /// Per-head gated RMSNorm in place (`q35_norm_gated`).
  pub(in crate::gpu) Q35NormGated,
  Q35NormGatedParams {
    num_v_heads: u32,
    hd: u32,
    qkvz_stride: u32,
    conv_dim: u32,
    eps: f32,
  },
  Q35NormGatedBind {
    ng_x: read_write f32,
    ng_z: read f32,
    ng_w: read f32,
  },
}

interface! {
  /// Full-attention Q/K RMSNorm + partial NeoX RoPE + F16 KV pack (`q35_attn_prep`).
  pub(in crate::gpu) Q35AttnPrep,
  Q35AttnPrepParams {
    counts: Q35HeadCounts,
    start_row: u32,
    dims: Q35HeadRope,
    lane: u32,
    eps: f32,
    cols: u32,
    pos: u32,
    stride: u32,
  },
  Q35AttnPrepBind {
    ap_qkv: read_write f32,
    ap_w: read f32,
    ap_rope: read f32,
    ap_kv: read_write u32,
  },
}

interface! {
  /// Causal gated GQA attention over F16 KV cache (`q35_attend_gated`).
  pub(in crate::gpu) Q35Attend,
  Q35AttendParams {
    keys: u32,
    hd: u32,
    scale: f32,
    cols: u32,
    group: u32,
    start_row: u32,
    stride: u32,
    lane: u32,
  },
  Q35AttendBind {
    at_q: read f32,
    at_kv: read u32,
    at_part: read_write f32,
    at_o: read_write f32,
  },
}

interface! {
  /// Split-attention gated combine (`q35_combine_gated`), sharing `Q35AttendParams`.
  pub(in crate::gpu) Q35Combine,
  params: Q35Attend,
  Q35CombineBind {
    cb_part: read f32,
    cb_q: read f32,
    cb_o: read_write f32,
  },
}

interface! {
  /// Element-wise `u32` range copy (`q35_copy_u32`).
  pub(in crate::gpu) Q35CopyU32,
  Q35CopyU32Params {
    count: u32,
    src_off: u32,
    dst_off: u32,
  },
  Q35CopyU32Bind {
    cp_src: read u32,
    cp_dst: read_write u32,
  },
}

interface! {
  /// Batched single-row causal depthwise conv1d + SiLU (`q35_conv_silu_b`).
  pub(in crate::gpu) Q35ConvB,
  Q35ConvBParams {
    conv_dim: u32,
    conv_k: u32,
    in_stride: u32,
    active_mask: u32,
    lane_map: u32,
  },
  Q35ConvBBind {
    cs_in: read f32,
    cs_w: read f32,
    cs_state: read_write f32,
    cs_out: read_write f32,
  },
}

interface! {
  /// Batched single-row Gated DeltaNet recurrence (`q35_gdn_recur_b`).
  pub(in crate::gpu) Q35GdnRecurB,
  Q35GdnRecurBParams {
    conv_dim: u32,
    num_k_heads: u32,
    hd: u32,
    num_v_heads: u32,
    ba: Q35BaLayout,
    scale: f32,
    active_mask: u32,
    lane_map: u32,
  },
  Q35GdnRecurBBind {
    gr_qkv: read f32,
    gr_ba: read f32,
    gr_state: read_write f32,
    gr_out: read_write f32,
  },
}

interface! {
  /// Batched full-attention Q/K RMSNorm + partial NeoX RoPE + F16 KV pack (`q35_attn_prep_b`).
  pub(in crate::gpu) Q35AttnPrepB,
  Q35AttnPrepBParams {
    counts: Q35HeadCounts,
    lane_map: u32,
    dims: Q35HeadRope,
    eps: f32,
    cols: u32,
    stride: u32,
    active_mask: u32,
  },
  Q35AttnPrepBBind {
    ap_qkv: read_write f32,
    ap_w: read f32,
    ap_rope: read f32,
    ap_kv: read_write u32,
    ab_pos: read u32,
  },
}

interface! {
  /// Batched causal gated GQA attention over F16 KV cache (`q35_attend_gated_b`).
  pub(in crate::gpu) Q35AttendB,
  Q35AttendBParams {
    max_n: u32,
    hd: u32,
    scale: f32,
    cols: u32,
    group: u32,
    stride: u32,
    active_mask: u32,
    lane_map: u32,
  },
  Q35AttendBBind {
    at_q: read f32,
    at_kv: read u32,
    at_part: read_write f32,
    at_o: read_write f32,
    ab_pos: read u32,
  },
}

interface! {
  /// Batched split-attention gated combine (`q35_combine_gated_b`), sharing `Q35AttendBParams`.
  pub(in crate::gpu) Q35CombineB,
  params: Q35AttendB,
  Q35CombineBBind {
    cb_part: read f32,
    cb_q: read f32,
    cb_o: read_write f32,
  },
}

interface! {
  /// Stage-1 batched per-lane argmax (`q35_argmax_b_part`).
  pub(in crate::gpu) Q35ArgmaxBPart,
  Q35ArgmaxBPartParams {
    n: u32,
    stride: u32,
    active_mask: u32,
    parts: u32,
  },
  Q35ArgmaxBPartBind {
    ambp_x: read f32,
    ambp_out: read_write u32,
  },
}

interface! {
  /// Stage-2 batched per-lane argmax merge (`q35_argmax_b_merge`).
  pub(in crate::gpu) Q35ArgmaxBMerge,
  Q35ArgmaxBMergeParams {
    out_off: u32,
    active_mask: u32,
    parts: u32,
  },
  Q35ArgmaxBMergeBind {
    ambm_in: read u32,
    ambm_out: read_write u32,
  },
}

interface! {
  /// Increments active lanes' positions in place (`q35_inc_pos`).
  pub(in crate::gpu) Q35IncPos,
  Q35IncPosParams {
    batch: u32,
    active_mask: u32,
  },
  Q35IncPosBind {
    ip_pos: read_write u32,
  },
}

kernels! {
  /// Portable Qwen3.5 causal depthwise conv1d + SiLU (`q35_conv_silu.wgsl`).
  Q35ConvSiluKernel = "q35_conv_silu": Q35Conv {
    body: "q35_conv_silu.wgsl",
    uses: [ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.conv_dim.div_ceil(256), 1, 1],
  }
  /// Qwen3.5 GDN Q/K L2 norm + decay/beta prep (`q35_gdn_prep.wgsl`).
  pair Q35GdnPrepKernel = "q35_gdn_prep" / Q35GdnPrepSgKernel = "q35_gdn_prep_sg": Q35GdnPrep {
    body: "q35_gdn_prep.wgsl",
    uses: [ACTIVATIONS],
    portable: [GEMM_SUM64],
    subgroup: [GEMM_SUM64_SG],
    wg: 64,
    axis: (),
    grid: |p| [2 * p.num_k_heads + 1, 1, 1],
  }
  /// Qwen3.5 Gated DeltaNet recurrence (`q35_gdn_recur.wgsl`).
  pair Q35GdnRecurKernel = "q35_gdn_recur" / Q35GdnRecurSgKernel = "q35_gdn_recur_sg": Q35GdnRecur {
    body: "q35_gdn_recur.wgsl",
    uses: [Q35_ROWS_RESET, Q35_HEAD_LANE, Q35_BA_LAYOUT, Q35_GDN_STEP],
    portable: [GEMM_GROUP_SUM],
    subgroup: [GEMM_GROUP_SUM_SG],
    wg: 32,
    axis: (),
    grid: |p| [p.hd, p.head_lane.num_v_heads(), 1],
  }
  /// Qwen3.5 per-head gated RMSNorm (`q35_norm_gated.wgsl`).
  pair Q35NormGatedKernel = "q35_norm_gated" / Q35NormGatedSgKernel = "q35_norm_gated_sg": Q35NormGated {
    body: "q35_norm_gated.wgsl",
    uses: [ACTIVATIONS],
    portable: [GEMM_SUM64],
    subgroup: [GEMM_SUM64_SG],
    wg: 64,
    axis: (),
    grid: |p| [p.num_v_heads, 1, 1],
  }
  /// Qwen3.5 full-attention prep (`q35_attn_prep.wgsl`).
  pair Q35AttnPrepKernel = "q35_attn_prep" / Q35AttnPrepSgKernel = "q35_attn_prep_sg": Q35AttnPrep {
    body: "q35_attn_prep.wgsl",
    uses: [Q35_HEAD_COUNTS, Q35_HEAD_ROPE, Q35_ATTN_PREP_IMPL],
    portable: [GEMM_SUM64],
    subgroup: [GEMM_SUM64_SG],
    wg: 64,
    axis: (),
    grid: |p| [p.counts.heads() + 2 * p.counts.kv_heads(), 1, 1],
  }
  /// Qwen3.5 gated GQA attention (`q35_attend_gated.wgsl`).
  pair Q35AttendGatedKernel = "q35_attend_gated" / Q35AttendGatedSgKernel = "q35_attend_gated_sg": Q35Attend {
    body: "q35_attend_gated.wgsl",
    uses: [Q35_ATTEND_IMPL],
    portable: [REDUCE_WG],
    subgroup: [REDUCE_WG_SG],
    wg: 256,
    axis: (),
    grid: |p| [p.keys.div_ceil(256), 1, 1],
  }
  /// Qwen3.5 gated split-attention combine (`q35_combine_gated.wgsl`).
  pair Q35CombineGatedKernel = "q35_combine_gated" / Q35CombineGatedSgKernel = "q35_combine_gated_sg": Q35Combine {
    body: "q35_combine_gated.wgsl",
    uses: [Q35_COMBINE_GATED_ROW],
    portable: [REDUCE_WG],
    subgroup: [REDUCE_WG_SG],
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable Qwen3.5 `u32` range copy (`q35_copy_u32.wgsl`).
  Q35CopyU32Kernel = "q35_copy_u32": Q35CopyU32 {
    body: "q35_copy_u32.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| {
      let groups = p.count.div_ceil(256);
      [groups.min(65535), groups.div_ceil(65535), 1]
    },
  }
  /// Portable batched Qwen3.5 causal depthwise conv1d + SiLU (`q35_conv_silu_b.wgsl`).
  Q35ConvSiluBKernel = "q35_conv_silu_b": Q35ConvB {
    body: "q35_conv_silu_b.wgsl",
    uses: [LANE_PHYS, ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.conv_dim.div_ceil(256), 1, 1],
  }
  /// Batched Qwen3.5 Gated DeltaNet recurrence (`q35_gdn_recur_b.wgsl`).
  pair Q35GdnRecurBKernel = "q35_gdn_recur_b" / Q35GdnRecurBSgKernel = "q35_gdn_recur_b_sg": Q35GdnRecurB {
    body: "q35_gdn_recur_b.wgsl",
    uses: [LANE_PHYS, Q35_BA_LAYOUT, Q35_GDN_STEP],
    portable: [GEMM_GROUP_SUM],
    subgroup: [GEMM_GROUP_SUM_SG],
    wg: 32,
    axis: (),
    grid: |p| [p.hd, p.num_v_heads, 1],
  }
  /// Batched Qwen3.5 full-attention prep (`q35_attn_prep_b.wgsl`).
  pair Q35AttnPrepBKernel = "q35_attn_prep_b" / Q35AttnPrepBSgKernel = "q35_attn_prep_b_sg": Q35AttnPrepB {
    body: "q35_attn_prep_b.wgsl",
    uses: [LANE_PHYS, Q35_HEAD_COUNTS, Q35_HEAD_ROPE, Q35_ATTN_PREP_IMPL],
    portable: [GEMM_SUM64],
    subgroup: [GEMM_SUM64_SG],
    wg: 64,
    axis: (),
    grid: |p| [p.counts.heads() + 2 * p.counts.kv_heads(), 1, 1],
  }
  /// Batched Qwen3.5 gated GQA attention (`q35_attend_gated_b.wgsl`).
  pair Q35AttendGatedBKernel = "q35_attend_gated_b" / Q35AttendGatedBSgKernel = "q35_attend_gated_b_sg": Q35AttendB {
    body: "q35_attend_gated_b.wgsl",
    uses: [LANE_PHYS, Q35_ATTEND_IMPL],
    portable: [REDUCE_WG],
    subgroup: [REDUCE_WG_SG],
    wg: 256,
    axis: (),
    grid: |p| [p.max_n.div_ceil(256), 1, 1],
  }
  /// Batched Qwen3.5 gated split-attention combine (`q35_combine_gated_b.wgsl`).
  pair Q35CombineGatedBKernel = "q35_combine_gated_b" / Q35CombineGatedBSgKernel = "q35_combine_gated_b_sg": Q35CombineB {
    body: "q35_combine_gated_b.wgsl",
    uses: [Q35_COMBINE_GATED_ROW],
    portable: [REDUCE_WG],
    subgroup: [REDUCE_WG_SG],
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable stage-1 batched Qwen3.5 argmax (`q35_argmax_b_part.wgsl`).
  Q35ArgmaxBPartKernel = "q35_argmax_b_part": Q35ArgmaxBPart {
    body: "q35_argmax_b_part.wgsl",
    uses: [ARGMAX],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.parts, 1, 1],
  }
  /// Portable stage-2 batched Qwen3.5 argmax merge (`q35_argmax_b_merge.wgsl`).
  Q35ArgmaxBMergeKernel = "q35_argmax_b_merge": Q35ArgmaxBMerge {
    body: "q35_argmax_b_merge.wgsl",
    uses: [ARGMAX],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable Qwen3.5 per-lane position increment (`q35_inc_pos.wgsl`).
  Q35IncPosKernel = "q35_inc_pos": Q35IncPos {
    body: "q35_inc_pos.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 32,
    axis: (),
    grid: |_| [1, 1, 1],
  }
}

/// Shared explicit layouts and lazy pipeline caches for Qwen3.5 kernels.
pub(in crate::gpu) struct Qwen35 {
  pub(in crate::gpu) sg: bool,
  pub(in crate::gpu) conv_silu: OpSlot<Q35ConvSiluKernel>,
  pub(in crate::gpu) gdn_prep: SgPair<Q35GdnPrepKernel, Q35GdnPrepSgKernel>,
  pub(in crate::gpu) gdn_recur: SgPair<Q35GdnRecurKernel, Q35GdnRecurSgKernel>,
  pub(in crate::gpu) norm_gated: SgPair<Q35NormGatedKernel, Q35NormGatedSgKernel>,
  pub(in crate::gpu) attn_prep: SgPair<Q35AttnPrepKernel, Q35AttnPrepSgKernel>,
  pub(in crate::gpu) attend_gated: SgPair<Q35AttendGatedKernel, Q35AttendGatedSgKernel>,
  pub(in crate::gpu) combine_gated: SgPair<Q35CombineGatedKernel, Q35CombineGatedSgKernel>,
  pub(in crate::gpu) copy_u32: OpSlot<Q35CopyU32Kernel>,
  pub(in crate::gpu) conv_silu_b: OpSlot<Q35ConvSiluBKernel>,
  pub(in crate::gpu) gdn_recur_b: SgPair<Q35GdnRecurBKernel, Q35GdnRecurBSgKernel>,
  pub(in crate::gpu) attn_prep_b: SgPair<Q35AttnPrepBKernel, Q35AttnPrepBSgKernel>,
  pub(in crate::gpu) attend_gated_b: SgPair<Q35AttendGatedBKernel, Q35AttendGatedBSgKernel>,
  pub(in crate::gpu) combine_gated_b: SgPair<Q35CombineGatedBKernel, Q35CombineGatedBSgKernel>,
  pub(in crate::gpu) argmax_b_part: OpSlot<Q35ArgmaxBPartKernel>,
  pub(in crate::gpu) argmax_b_merge: OpSlot<Q35ArgmaxBMergeKernel>,
  pub(in crate::gpu) inc_pos: OpSlot<Q35IncPosKernel>,
}

impl Qwen35 {
  /// Allocates explicit layouts without compiling shaders; pipelines compile lazily on first use.
  pub(in crate::gpu) fn new(device: &wgpu::Device, sg: bool) -> Self {
    Self {
      sg,
      conv_silu: OpSlot::new(device),
      gdn_prep: SgPair::new(device),
      gdn_recur: SgPair::new(device),
      norm_gated: SgPair::new(device),
      attn_prep: SgPair::new(device),
      attend_gated: SgPair::new(device),
      combine_gated: SgPair::new(device),
      copy_u32: OpSlot::new(device),
      conv_silu_b: OpSlot::new(device),
      gdn_recur_b: SgPair::new(device),
      attn_prep_b: SgPair::new(device),
      attend_gated_b: SgPair::new(device),
      combine_gated_b: SgPair::new(device),
      argmax_b_part: OpSlot::new(device),
      argmax_b_merge: OpSlot::new(device),
      inc_pos: OpSlot::new(device),
    }
  }
}
