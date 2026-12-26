// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Qwen3.5 hybrid Gated DeltaNet + gated full-attention kernel interfaces, shared fragments,
//! packed bit-fields, and lazy pipeline slots.
use super::gemm::{GEMM_GROUP_SUM, GEMM_GROUP_SUM_SG, GEMM_SUM64, GEMM_SUM64_SG};
use super::{
  ACTIVATIONS, ARGMAX, ATTEND_KEYS_CONST, COMBINE_WEIGHTS, GQA_ATTEND_BLOCK, HALF, LANE_PHYS,
  REDUCE_WG, REDUCE_WG_SG, ROPE,
};
use crate::gpu::kernel::{Caps, Frag, OpSlot, SgPair, bundle, kernels, packed, section};

/// Shared Gated DeltaNet recurrence step helpers (calls `group_sum`).
pub(super) static Q35_GDN_STEP: Frag =
  Frag { src: section!("kernels/qwen35", "q35_gdn_step"), uses: &[] };
/// Shared full-attention Q/K RMSNorm + partial NeoX RoPE + F16 KV pack helper (calls `sum64`).
pub(super) static Q35_ATTN_PREP_IMPL: Frag =
  Frag { src: section!("kernels/qwen35", "q35_attn_prep_impl"), uses: &[&HALF, &ROPE] };
/// Shared causal gated GQA attention helper (calls `reduce`, `gqa_attend_block`, `sigmoid`).
pub(super) static Q35_ATTEND_IMPL: Frag = Frag {
  src: section!("kernels/qwen35", "q35_attend_impl"),
  uses: &[&ATTEND_KEYS_CONST, &GQA_ATTEND_BLOCK, &ACTIVATIONS],
};
/// Shared gated split-attention combine helper (calls `reduce`, `combine_weights_wg`, `sigmoid`).
pub(super) static Q35_COMBINE_GATED_ROW: Frag = Frag {
  src: section!("kernels/qwen35", "q35_combine_gated_row"),
  uses: &[&ATTEND_KEYS_CONST, &COMBINE_WEIGHTS, &ACTIVATIONS],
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

kernels! {
  /// Causal depthwise conv1d + SiLU (`q35_conv_silu`).
  Q35ConvSiluKernel = "q35_conv_silu": Q35Conv {
    params: Q35ConvParams {
      rows: u32,
      conv_dim: u32,
      conv_k: u32,
      in_stride: u32,
      start_row: u32,
      state_off: u32,
      reset: u32,
    },
    binds: Q35ConvBind {
      cs_in: read f32,
      cs_w: read f32,
      cs_state: read_write f32,
      cs_out: read_write f32,
    },
    body: section!("kernels/qwen35", "q35_conv_silu"),
    uses: [ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.conv_dim.div_ceil(256), 1, 1],
  }

  /// Fused Q/K L2 norm + decay/beta prep (`q35_gdn_prep`).
  pair Q35GdnPrepKernel = "q35_gdn_prep" / Q35GdnPrepSgKernel = "q35_gdn_prep_sg": Q35GdnPrep {
    params: Q35GdnPrepParams {
      conv_dim: u32,
      num_k_heads: u32,
      head_k_dim: u32,
      num_v_heads: u32,
      ba_stride: u32,
      eps: f32,
      ba_off: u32,
    },
    binds: Q35GdnPrepBind {
      gp_qkv: read_write f32,
      gp_ba: read_write f32,
      gp_dt_a: read f32,
    },
    body: section!("kernels/qwen35", "q35_gdn_prep"),
    uses: [ACTIVATIONS],
    portable: [GEMM_SUM64],
    subgroup: [GEMM_SUM64_SG],
    wg: 64,
    axis: (),
    grid: |p| [2 * p.num_k_heads + 1, 1, 1],
  }

  /// Gated DeltaNet recurrence (`q35_gdn_recur`).
  pair Q35GdnRecurKernel = "q35_gdn_recur" / Q35GdnRecurSgKernel = "q35_gdn_recur_sg": Q35GdnRecur {
    params: Q35GdnRecurParams {
      rows_reset: Q35RowsReset,
      conv_dim: u32,
      num_k_heads: u32,
      hd: u32,
      head_lane: Q35HeadLane,
      ba: Q35BaLayout,
      scale: f32,
      start_row: u32,
    },
    binds: Q35GdnRecurBind {
      gr_qkv: read f32,
      gr_ba: read f32,
      gr_state: read_write f32,
      gr_out: read_write f32,
    },
    body: section!("kernels/qwen35", "q35_gdn_recur"),
    uses: [Q35_ROWS_RESET, Q35_HEAD_LANE, Q35_BA_LAYOUT, Q35_GDN_STEP],
    portable: [GEMM_GROUP_SUM],
    subgroup: [GEMM_GROUP_SUM_SG],
    wg: 32,
    axis: (),
    grid: |p| [p.hd, p.head_lane.num_v_heads(), 1],
  }

  /// Per-head gated RMSNorm in place (`q35_norm_gated`).
  pair Q35NormGatedKernel = "q35_norm_gated" / Q35NormGatedSgKernel = "q35_norm_gated_sg": Q35NormGated {
    params: Q35NormGatedParams {
      num_v_heads: u32,
      hd: u32,
      qkvz_stride: u32,
      conv_dim: u32,
      eps: f32,
    },
    binds: Q35NormGatedBind {
      ng_x: read_write f32,
      ng_z: read f32,
      ng_w: read f32,
    },
    body: section!("kernels/qwen35", "q35_norm_gated"),
    uses: [ACTIVATIONS],
    portable: [GEMM_SUM64],
    subgroup: [GEMM_SUM64_SG],
    wg: 64,
    axis: (),
    grid: |p| [p.num_v_heads, 1, 1],
  }

  /// Full-attention Q/K RMSNorm + partial NeoX RoPE + F16 KV pack (`q35_attn_prep`).
  pair Q35AttnPrepKernel = "q35_attn_prep" / Q35AttnPrepSgKernel = "q35_attn_prep_sg": Q35AttnPrep {
    params: Q35AttnPrepParams {
      counts: Q35HeadCounts,
      start_row: u32,
      dims: Q35HeadRope,
      lane: u32,
      eps: f32,
      cols: u32,
      pos: u32,
      stride: u32,
    },
    binds: Q35AttnPrepBind {
      ap_qkv: read_write f32,
      ap_w: read f32,
      ap_rope: read f32,
      ap_kv: read_write u32,
    },
    body: section!("kernels/qwen35", "q35_attn_prep"),
    uses: [Q35_HEAD_COUNTS, Q35_HEAD_ROPE, Q35_ATTN_PREP_IMPL],
    portable: [GEMM_SUM64],
    subgroup: [GEMM_SUM64_SG],
    wg: 64,
    axis: (),
    grid: |p| [p.counts.heads() + 2 * p.counts.kv_heads(), 1, 1],
  }

  /// Causal gated GQA attention over F16 KV cache (`q35_attend_gated`).
  pair Q35AttendGatedKernel = "q35_attend_gated" / Q35AttendGatedSgKernel = "q35_attend_gated_sg": Q35Attend {
    params: Q35AttendParams {
      keys: u32,
      hd: u32,
      scale: f32,
      cols: u32,
      group: u32,
      start_row: u32,
      stride: u32,
      lane: u32,
    },
    binds: Q35AttendBind {
      at_q: read f32,
      at_kv: read u32,
      at_part: read_write f32,
      at_o: read_write f32,
    },
    body: section!("kernels/qwen35", "q35_attend_gated"),
    uses: [Q35_ATTEND_IMPL],
    portable: [REDUCE_WG],
    subgroup: [REDUCE_WG_SG],
    wg: 256,
    axis: (),
    grid: |p| [p.keys.div_ceil(256), 1, 1],
  }

  /// Split-attention gated combine (`q35_combine_gated`), sharing `Q35AttendParams`.
  pair Q35CombineGatedKernel = "q35_combine_gated" / Q35CombineGatedSgKernel = "q35_combine_gated_sg": Q35Combine {
    params: Q35Attend,
    binds: Q35CombineBind {
      cb_part: read f32,
      cb_q: read f32,
      cb_o: read_write f32,
    },
    body: section!("kernels/qwen35", "q35_combine_gated"),
    uses: [Q35_COMBINE_GATED_ROW],
    portable: [REDUCE_WG],
    subgroup: [REDUCE_WG_SG],
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }

  /// Element-wise `u32` range copy (`q35_copy_u32`).
  Q35CopyU32Kernel = "q35_copy_u32": Q35CopyU32 {
    params: Q35CopyU32Params {
      count: u32,
      src_off: u32,
      dst_off: u32,
    },
    binds: Q35CopyU32Bind {
      cp_src: read u32,
      cp_dst: read_write u32,
    },
    body: section!("kernels/qwen35", "q35_copy_u32"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| {
      let groups = p.count.div_ceil(256);
      [groups.min(65535), groups.div_ceil(65535), 1]
    },
  }

  /// Batched single-row causal depthwise conv1d + SiLU (`q35_conv_silu_b`).
  Q35ConvSiluBKernel = "q35_conv_silu_b": Q35ConvB {
    params: Q35ConvBParams {
      conv_dim: u32,
      conv_k: u32,
      in_stride: u32,
      active_mask: u32,
      lane_map: u32,
    },
    binds: Q35ConvBBind {
      cs_in: read f32,
      cs_w: read f32,
      cs_state: read_write f32,
      cs_out: read_write f32,
    },
    body: section!("kernels/qwen35", "q35_conv_silu_b"),
    uses: [LANE_PHYS, ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.conv_dim.div_ceil(256), 1, 1],
  }

  /// Batched single-row Gated DeltaNet recurrence (`q35_gdn_recur_b`).
  pair Q35GdnRecurBKernel = "q35_gdn_recur_b" / Q35GdnRecurBSgKernel = "q35_gdn_recur_b_sg": Q35GdnRecurB {
    params: Q35GdnRecurBParams {
      conv_dim: u32,
      num_k_heads: u32,
      hd: u32,
      num_v_heads: u32,
      ba: Q35BaLayout,
      scale: f32,
      active_mask: u32,
      lane_map: u32,
    },
    binds: Q35GdnRecurBBind {
      gr_qkv: read f32,
      gr_ba: read f32,
      gr_state: read_write f32,
      gr_out: read_write f32,
    },
    body: section!("kernels/qwen35", "q35_gdn_recur_b"),
    uses: [LANE_PHYS, Q35_BA_LAYOUT, Q35_GDN_STEP],
    portable: [GEMM_GROUP_SUM],
    subgroup: [GEMM_GROUP_SUM_SG],
    wg: 32,
    axis: (),
    grid: |p| [p.hd, p.num_v_heads, 1],
  }

  /// Batched full-attention Q/K RMSNorm + partial NeoX RoPE + F16 KV pack (`q35_attn_prep_b`).
  pair Q35AttnPrepBKernel = "q35_attn_prep_b" / Q35AttnPrepBSgKernel = "q35_attn_prep_b_sg": Q35AttnPrepB {
    params: Q35AttnPrepBParams {
      counts: Q35HeadCounts,
      lane_map: u32,
      dims: Q35HeadRope,
      eps: f32,
      cols: u32,
      stride: u32,
      active_mask: u32,
    },
    binds: Q35AttnPrepBBind {
      ap_qkv: read_write f32,
      ap_w: read f32,
      ap_rope: read f32,
      ap_kv: read_write u32,
      ab_pos: read u32,
    },
    body: section!("kernels/qwen35", "q35_attn_prep_b"),
    uses: [LANE_PHYS, Q35_HEAD_COUNTS, Q35_HEAD_ROPE, Q35_ATTN_PREP_IMPL],
    portable: [GEMM_SUM64],
    subgroup: [GEMM_SUM64_SG],
    wg: 64,
    axis: (),
    grid: |p| [p.counts.heads() + 2 * p.counts.kv_heads(), 1, 1],
  }

  /// Batched causal gated GQA attention over F16 KV cache (`q35_attend_gated_b`).
  pair Q35AttendGatedBKernel = "q35_attend_gated_b" / Q35AttendGatedBSgKernel = "q35_attend_gated_b_sg": Q35AttendB {
    params: Q35AttendBParams {
      max_n: u32,
      hd: u32,
      scale: f32,
      cols: u32,
      group: u32,
      stride: u32,
      active_mask: u32,
      lane_map: u32,
    },
    binds: Q35AttendBBind {
      at_q: read f32,
      at_kv: read u32,
      at_part: read_write f32,
      at_o: read_write f32,
      ab_pos: read u32,
    },
    body: section!("kernels/qwen35", "q35_attend_gated_b"),
    uses: [LANE_PHYS, Q35_ATTEND_IMPL],
    portable: [REDUCE_WG],
    subgroup: [REDUCE_WG_SG],
    wg: 256,
    axis: (),
    grid: |p| [p.max_n.div_ceil(256), 1, 1],
  }

  /// Batched split-attention gated combine (`q35_combine_gated_b`), sharing `Q35AttendBParams`.
  pair Q35CombineGatedBKernel = "q35_combine_gated_b" / Q35CombineGatedBSgKernel = "q35_combine_gated_b_sg": Q35CombineB {
    params: Q35AttendB,
    binds: Q35CombineBBind {
      cb_part: read f32,
      cb_q: read f32,
      cb_o: read_write f32,
    },
    body: section!("kernels/qwen35", "q35_combine_gated_b"),
    uses: [Q35_COMBINE_GATED_ROW],
    portable: [REDUCE_WG],
    subgroup: [REDUCE_WG_SG],
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }

  /// Stage-1 batched per-lane argmax (`q35_argmax_b_part`).
  Q35ArgmaxBPartKernel = "q35_argmax_b_part": Q35ArgmaxBPart {
    params: Q35ArgmaxBPartParams {
      n: u32,
      stride: u32,
      active_mask: u32,
      parts: u32,
    },
    binds: Q35ArgmaxBPartBind {
      ambp_x: read f32,
      ambp_out: read_write u32,
    },
    body: section!("kernels/qwen35", "q35_argmax_b_part"),
    uses: [ARGMAX],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.parts, 1, 1],
  }

  /// Stage-2 batched per-lane argmax merge (`q35_argmax_b_merge`).
  Q35ArgmaxBMergeKernel = "q35_argmax_b_merge": Q35ArgmaxBMerge {
    params: Q35ArgmaxBMergeParams {
      out_off: u32,
      active_mask: u32,
      parts: u32,
    },
    binds: Q35ArgmaxBMergeBind {
      ambm_in: read u32,
      ambm_out: read_write u32,
    },
    body: section!("kernels/qwen35", "q35_argmax_b_merge"),
    uses: [ARGMAX],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }

  /// Increments active lanes' positions in place (`q35_inc_pos`).
  Q35IncPosKernel = "q35_inc_pos": Q35IncPos {
    params: Q35IncPosParams {
      batch: u32,
      active_mask: u32,
    },
    binds: Q35IncPosBind {
      ip_pos: read_write u32,
    },
    body: section!("kernels/qwen35", "q35_inc_pos"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 32,
    axis: (),
    grid: |_| [1, 1, 1],
  }
}

bundle! {
  /// Shared explicit layouts and lazy pipeline caches for Qwen3.5 kernels.
  Qwen35(device; sg: bool) {
    conv_silu: OpSlot<Q35ConvSiluKernel>,
    gdn_prep: SgPair<Q35GdnPrepKernel, Q35GdnPrepSgKernel>,
    gdn_recur: SgPair<Q35GdnRecurKernel, Q35GdnRecurSgKernel>,
    norm_gated: SgPair<Q35NormGatedKernel, Q35NormGatedSgKernel>,
    attn_prep: SgPair<Q35AttnPrepKernel, Q35AttnPrepSgKernel>,
    attend_gated: SgPair<Q35AttendGatedKernel, Q35AttendGatedSgKernel>,
    combine_gated: SgPair<Q35CombineGatedKernel, Q35CombineGatedSgKernel>,
    copy_u32: OpSlot<Q35CopyU32Kernel>,
    conv_silu_b: OpSlot<Q35ConvSiluBKernel>,
    gdn_recur_b: SgPair<Q35GdnRecurBKernel, Q35GdnRecurBSgKernel>,
    attn_prep_b: SgPair<Q35AttnPrepBKernel, Q35AttnPrepBSgKernel>,
    attend_gated_b: SgPair<Q35AttendGatedBKernel, Q35AttendGatedBSgKernel>,
    combine_gated_b: SgPair<Q35CombineGatedBKernel, Q35CombineGatedBSgKernel>,
    argmax_b_part: OpSlot<Q35ArgmaxBPartKernel>,
    argmax_b_merge: OpSlot<Q35ArgmaxBMergeKernel>,
    inc_pos: OpSlot<Q35IncPosKernel>,
  }
}
