// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Declarative GPU kernel interfaces, shared fragments, and `ALL` inventory aggregation.
use super::KernelId;
use super::kernel::{
  Abi, Candidate, Caps, Facts, Frag, Op, OpSlot, SgPair, interface, kernels, packed,
};
use crate::gpu::kernel::{Source, bundle, section};

pub(super) mod attention;
pub(super) mod cohere;
pub(super) mod decode;
pub(super) mod gemm;
pub(super) mod gemma3;
pub(super) mod gemma4;
#[cfg(any(test, feature = "cli"))]
pub(super) mod ops_test;
pub(super) mod qwen35;
pub(super) mod qwen3_batch;
pub(super) mod tdt;
pub(super) mod tiger;
pub(super) mod zap;

use attention::PV_V_FK_32;

/// Minimum subgroup width required by `GEMM_SUM64_SG` and `MAX64_SG`, whose `red8` workgroup
/// array holds at most `64 / 8 = 8` subgroup partials.
pub(in crate::gpu) const RED8_MIN_SUBGROUP: u32 = 8;

const STORE_FP_SRC: &str = "\
fn store_fp(lx: u32, ly: u32, e0: vec4<f32>, e1: vec4<f32>) {
  fp[4u * lx * 16u + ly] = vec2(e0.x, e1.x);
  fp[(4u * lx + 1u) * 16u + ly] = vec2(e0.y, e1.y);
  fp[(4u * lx + 2u) * 16u + ly] = vec2(e0.z, e1.z);
  fp[(4u * lx + 3u) * 16u + ly] = vec2(e0.w, e1.w);
}";

const PV_OUT_STRUCT_SRC: &str = "\
struct PvOut {
  a0: vec4<f32>,
  b0: vec4<f32>,
  a1: vec4<f32>,
  b1: vec4<f32>,
}";

pub(super) static HALF: Frag = Frag { src: section!("wgsl/common", "half"), uses: &[] };
pub(super) static HALF_PACK4: Frag = Frag { src: section!("wgsl/common", "half_pack4"), uses: &[] };
pub(super) static LANE_REDUCE8: Frag =
  Frag { src: section!("wgsl/common", "lane_reduce8"), uses: &[] };
pub(super) static FLASH_SG_TILE: Frag =
  Frag { src: section!("wgsl/common", "flash_sg_tile"), uses: &[&HALF_PACK4] };
pub(super) static STORE_FP: Frag = Frag { src: Source::inline(STORE_FP_SRC), uses: &[] };
pub(super) static PV_OUT: Frag = Frag { src: Source::inline(PV_OUT_STRUCT_SRC), uses: &[] };
pub(super) static REDUCE_WG: Frag = Frag { src: section!("wgsl/common", "reduce_wg"), uses: &[] };
pub(super) static REDUCE_WG_SG: Frag =
  Frag { src: section!("wgsl/common", "reduce_wg_sg"), uses: &[] };
pub(super) static COMBINE_WEIGHTS: Frag =
  Frag { src: section!("wgsl/common", "combine_weights"), uses: &[] };
pub(super) static MAX64: Frag =
  Frag { src: section!("wgsl/common", "max64"), uses: &[&gemm::GEMM_RED256] };
pub(super) static MAX64_SG: Frag =
  Frag { src: section!("wgsl/common", "max64_sg"), uses: &[&gemm::RED8] };
pub(super) static ATTEND_KEYS_CONST: Frag =
  Frag { src: Source::inline("const KEYS: u32 = 256u;"), uses: &[] };
pub(super) static KV_DOT_K: Frag = Frag { src: section!("wgsl/common", "kv_dot_k"), uses: &[] };
pub(super) static KV_V_ACC: Frag = Frag { src: section!("wgsl/common", "kv_v_acc"), uses: &[] };
pub(super) static GQA_ATTEND_BLOCK: Frag =
  Frag { src: section!("wgsl/common", "gqa_attend_block"), uses: &[&KV_DOT_K, &KV_V_ACC] };
pub(super) static LANE_PHYS: Frag = Frag { src: section!("wgsl/common", "lane_phys"), uses: &[] };
pub(super) static ROW1024: Frag =
  Frag { src: Source::inline("var<workgroup> row: array<f32, 1024>;"), uses: &[] };
pub(super) static ACTIVATIONS: Frag =
  Frag { src: section!("wgsl/common", "activations"), uses: &[] };
pub(super) static ROPE: Frag = Frag { src: section!("wgsl/common", "rope"), uses: &[] };
pub(super) static ARGMAX: Frag = Frag { src: section!("wgsl/common", "argmax"), uses: &[] };
pub(super) static ARGMAX_SCAN: Frag =
  Frag { src: section!("wgsl/common", "argmax_scan"), uses: &[&ARGMAX] };
pub(super) static NORMALIZED: Frag =
  Frag { src: section!("wgsl/common", "norm_helper"), uses: &[] };
pub(super) static CONV_GLU_ACC: Frag =
  Frag { src: section!("wgsl/common", "conv_glu_helper"), uses: &[] };
pub(super) static HALF_DIM: Frag =
  Frag { src: Source::inline("fn half(n: u32) -> u32 { return (n - 1u) / 2u + 1u; }"), uses: &[] };
pub(in crate::gpu) static PV_ACC_FK: Frag =
  Frag { src: section!("wgsl/common", "pv_acc"), uses: &[&PV_OUT] };

packed!(pub(super) Shape("shape") = SHAPE {
  heads: 0..16,
  group: 16..24,
  hd: 24..32,
});

interface! {
  /// LayerNorm (`eps` in `scale`) over `[t][ch]`, optionally writing NEOX-rotated `norm_yr`.
  pub(super) LayerNorm,
  LayerNormParams { t: u32, ch: u32, head_dim: u32, scale: f32 },
  LayerNormBind {
    norm_x: read f32,
    norm_g: read f32,
    norm_b: read f32,
    norm_y: read_write f32,
    rope: read f32,
    norm_yr: read_write f32,
  },
}

interface! {
  /// Conformer conv module: GLU, depthwise conv + bias, LayerNorm or affine, SiLU.
  pub(super) ConvGlu,
  ConvGluParams { t: u32, ch: u32, kernel: u32, layer_norm: u32 },
  ConvGluBind {
    conv_h: read f32,
    conv_w: read f32,
    conv_b: read f32,
    conv_g: read f32,
    conv_beta: read f32,
    conv_y: read_write f32,
  },
}

interface! {
  /// Single-pass and stage-1 parallel argmax over `am_x[offset..offset + t]`.
  pub(super) Argmax,
  ArgmaxParams { t: u32, out_idx: u32, offset: u32 },
  ArgmaxBind { am_x: read f32, am_out: read_write u32 },
}

kernels! {
  @emit OPS_ALL;
  /// Causal grouped-query attention over `decode.wgsl`'s F16 KV cache.
  FlashCausalKernel = "flash_causal": FlashCausal {
    params: FlashCausalParams {
      rows: u32,
      pos: u32,
      cols: u32,
      stride: u32,
      shape: Shape,
      scale: f32,
      kv_off: u32,
    },
    binds: FlashCausalBind {
      q: read f32,
      kv: read u32,
      o: read_write f32,
    },
    body: section!("kernels/ops", "flash_causal"),
    uses: [HALF, HALF_PACK4, LANE_REDUCE8, FLASH_SG_TILE, STORE_FP, PV_V_FK_32, PV_ACC_FK, SHAPE],
    needs: Caps::SUBGROUP,
    wg: 128,
    axis: (),
    grid: |p| [p.rows.div_ceil(32), p.shape.heads(), 1],
  }

  /// Row-wise in-place softmax over attention scores `[heads][t][t]`.
  SoftmaxKernel = "softmax": Softmax {
    params: SoftmaxParams { t: u32, heads: u32 },
    binds: SoftmaxBind { s: read_write f32 },
    body: section!("kernels/ops", "softmax"),
    uses: [REDUCE_WG],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.t, p.heads, 1],
  }

  /// Row-wise LayerNorm with optional fused NEOX rotary output.
  pair LayerNormKernel = "layer_norm" / LayerNormSgKernel = "layer_norm_sg": LayerNorm {
    body: section!("kernels/ops", "layer_norm"),
    uses: [ROW1024, NORMALIZED, ROPE],
    portable: [REDUCE_WG],
    subgroup: [REDUCE_WG_SG],
    wg: 256,
    axis: (),
    grid: |p| [p.t, 1, 1],
  }

  /// Fast 4-row-per-workgroup subgroup LayerNorm.
  LayerNormFastKernel = "layer_norm_fast": LayerNorm {
    body: section!("kernels/ops", "layer_norm_fast"),
    uses: [NORMALIZED, ROPE],
    needs: Caps::SUBGROUP,
    wg: 128,
    axis: (),
    grid: |p| [p.t.div_ceil(4), 1, 1],
  }

  /// 1D conv `im2col` over `[t][ch]` padded to a multiple of 32 columns.
  Im2colKernel = "im2col": Im2col {
    params: Im2colParams { t: u32, ch: u32, kernel: u32, stride: u32, pad: u32 },
    binds: Im2colBind { col_x: read f32, col_y: read_write f32 },
    body: section!("kernels/spatial", "im2col"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| {
      let rows = (p.t + 2 * p.pad - p.kernel) / p.stride + 1;
      let width = (p.ch * p.kernel).next_multiple_of(32);
      [width.div_ceil(256), rows, 1]
    },
  }

  /// Conformer conv module (GLU + depthwise + LayerNorm/affine + SiLU).
  pair ConvGluKernel = "conv_glu" / ConvGluSgKernel = "conv_glu_sg": ConvGlu {
    body: section!("kernels/spatial", "conv_glu"),
    uses: [ROW1024, ACTIVATIONS, CONV_GLU_ACC],
    portable: [REDUCE_WG],
    subgroup: [REDUCE_WG_SG],
    wg: 256,
    axis: (),
    grid: |p| [p.t, 1, 1],
  }

  /// Fast 4-frame-per-workgroup subgroup Conformer conv module.
  ConvGluFastKernel = "conv_glu_fast": ConvGlu {
    body: section!("kernels/spatial", "conv_glu_fast"),
    uses: [ACTIVATIONS, CONV_GLU_ACC],
    needs: Caps::SUBGROUP,
    wg: 128,
    axis: (),
    grid: |p| [p.t.div_ceil(4), 1, 1],
  }

  /// Rotary embedding in place over `[rows][ch]` (`heads` = rotated heads, typically `2 * q_heads`).
  RotaryKernel = "rotary": Rotary {
    params: RotaryParams { rows: u32, ch: u32, head_dim: u32, rot: u32, neox: u32, heads: u32, pos: u32 },
    binds: RotaryBind { rp_table: read f32, rp_x: read_write f32 },
    body: section!("kernels/ops", "rotary"),
    uses: [ROPE],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [(p.heads * (p.rot / 2)).div_ceil(256), p.rows, 1],
  }

  /// Single-group GroupNorm in place over `[t][ch]`.
  GroupNormKernel = "group_norm": GroupNorm {
    params: GroupNormParams { t: u32, ch: u32, eps: f32 },
    binds: GroupNormBind { gn_x: read_write f32, gn_w: read f32, gn_b: read f32 },
    body: section!("kernels/ops", "group_norm"),
    uses: [REDUCE_WG],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }

  /// In-place SwiGLU over `[x | gate]` of width `2 * ch`.
  SwigluKernel = "swiglu": Swiglu {
    params: SwigluParams { ch: u32 },
    binds: SwigluBind { sw_h: read_write f32 },
    body: section!("kernels/ops", "swiglu"),
    uses: [ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.ch.div_ceil(256), 1, 1],
  }

  /// In-place ReLU over `n` elements.
  ReluKernel = "relu": Relu {
    params: ReluParams { n: u32 },
    binds: ReluBind { rl_x: read_write f32 },
    body: section!("kernels/ops", "relu"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.n.div_ceil(256), 1, 1],
  }

  /// Portable single-pass argmax with lowest-index tie-breaking.
  ArgmaxKernel = "argmax": Argmax {
    body: section!("kernels/ops", "argmax"),
    uses: [REDUCE_WG],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }

  /// Portable stage-1 parallel argmax (64 workgroups).
  ArgmaxPartKernel = "argmax_part": Argmax {
    body: section!("kernels/ops", "argmax_part"),
    uses: [ARGMAX, ARGMAX_SCAN],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [64, 1, 1],
  }

  /// Stage-2 merge of 64 `(max_value_bits, lowest_index)` argmax pairs.
  ArgmaxMergeKernel = "argmax_merge": ArgmaxMerge {
    params: ArgmaxMergeParams { out_idx: u32 },
    binds: ArgmaxMergeBind { amm_part: read u32, am_out: read_write u32 },
    body: section!("kernels/ops", "argmax_merge"),
    uses: [ARGMAX],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |_| [1, 1, 1],
  }

  /// Batched row-wise argmax over `am_x[row * stride .. + t]`.
  ArgmaxRowsKernel = "argmax_rows": ArgmaxRows {
    params: ArgmaxRowsParams { t: u32, stride: u32 },
    binds: ArgmaxRowsBind { am_x: read f32, am_out: read_write u32 },
    body: section!("kernels/ops", "argmax_rows"),
    uses: [ARGMAX, ARGMAX_SCAN],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }

  /// Writes submission completion mark `call` into `mk_marks[slot]` after `mk_after`.
  MarkKernel = "mark": Mark {
    params: MarkParams { slot: u32, call: u32 },
    binds: MarkBind { mk_after: read f32, mk_marks: read_write u32 },
    body: section!("kernels/ops", "mark"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 1,
    axis: (),
    grid: |_| [1, 1, 1],
  }

  /// Strided 2D column copy from `cc_src` into `cc_dst`.
  CopyColsKernel = "copy_cols": CopyCols {
    params: CopyColsParams { rows: u32, cols: u32, src_stride: u32, dst_stride: u32, dst_off: u32 },
    binds: CopyColsBind { cc_src: read f32, cc_dst: read_write f32 },
    body: section!("kernels/ops", "copy_cols"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.cols.div_ceil(256), p.rows, 1],
  }

  /// Depthwise 3×3 stride-2 padding-1 conv + bias over a `[t][f][ch]` chunk buffer.
  DepthwiseKernel = "depthwise": Depthwise {
    params: DepthwiseParams { t: u32, f: u32, ch: u32, t0: u32, rows: u32 },
    binds: DepthwiseBind { x: read f32, w: read f32, b: read f32, y: read_write f32 },
    body: section!("kernels/spatial", "depthwise"),
    uses: [HALF_DIM],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.f.saturating_sub(1) / 2 + 1, p.rows, 1],
  }

  /// Fused first 3×3 stride-2 conv (+ ReLU/SiLU) and depthwise 3×3 stride-2 conv + bias.
  FirstDepthwiseKernel = "first_depthwise": FirstDepthwise {
    params: FirstDepthwiseParams { t: u32, f: u32, ch: u32, t0: u32, rows: u32, silu: u32 },
    binds: FirstDepthwiseBind {
      x: read f32,
      w: read f32,
      b: read f32,
      y: read_write f32,
      w0: read f32,
      b0: read f32,
    },
    body: section!("kernels/spatial", "first_depthwise"),
    uses: [HALF_DIM, ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| {
      let f1 = p.f.saturating_sub(1) / 2 + 1;
      [f1.saturating_sub(1) / 2 + 1, p.rows, 1]
    },
  }

  /// Transposes `[t][f][ch]` to `[t][ch * f]` starting at output row `t0`.
  FlattenKernel = "flatten": Flatten {
    params: FlattenParams { t: u32, f: u32, ch: u32, t0: u32 },
    binds: FlattenBind { fl_x: read f32, fl_y: read_write f32 },
    body: section!("kernels/spatial", "flatten"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.t, 1, 1],
  }
}

#[cfg(test)]
macro_rules! concat_defs {
  ($($slice:expr),+ $(,)?) => {{
    const TOTAL: usize = 0 $(+ $slice.len())+;
    const BUF: [&crate::gpu::kernel::Def; TOTAL] = {
      let slices: &[&[&crate::gpu::kernel::Def]] = &[$($slice),+];
      let mut out = [slices[0][0]; TOTAL];
      let mut dst = 0;
      let mut s = 0;
      while s < slices.len() {
        let cur = slices[s];
        let mut i = 0;
        while i < cur.len() {
          out[dst] = cur[i];
          dst += 1;
          i += 1;
        }
        s += 1;
      }
      out
    };
    &BUF
  }};
}

/// Every declared kernel (production and `#[cfg(test)]`), so shader validation cannot skip one.
#[cfg(test)]
pub(super) const ALL: &[&crate::gpu::kernel::Def] = concat_defs!(
  OPS_ALL,
  attention::ALL,
  gemm::ALL,
  cohere::ALL,
  gemma3::ALL,
  gemma4::ALL,
  zap::ALL,
  decode::ALL,
  qwen35::ALL,
  qwen3_batch::ALL,
  tdt::ALL,
  tiger::ALL,
  ops_test::ALL,
);

bundle! {
  /// Shared explicit layouts and lazy pipeline caches for `ops` and `spatial` kernels.
  OpsKernels(device;) {
    @let argmax_abi = Abi::new(device);
    layer_norm: SgPair<LayerNormKernel, LayerNormSgKernel>,
    im2col: OpSlot<Im2colKernel>,
    conv_glu: SgPair<ConvGluKernel, ConvGluSgKernel>,
    rotary: OpSlot<RotaryKernel>,
    group_norm: OpSlot<GroupNormKernel>,
    swiglu: OpSlot<SwigluKernel>,
    relu: OpSlot<ReluKernel>,
    argmax: OpSlot<ArgmaxKernel> = OpSlot::with_abi(argmax_abi.clone()),
    argmax_part: OpSlot<ArgmaxPartKernel> = OpSlot::with_abi(argmax_abi),
    argmax_merge: OpSlot<ArgmaxMergeKernel>,
    argmax_rows: OpSlot<ArgmaxRowsKernel>,
    mark: OpSlot<MarkKernel>,
    copy_cols: OpSlot<CopyColsKernel>,
    depthwise: OpSlot<DepthwiseKernel>,
    first_depthwise: OpSlot<FirstDepthwiseKernel>,
    flatten: OpSlot<FlattenKernel>,
  }
}

fn flash_causal_fits(f: &Facts) -> std::result::Result<(), &'static str> {
  let min_sg = f.effective_min_subgroup();
  if min_sg < 8 || !min_sg.is_multiple_of(8) {
    return Err("min subgroup size must be a positive multiple of 8");
  }
  if f.max_subgroup > 128 {
    return Err("max subgroup size exceeds workgroup size 128");
  }
  if f.max_lds < 8192 {
    return Err("workgroup storage under 8 KiB");
  }
  Ok(())
}

fn flash_causal_takes(p: &FlashCausalParams) -> bool {
  let hd = p.shape.hd();
  p.rows >= 16 && p.shape.group() > 0 && hd <= 128 && hd.is_multiple_of(8)
}

/// Tier chain for causal GQA flash attention in `Pass::attend_rows_at`.
pub(super) static FLASH_CAUSAL: Op<FlashCausal> = Op(&[Candidate::of::<FlashCausalKernel>(
  Some(KernelId::FlashCausal),
  flash_causal_fits,
  flash_causal_takes,
)]);

/// Shares the portable convolution layout and checks the Matrix8 subgroup layout at first use.
pub(super) static CONV_GLU_FAST: Op<ConvGlu> =
  Op(&[Candidate::of::<ConvGluFastKernel>(Some(KernelId::ConvGluFast), |_| Ok(()), |_| true)]);
