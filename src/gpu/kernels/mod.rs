// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Declarative GPU kernel interfaces, shared fragments, and `ALL` inventory aggregation.

use super::KernelId;
use super::kernel::{
  Abi, Candidate, Caps, Facts, Frag, Op, OpSlot, SgPair, interface, kernels, packed,
};

mod attention;
mod cohere;
mod decode;
mod gemm;
mod gemma3;
mod gemma4;
#[cfg(test)]
mod ops_test;
mod qwen35;
mod qwen3_batch;
mod tiger;
mod zap;

pub(super) use attention::{
  ATTENTION_FAST, AttentionFast, AttentionFastBind, FLASH_COOP8, FLASH_F16, FLASH_F16_W32,
  FLASH_F16_W64, FLASH_PORTABLE, FLASH_SG, FlashCoop8, FlashCoop8Bind, FlashF16, FlashF16Bind,
  FlashParams, FlashVec4, FlashVec4Bind, RELATIVE_F16, RELATIVE_PORTABLE, RelativeF16,
  RelativeF16Bind, RelativeVec4, RelativeVec4Bind, ScoresBind, ScoresKernel, ScoresParams,
  ValuesBind, ValuesKernel, ValuesParams, probe_flash_params,
};
#[cfg(test)]
pub(super) use attention::{
  ATTENTION_FAST_LDS, AttentionFastKernel, FLASH_COOP8_LDS, FLASH_F16_LDS, FLASH_LDS, FLASH_SG_LDS,
  FlashCoop8Kernel, FlashF16W32Kernel, FlashF16W64Kernel, FlashPortableKernel, FlashSgKernel,
  PV_ACC_FK_32, PV_ACC_FK_F32, PV_ACC_RQ, PV_ACC_RR2, RELATIVE_16K_LDS, RELATIVE_F16_LDS,
  RELATIVE_LDS, Relative16kKernel, RelativeF16Kernel, RelativePortableKernel,
};
pub(super) use cohere::{
  Cohere, CohereHeadNormBind, CohereHeadNormParams, CohereQkvNormPackBind, CohereQkvNormPackParams,
  CohereSwigluRowsBind, CohereSwigluRowsParams,
};
#[cfg(test)]
pub(super) use cohere::{
  CohereHeadNormKernel, CohereHeadNormSgKernel, CohereQkvNormPackKernel, CohereQkvNormPackSgKernel,
};
pub(super) use decode::{
  Decode, DecodeAttendBind, DecodeAttendParams, DecodeCombineBind, DecodePackBind, DecodePackParams,
};
#[cfg(test)]
pub(super) use decode::{DecodeAttendSgKernel, DecodeCombineSgKernel};
pub(super) use gemm::{
  BatchCap, Cast, CastBind, CastParams, CompactReset, CompactResetKernel, Embed, EmbedBind,
  F16Rows, Gemm, GemmBind, GemmCompactParams, GemmF16CompactF16Kernel, GemmF16CompactF32Kernel,
  GemmF16CompactQ8Kernel, GemmF16Exact, GemmF16ExactF16Kernel, GemmF16ExactF32,
  GemmF16ExactF32Kernel, GemmF16ExactQ8Kernel, GemmF16F16, GemmF16F16Bind, GemmF16F16Kernel,
  GemmF16F32, GemmF16F32Bind, GemmF16F32Kernel, GemmF16Ovf, GemmF16OvfF32, GemmF16Q8,
  GemmF16Q8Bind, GemmF16Q8Kernel, GemmKernels, GemmParams, GemmTile, GemmWideKernel, GemvKernels,
  KQuant, fast_gemm_constants, fast_gemm_def, gemm_simd_source, gemm_tensor_source,
};
#[cfg(test)]
pub(super) use gemm::{
  FastRowM8, FastRowM16, GEMM_EPILOGUE, GEMM_GROUP_SUM, GEMM_GROUP_SUM_SG, GEMM_SUM64,
  GEMM_SUM64_SG, GemmFastM8F16Kernel, GemmFastM8PackedKernel, GemmFastM16W32F16Kernel,
  GemmFastM16W32PackedKernel, GemmKernel,
};
pub(super) use gemma3::{
  G3AttendBind, G3AttendParams, G3CombineBind, G3GegluBind, G3GegluParams, G3KvPackBind,
  G3KvPackParams, G3RmsAddBind, G3RmsAddParams, G3ScaleBind, G3ScaleParams, Gemma3,
};
pub(super) use gemma4::{
  G4AttendBind, G4AttendParams, G4AttendPosBind, G4GeluMulBind, G4GeluMulParams,
  G4HeadNormRowsBind, G4HeadNormRowsParams, G4PackBind, G4PackParams, G4PackRowsBind, G4PleBind,
  G4PleParams, G4RmsAddScaleBind, G4RmsAddScaleParams, Gemma4,
};
#[cfg(test)]
pub(super) use gemma4::{
  G4AttendRowsPosSgKernel, G4AttendRowsSgKernel, G4HeadNormRowsSgKernel, G4RmsAddScaleSgKernel,
};
#[cfg(test)]
pub(super) use ops_test::{
  AddInplaceBind, ArgmaxRowsBind, ArgmaxRowsKernel, ArgmaxRowsParams, CausalConv2dBind,
  CausalConv2dParams, CausalConvGluP1Bind, CausalConvGluP2Bind, CausalConvGluParams, Fddt4Bind,
  FddtBind, FddtParams, OpsTest, RelAttnStreamBind, RelAttnStreamParams, RelAttnStreamSg,
  RelAttnStreamSgBind, RelAttnStreamSgKernel, ScaleRowsBind, ShiftKvCacheBind, ShiftKvCacheParams,
};
pub(super) use qwen3_batch::{
  Q3bAttendBind, Q3bAttendParams, Q3bAttendQ8Bind, Q3bCombineBind, Q3bHeadsTpw, Q3bPackQ8Bind,
  Q3bPackQ8Params, Q3bQkvBind, Q3bQkvParams, Q3bQkvQ8Bind, Q3bRopeSpec, Qwen3Batch,
};
#[cfg(test)]
pub(super) use qwen3_batch::{
  Q3bAttendKernel, Q3bAttendQ8Kernel, Q3bAttendQ8SgKernel, Q3bAttendSgKernel, Q3bCombineSgKernel,
  Q3bPackQ8AtSgKernel, Q3bQkvNormPackQ8SgKernel, Q3bQkvNormPackSgKernel,
};
pub(super) use qwen35::{
  Q35ArgmaxBMergeBind, Q35ArgmaxBMergeParams, Q35ArgmaxBPartBind, Q35ArgmaxBPartParams,
  Q35AttendBBind, Q35AttendBParams, Q35AttendBind, Q35AttendParams, Q35AttnPrepBBind,
  Q35AttnPrepBParams, Q35AttnPrepBind, Q35AttnPrepParams, Q35BaLayout, Q35CombineBBind,
  Q35CombineBind, Q35ConvBBind, Q35ConvBParams, Q35ConvBind, Q35ConvParams, Q35CopyU32Bind,
  Q35CopyU32Params, Q35GdnPrepBind, Q35GdnPrepParams, Q35GdnRecurBBind, Q35GdnRecurBParams,
  Q35GdnRecurBind, Q35GdnRecurParams, Q35HeadCounts, Q35HeadLane, Q35HeadRope, Q35IncPosBind,
  Q35IncPosParams, Q35NormGatedBind, Q35NormGatedParams, Q35RowsReset, Qwen35,
};
#[cfg(test)]
pub(super) use qwen35::{
  Q35ArgmaxBMergeKernel, Q35ArgmaxBPartKernel, Q35AttendGatedBSgKernel, Q35AttendGatedSgKernel,
  Q35AttnPrepBSgKernel, Q35AttnPrepSgKernel, Q35CombineGatedBSgKernel, Q35CombineGatedSgKernel,
  Q35GdnPrepSgKernel, Q35GdnRecurBSgKernel, Q35GdnRecurSgKernel, Q35NormGatedSgKernel,
};
pub(super) use tiger::{
  Tiger, TigerAddPackResBind, TigerAddPackResParams, TigerAvgPool5HBind, TigerAvgPool5HParams,
  TigerAvgPoolAddHBind, TigerAvgPoolAddHParams, TigerConcatTransposeBind,
  TigerConcatTransposeParams, TigerDwConvBind, TigerDwConvFlags, TigerDwConvHBind,
  TigerDwConvParams, TigerDwImsF32Bind, TigerDwImsHBind, TigerDwImsParams, TigerDwPairBind,
  TigerDwPairHBind, TigerDwPairParams, TigerGlobLnBind, TigerGlobLnParams, TigerGlobLnToHBind,
  TigerLnAddResInplaceBind, TigerLnAddResPackBind, TigerLnAddResTransposeBind,
  TigerLnAddResTransposeParams, TigerLnResParams, TigerOutProjPostBind, TigerOutProjPostParams,
  TigerQkvPostBind, TigerQkvPostParams, TigerScatterCtxBind, TigerScatterCtxParams,
  TigerScatterFlag, TigerSoftmaxRowsBind, TigerSoftmaxRowsParams,
};
#[cfg(test)]
pub(super) use tiger::{
  TigerDwConvNormHKernel, TigerDwConvNormImsF32Kernel, TigerDwConvNormImsHKernel,
  TigerDwConvNormKernel, TigerDwConvNormPairHKernel, TigerDwConvNormPairKernel, TigerGlobLnKernel,
  TigerLnAddResInplaceKernel, TigerLnAddResPackKernel, TigerLnAddResTransposeKernel,
  TigerOutProjPostKernel, TigerQkvPostKernel, TigerQkvPostTiledKernel, TigerSoftmaxRowsKernel,
};
pub(super) use zap::{
  Im2col2dFlags, Zap, ZapColMeanBind, ZapColMeanParams, ZapConvBind, ZapConvParams, ZapDw2dBind,
  ZapDw2dParams, ZapGateBind, ZapGateParams, ZapIm2col2dBind, ZapIm2col2dParams, ZapMixNormBind,
  ZapMixNormParams, ZapRmsNormBind, ZapRmsNormParams, ZapRmsNormRowBind, ZapRopePairsBind,
  ZapRopePairsParams, ZapScale2Bind, ZapScale2Params, ZapZeroBind, ZapZeroParams,
};
#[cfg(test)]
pub(super) use zap::{ZapMixNormSgKernel, ZapRmsNormRowSgKernel, ZapRmsNormSgKernel};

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

pub(super) static HALF: Frag = Frag { src: include_str!("../wgsl/half.wgsl"), uses: &[] };
pub(super) static HALF_PACK4: Frag =
  Frag { src: include_str!("../wgsl/half_pack4.wgsl"), uses: &[] };
pub(super) static LANE_REDUCE8: Frag =
  Frag { src: include_str!("../wgsl/lane_reduce8.wgsl"), uses: &[] };
pub(super) static FLASH_SG_TILE: Frag =
  Frag { src: include_str!("../wgsl/flash_sg_tile.wgsl"), uses: &[&HALF_PACK4] };
pub(super) static STORE_FP: Frag = Frag { src: STORE_FP_SRC, uses: &[] };
pub(super) static PV_OUT: Frag = Frag { src: PV_OUT_STRUCT_SRC, uses: &[] };
pub(super) static REDUCE256: Frag = Frag { src: include_str!("reduce256.wgsl"), uses: &[] };
pub(super) static REDUCE256_SG: Frag = Frag { src: include_str!("reduce256_sg.wgsl"), uses: &[] };
pub(super) static RED128: Frag = Frag { src: "var<workgroup> red: array<f32, 128>;", uses: &[] };
pub(super) static MAX64: Frag =
  Frag { src: include_str!("max64.wgsl"), uses: &[&gemm::GEMM_RED256] };
pub(super) static MAX64_SG: Frag =
  Frag { src: include_str!("max64_sg.wgsl"), uses: &[&gemm::RED8] };
pub(super) static REDUCE128: Frag = Frag { src: include_str!("reduce128.wgsl"), uses: &[&RED128] };
pub(super) static REDUCE128_SG: Frag =
  Frag { src: include_str!("reduce128_sg.wgsl"), uses: &[&RED128] };
pub(super) static ATTEND_KEYS_CONST: Frag = Frag { src: "const KEYS: u32 = 256u;", uses: &[] };
pub(super) static KV_DOT_K: Frag = Frag { src: include_str!("kv_dot_k.wgsl"), uses: &[] };
pub(super) static KV_DOT_K_T: Frag = Frag { src: include_str!("kv_dot_k_t.wgsl"), uses: &[] };
pub(super) static KV_V_ACC: Frag = Frag { src: include_str!("kv_v_acc.wgsl"), uses: &[] };
pub(super) static LANE_PHYS: Frag = Frag { src: include_str!("lane_phys.wgsl"), uses: &[] };
pub(super) static ROW1024: Frag = Frag { src: "var<workgroup> row: array<f32, 1024>;", uses: &[] };
pub(super) static ACTIVATIONS: Frag =
  Frag { src: include_str!("../wgsl/activations.wgsl"), uses: &[] };
pub(super) static ROPE: Frag = Frag { src: include_str!("../wgsl/rope.wgsl"), uses: &[] };
pub(super) static ARGMAX: Frag = Frag { src: include_str!("../wgsl/argmax.wgsl"), uses: &[] };
pub(super) static ARGMAX_SCAN: Frag =
  Frag { src: include_str!("../wgsl/argmax_scan.wgsl"), uses: &[&ARGMAX] };
pub(super) static NORMALIZED: Frag =
  Frag { src: include_str!("../wgsl/norm_helper.wgsl"), uses: &[] };
pub(super) static CONV_GLU_ACC: Frag =
  Frag { src: include_str!("../wgsl/conv_glu_helper.wgsl"), uses: &[] };
pub(super) static HALF_DIM: Frag =
  Frag { src: "fn half(n: u32) -> u32 { return (n - 1u) / 2u + 1u; }", uses: &[] };
pub(super) static PV_ACC: Frag =
  Frag { src: include_str!("pv_acc.wgsl"), uses: &[&PV_OUT, &HALF_PACK4, &FLASH_SG_TILE] };

packed!(pub(super) Shape("shape") = SHAPE {
  heads: 0..16,
  group: 16..24,
  hd: 24..32,
});

interface! {
  /// Causal grouped-query attention over `decode.wgsl`'s F16 KV cache.
  pub(super) FlashCausal,
  FlashCausalParams {
    rows: u32,
    pos: u32,
    cols: u32,
    stride: u32,
    shape: Shape,
    scale: f32,
    kv_off: u32,
  },
  FlashCausalBind {
    q: read f32,
    kv: read u32,
    o: read_write f32,
  },
}

interface! {
  /// Row-wise in-place softmax over attention scores `[heads][t][t]`.
  pub(super) Softmax,
  SoftmaxParams { t: u32, heads: u32 },
  SoftmaxBind { s: read_write f32 },
}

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
  /// 1D conv `im2col` over `[t][ch]` padded to a multiple of 32 columns.
  pub(super) Im2col,
  Im2colParams { t: u32, ch: u32, kernel: u32, stride: u32, pad: u32 },
  Im2colBind { col_x: read f32, col_y: read_write f32 },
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
  /// Rotary embedding in place over `[rows][ch]` (`heads` = rotated heads, typically `2 * q_heads`).
  pub(super) Rotary,
  RotaryParams { rows: u32, ch: u32, head_dim: u32, rot: u32, neox: u32, heads: u32, pos: u32 },
  RotaryBind { rp_table: read f32, rp_x: read_write f32 },
}

interface! {
  /// Single-group GroupNorm in place over `[t][ch]`.
  pub(super) GroupNorm,
  GroupNormParams { t: u32, ch: u32, eps: f32 },
  GroupNormBind { gn_x: read_write f32, gn_w: read f32, gn_b: read f32 },
}

interface! {
  /// In-place SwiGLU over `[x | gate]` of width `2 * ch`.
  pub(super) Swiglu,
  SwigluParams { ch: u32 },
  SwigluBind { sw_h: read_write f32 },
}

interface! {
  /// In-place ReLU over `n` elements.
  pub(super) Relu,
  ReluParams { n: u32 },
  ReluBind { rl_x: read_write f32 },
}

interface! {
  /// Single-pass and stage-1 parallel argmax over `am_x[offset..offset + t]`.
  pub(super) Argmax,
  ArgmaxParams { t: u32, out_idx: u32, offset: u32 },
  ArgmaxBind { am_x: read f32, am_out: read_write u32 },
}

interface! {
  /// Stage-2 merge of 64 `(max_value_bits, lowest_index)` argmax pairs.
  pub(super) ArgmaxMerge,
  ArgmaxMergeParams { out_idx: u32 },
  ArgmaxMergeBind { amm_part: read u32, am_out: read_write u32 },
}

interface! {
  /// Writes submission completion mark `call` into `mk_marks[slot]` after `mk_after`.
  pub(super) Mark,
  MarkParams { slot: u32, call: u32 },
  MarkBind { mk_after: read f32, mk_marks: read_write u32 },
}

interface! {
  /// Strided 2D column copy from `cc_src` into `cc_dst`.
  pub(super) CopyCols,
  CopyColsParams { rows: u32, cols: u32, src_stride: u32, dst_stride: u32, dst_off: u32 },
  CopyColsBind { cc_src: read f32, cc_dst: read_write f32 },
}

interface! {
  /// Depthwise 3×3 stride-2 padding-1 conv + bias over a `[t][f][ch]` chunk buffer.
  pub(super) Depthwise,
  DepthwiseParams { t: u32, f: u32, ch: u32, t0: u32, rows: u32 },
  DepthwiseBind { x: read f32, w: read f32, b: read f32, y: read_write f32 },
}

interface! {
  /// Fused first 3×3 stride-2 conv (+ ReLU/SiLU) and depthwise 3×3 stride-2 conv + bias.
  pub(super) FirstDepthwise,
  FirstDepthwiseParams { t: u32, f: u32, ch: u32, t0: u32, rows: u32, silu: u32 },
  FirstDepthwiseBind {
    x: read f32,
    w: read f32,
    b: read f32,
    y: read_write f32,
    w0: read f32,
    b0: read f32,
  },
}

interface! {
  /// Transposes `[t][f][ch]` to `[t][ch * f]` starting at output row `t0`.
  pub(super) Flatten,
  FlattenParams { t: u32, f: u32, ch: u32, t0: u32 },
  FlattenBind { fl_x: read f32, fl_y: read_write f32 },
}

kernels! {
  @emit OPS_ALL;
  /// Tiled subgroup causal GQA flash attention (32×32 tiles, 8 KiB LDS, `head_dim <= 128`).
  FlashCausalKernel = "flash_causal": FlashCausal {
    body: "flash_causal.wgsl",
    uses: [HALF, HALF_PACK4, LANE_REDUCE8, FLASH_SG_TILE, STORE_FP, PV_ACC, SHAPE],
    needs: Caps::SUBGROUP,
    wg: 128,
    axis: (),
    grid: |p| [p.rows.div_ceil(32), p.shape.heads(), 1],
  }
  /// Portable row-wise softmax with shared-memory reduction.
  SoftmaxKernel = "softmax": Softmax {
    body: "softmax.wgsl",
    uses: [REDUCE256],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.t, p.heads, 1],
  }
  /// Row-wise LayerNorm with optional fused NEOX rotary output.
  pair LayerNormKernel = "layer_norm" / LayerNormSgKernel = "layer_norm_sg": LayerNorm {
    body: "layer_norm.wgsl",
    uses: [ROW1024, NORMALIZED, ROPE],
    portable: [REDUCE256],
    subgroup: [REDUCE256_SG],
    wg: 256,
    axis: (),
    grid: |p| [p.t, 1, 1],
  }
  /// Fast 4-row-per-workgroup subgroup LayerNorm (`layer_norm_fast.wgsl`).
  LayerNormFastKernel = "layer_norm_fast": LayerNorm {
    body: "layer_norm_fast.wgsl",
    uses: [NORMALIZED, ROPE],
    needs: Caps::SUBGROUP,
    wg: 128,
    axis: (),
    grid: |p| [p.t.div_ceil(4), 1, 1],
  }
  /// Portable 1D conv `im2col` padded to 32-column multiples.
  Im2colKernel = "im2col": Im2col {
    body: "im2col.wgsl",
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
    body: "conv_glu.wgsl",
    uses: [ROW1024, ACTIVATIONS, CONV_GLU_ACC],
    portable: [REDUCE256],
    subgroup: [REDUCE256_SG],
    wg: 256,
    axis: (),
    grid: |p| [p.t, 1, 1],
  }
  /// Fast 4-frame-per-workgroup subgroup Conformer conv module (`conv_glu_fast.wgsl`).
  ConvGluFastKernel = "conv_glu_fast": ConvGlu {
    body: "conv_glu_fast.wgsl",
    uses: [ACTIVATIONS, CONV_GLU_ACC],
    needs: Caps::SUBGROUP,
    wg: 128,
    axis: (),
    grid: |p| [p.t.div_ceil(4), 1, 1],
  }
  /// Portable in-place GPT-J / GPT-NeoX rotary embedding.
  RotaryKernel = "rotary": Rotary {
    body: "rotary.wgsl",
    uses: [ROPE],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [(p.heads * (p.rot / 2)).div_ceil(256), p.rows, 1],
  }
  /// Portable single-group GroupNorm.
  GroupNormKernel = "group_norm": GroupNorm {
    body: "group_norm.wgsl",
    uses: [REDUCE256],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable in-place SwiGLU.
  SwigluKernel = "swiglu": Swiglu {
    body: "swiglu.wgsl",
    uses: [ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.ch.div_ceil(256), 1, 1],
  }
  /// Portable in-place ReLU.
  ReluKernel = "relu": Relu {
    body: "relu.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.n.div_ceil(256), 1, 1],
  }
  /// Portable single-pass argmax with lowest-index tie-breaking.
  ArgmaxKernel = "argmax": Argmax {
    body: "argmax.wgsl",
    uses: [REDUCE256],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable stage-1 parallel argmax (64 workgroups).
  ArgmaxPartKernel = "argmax_part": Argmax {
    body: "argmax_part.wgsl",
    uses: [ARGMAX, ARGMAX_SCAN],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [64, 1, 1],
  }
  /// Portable stage-2 argmax merge over 64 partial pairs.
  ArgmaxMergeKernel = "argmax_merge": ArgmaxMerge {
    body: "argmax_merge.wgsl",
    uses: [ARGMAX],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable submission completion marker.
  MarkKernel = "mark": Mark {
    body: "mark.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 1,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable strided 2D column copy.
  CopyColsKernel = "copy_cols": CopyCols {
    body: "copy_cols.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.cols.div_ceil(256), p.rows, 1],
  }
  /// Portable depthwise 3×3 stride-2 padding-1 conv + bias.
  DepthwiseKernel = "depthwise": Depthwise {
    body: "depthwise.wgsl",
    uses: [HALF_DIM],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.f.saturating_sub(1) / 2 + 1, p.rows, 1],
  }
  /// Portable fused first 3×3 stride-2 conv (+ ReLU/SiLU) and depthwise 3×3 conv + bias.
  FirstDepthwiseKernel = "first_depthwise": FirstDepthwise {
    body: "first_depthwise.wgsl",
    uses: [HALF_DIM, ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| {
      let f1 = p.f.saturating_sub(1) / 2 + 1;
      [f1.saturating_sub(1) / 2 + 1, p.rows, 1]
    },
  }
  /// Portable `[t][f][ch]` to `[t][ch * f]` transpose.
  FlattenKernel = "flatten": Flatten {
    body: "flatten.wgsl",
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
  tiger::ALL,
  ops_test::ALL,
);

/// Shared explicit layouts and lazy pipeline caches for `ops` and `spatial` kernels.
pub(super) struct OpsKernels {
  pub(super) layer_norm: SgPair<LayerNormKernel, LayerNormSgKernel>,
  pub(super) im2col: OpSlot<Im2colKernel>,
  pub(super) conv_glu: SgPair<ConvGluKernel, ConvGluSgKernel>,
  pub(super) rotary: OpSlot<RotaryKernel>,
  pub(super) group_norm: OpSlot<GroupNormKernel>,
  pub(super) swiglu: OpSlot<SwigluKernel>,
  pub(super) relu: OpSlot<ReluKernel>,
  pub(super) argmax: OpSlot<ArgmaxKernel>,
  pub(super) argmax_part: OpSlot<ArgmaxPartKernel>,
  pub(super) argmax_merge: OpSlot<ArgmaxMergeKernel>,
  pub(super) mark: OpSlot<MarkKernel>,
  pub(super) copy_cols: OpSlot<CopyColsKernel>,
  pub(super) depthwise: OpSlot<DepthwiseKernel>,
  pub(super) first_depthwise: OpSlot<FirstDepthwiseKernel>,
  pub(super) flatten: OpSlot<FlattenKernel>,
}

impl OpsKernels {
  /// Allocates explicit layouts without compiling shaders; every pipeline compiles lazily on first
  /// use (or when probed at load for subgroup variants).
  pub(super) fn new(device: &wgpu::Device) -> Self {
    let argmax_abi = Abi::new(device);
    Self {
      layer_norm: SgPair::new(device),
      im2col: OpSlot::new(device),
      conv_glu: SgPair::new(device),
      rotary: OpSlot::new(device),
      group_norm: OpSlot::new(device),
      swiglu: OpSlot::new(device),
      relu: OpSlot::new(device),
      argmax: OpSlot::with_abi(argmax_abi.clone()),
      argmax_part: OpSlot::with_abi(argmax_abi),
      argmax_merge: OpSlot::new(device),
      mark: OpSlot::new(device),
      copy_cols: OpSlot::new(device),
      depthwise: OpSlot::new(device),
      first_depthwise: OpSlot::new(device),
      flatten: OpSlot::new(device),
    }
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
