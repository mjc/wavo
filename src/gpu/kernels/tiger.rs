// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! DBS-TIGER-DnR portable FXC-safe kernel interfaces, packed flags, and lazy pipeline slots.
use super::REDUCE_WG;
use super::gemm::{GEMM_RED256, GEMM_SUM64};
use crate::gpu::kernel::{
  Abi, Caps, Frag, OpSlot, Source, bundle, interface, kernels, packed, section,
};

/// Shared Tiger scalar/vec2 helpers (Chan merge, safe sigmoid, PReLU, F16x2 pack).
pub(super) static TIGER_COMMON: Frag =
  Frag { src: section!("kernels/tiger", "tiger_common"), uses: &[&super::ACTIVATIONS] };
/// Shared workgroup Chan/Welford moment reductions parameterized by `WG`.
pub(super) static TIGER_MOMENTS: Frag =
  Frag { src: section!("kernels/tiger", "tiger_moments"), uses: &[&TIGER_COMMON] };
/// Paired equal-length Chan/Welford moment reduction parameterized by `WG`.
pub(super) static TIGER_MOMENTS_PAIR: Frag =
  Frag { src: section!("kernels/tiger", "tiger_moments_pair"), uses: &[&TIGER_MOMENTS] };
/// Shared adaptive average pool 1D source range helper.
pub(super) static TIGER_AVG_POOL: Frag =
  Frag { src: section!("kernels/tiger", "tiger_avg_pool"), uses: &[] };
/// Shared Q/K/V padding zeroer for `qkv_post` and `qkv_post_tiled`.
pub(super) static TIGER_QKV_COMMON: Frag =
  Frag { src: section!("kernels/tiger", "tiger_qkv_common"), uses: &[] };
/// Shared 64-thread LayerNorm4D(eps=1e-5) moments helper for Tiger residual kernels.
pub(super) static TIGER_LN_STATS: Frag = Frag {
  src: section!("kernels/tiger", "tiger_ln_stats"),
  uses: &[&TIGER_COMMON, &GEMM_RED256, &GEMM_SUM64],
};
/// Shared 64-thread in-place LayerNorm4D residual loop.
pub(super) static TIGER_LN_APPLY: Frag =
  Frag { src: section!("kernels/tiger", "tiger_ln_apply"), uses: &[&TIGER_LN_STATS] };
/// Shared 64-thread external-residual LayerNorm4D loop (`ln_res`).
pub(super) static TIGER_LN_APPLY_RES: Frag =
  Frag { src: section!("kernels/tiger", "tiger_ln_apply_res"), uses: &[&TIGER_LN_STATS] };
/// In-place F32 I/O hooks for `tiger_glob_ln`.
pub(super) static TIGER_GLN_IO_F32: Frag =
  Frag { src: section!("kernels/tiger", "tiger_gln_io_f32"), uses: &[&TIGER_COMMON] };
/// F32-to-packed-F16x2 I/O hooks for `tiger_glob_ln`.
pub(super) static TIGER_GLN_IO_H: Frag =
  Frag { src: section!("kernels/tiger", "tiger_gln_io_h"), uses: &[&TIGER_COMMON] };
/// F32 depthwise Conv1d I/O hooks for `tiger_dw_conv`.
pub(super) static TIGER_DW_IO_F32: Frag =
  Frag { src: section!("kernels/tiger_dw", "tiger_dw_io_f32"), uses: &[&TIGER_COMMON] };
/// Packed F16x2 depthwise Conv1d I/O hooks for `tiger_dw_conv`.
pub(super) static TIGER_DW_IO_H: Frag =
  Frag { src: section!("kernels/tiger_dw", "tiger_dw_io_h"), uses: &[&TIGER_COMMON] };
/// Shared depthwise Conv1d stats and apply passes parameterized by `TIGER_DW_IO_*`.
pub(super) static TIGER_DW_CONV: Frag =
  Frag { src: section!("kernels/tiger_dw", "tiger_dw_conv"), uses: &[] };
/// Packed F16x2 store helper for `dw_conv_norm_ims_h`.
pub(super) static TIGER_IMS_STORE_H: Frag = Frag {
  src: Source::inline("fn ims_store(idx: u32, v: vec2<f32>) { imh_out[idx] = pack_f16x2(v); }"),
  uses: &[&TIGER_COMMON],
};
/// F32 store helper for `dw_conv_norm_ims_h_f32`.
pub(super) static TIGER_IMS_STORE_F32: Frag = Frag {
  src: Source::inline("fn ims_store(idx: u32, v: vec2<f32>) { imh_out[idx] = v; }"),
  uses: &[],
};
/// F32 I/O and store helpers for `tiger_dw_conv_norm_pair`.
pub(super) static TIGER_PAIR_IO_F32: Frag =
  Frag { src: section!("kernels/tiger_dw", "tiger_dw_pair_io_f32"), uses: &[&TIGER_COMMON] };
/// Packed F16x2 I/O and store helpers for `tiger_dw_conv_norm_pair`.
pub(super) static TIGER_PAIR_IO_H: Frag =
  Frag { src: section!("kernels/tiger_dw", "tiger_dw_pair_io_h"), uses: &[&TIGER_COMMON] };

packed!(
  /// Packed `dw_conv_norm` / `dw_conv_norm_h` flags (`stride: 0..4`, `kernel: 4..8`,
  /// `has_bias: 8..9`, `do_sig: 9..10`, `do_relu: 10..11`, `skip_norm: 11..12`).
  pub(in crate::gpu) TigerDwConvFlags("tdw") = TIGER_DW_CONV_FLAGS {
    stride: 0..4,
    kernel: 4..8,
    has_bias: 8..9,
    do_sig: 9..10,
    do_relu: 10..11,
    skip_norm: 11..12,
  }
);

packed!(
  /// Packed `scatter_ctx` head offset and last-head flag (`h_off: 0..16`, `is_last: 16..17`).
  pub(in crate::gpu) TigerScatterFlag("tsc") = TIGER_SCATTER_FLAG {
    h_off: 0..16,
    is_last: 16..17,
  }
);

pub(super) const fn tiger_grid_2d(groups: u32) -> [u32; 3] {
  let x = if groups == 0 {
    1
  } else if groups > 65535 {
    65535
  } else {
    groups
  };
  let y = groups.div_ceil(65535);
  let y = if y == 0 { 1 } else { y };
  [x, y, 1]
}

interface! {
  /// Fused Q/K/V `PReLU` + `LayerNorm4D(eps=1e-5)` into padded `Q`, `K`, and transposed `V^T`.
  pub(in crate::gpu) TigerQkvPost,
  TigerQkvPostParams {
    seq_len: u32,
    other_len: u32,
    hc: u32,
    vh: u32,
    qkv_all_n: u32,
    qk_dim_p: u32,
    seq_len_k: u32,
    head_idx: u32,
  },
  TigerQkvPostBind {
    qp_in: read f32,
    qp_hp: read f32,
    qp_q: read_write f32,
    qp_k: read_write f32,
    qp_vt: read_write f32,
  },
}

kernels! {
  /// Per-sequence `GlobLN(1, c, eps)` + optional `PReLU` in place over F32 `[other, len, c]`.
  TigerGlobLnKernel = "tiger_glob_ln": TigerGlobLn {
    params: TigerGlobLnParams {
      len: u32,
      c: u32,
      eps: f32,
      do_prelu: u32,
      prelu_alpha: f32,
      other_len: u32,
    },
    binds: TigerGlobLnBind {
      gln_x: read_write f32,
      gln_w: read f32,
      gln_b: read f32,
    },
    body: section!("kernels/tiger", "tiger_glob_ln"),
    uses: [TIGER_MOMENTS, TIGER_GLN_IO_F32],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| tiger_grid_2d(p.other_len),
  }

  /// Per-sequence `GlobLN` + optional `PReLU` reading F32 and writing packed F16x2 `u32` pairs.
  TigerGlobLnToHKernel = "tiger_glob_ln_to_h": TigerGlobLnToH {
    params: TigerGlobLn,
    binds: TigerGlobLnToHBind {
      gh_x: read vec2<f32>,
      gh_w: read vec2<f32>,
      gh_b: read vec2<f32>,
      gh_out: read_write u32,
    },
    body: section!("kernels/tiger", "tiger_glob_ln"),
    uses: [TIGER_MOMENTS, TIGER_GLN_IO_H],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| tiger_grid_2d(p.other_len),
  }

  /// Adaptive average pool 1D summing 5 packed F16x2 pyramid levels into F32 output.
  TigerAvgPool5HKernel = "tiger_avg_pool5_h": TigerAvgPool5H {
    params: TigerAvgPool5HParams {
      other_len: u32,
      c: u32,
      dst_len: u32,
      len0: u32,
      len1: u32,
      len2: u32,
      len3: u32,
      len4: u32,
    },
    binds: TigerAvgPool5HBind {
      aph_s0: read u32,
      aph_s1: read u32,
      aph_s2: read u32,
      aph_s3: read u32,
      aph_s4: read u32,
      aph_out: read_write vec2<f32>,
    },
    body: section!("kernels/tiger", "tiger_avg_pool5_h"),
    uses: [TIGER_AVG_POOL],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| [(p.c / 2).div_ceil(128), p.dst_len, p.other_len],
  }

  /// Generic adaptive average pool 1D add for depth != 5 (packed F16x2 source -> F32 dst).
  TigerAvgPoolAddHKernel = "tiger_avg_pool_add_h": TigerAvgPoolAddH {
    params: TigerAvgPoolAddHParams {
      other_len: u32,
      c: u32,
      dst_len: u32,
      src_len: u32,
      overwrite: u32,
    },
    binds: TigerAvgPoolAddHBind {
      apa_src: read u32,
      apa_out: read_write vec2<f32>,
    },
    body: section!("kernels/tiger", "tiger_avg_pool_add_h"),
    uses: [TIGER_AVG_POOL],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| [(p.c / 2).div_ceil(128), p.dst_len, p.other_len],
  }

  /// Optional `concat_block` fused with `[d0, d1, d_k] -> [d1, d0, d_k]` transpose.
  TigerConcatTransposeKernel = "tiger_concat_transpose": TigerConcatTranspose {
    params: TigerConcatTransposeParams {
      d0: u32,
      d1: u32,
      d: u32,
      d_k: u32,
      prelu_alpha: f32,
      do_concat: u32,
      mix_stride: u32,
    },
    binds: TigerConcatTransposeBind {
      ct_mix: read f32,
      ct_x: read f32,
      ct_w: read f32,
      ct_b: read f32,
      ct_dst: read_write f32,
    },
    body: section!("kernels/tiger", "tiger_concat_transpose"),
    uses: [TIGER_COMMON],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.d1.div_ceil(4), p.d0, 1],
  }

  /// Residual add and stride pack from `ap_src` (`d_n`) + `ap_res` (`d_k`) -> `ap_dst` (`d_k`).
  TigerAddPackResKernel = "tiger_add_pack_res": TigerAddPackRes {
    params: TigerAddPackResParams {
      rows: u32,
      d: u32,
      d_n: u32,
      d_k: u32,
    },
    binds: TigerAddPackResBind {
      ap_src: read f32,
      ap_res: read f32,
      ap_dst: read_write f32,
    },
    body: section!("kernels/tiger", "tiger_add_pack_res"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| tiger_grid_2d(p.rows.div_ceil(4)),
  }

  /// Portable Tiger tiled Q/K/V `PReLU` + `LayerNorm4D`.
  TigerQkvPostTiledKernel = "tiger_qkv_post_tiled": TigerQkvPost {
    body: section!("kernels/tiger", "tiger_qkv_post_tiled"),
    uses: [TIGER_COMMON, TIGER_QKV_COMMON],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.seq_len.div_ceil(32), p.other_len, 1],
  }

  /// Portable Tiger generic Q/K/V `PReLU` + `LayerNorm4D`.
  TigerQkvPostKernel = "tiger_qkv_post": TigerQkvPost {
    body: section!("kernels/tiger", "tiger_qkv_post"),
    uses: [TIGER_COMMON, TIGER_QKV_COMMON],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| tiger_grid_2d((p.other_len * p.seq_len).div_ceil(64)),
  }

  /// Row softmax over `sm_s [seq_len, scores_ld]`, zeroing `[seq_len..seq_len_k)`.
  TigerSoftmaxRowsKernel = "tiger_softmax_rows": TigerSoftmaxRows {
    params: TigerSoftmaxRowsParams {
      seq_len: u32,
      scores_ld: u32,
      seq_len_k: u32,
      scale: f32,
    },
    binds: TigerSoftmaxRowsBind {
      sm_s: read_write f32,
    },
    body: section!("kernels/tiger", "tiger_softmax_rows"),
    uses: [REDUCE_WG],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.seq_len, 1, 1],
  }

  /// Scatters head context `sc_ctx [seq_len, v_dim_n]` into `sc_out [other_len, seq_len, d_k]`.
  TigerScatterCtxKernel = "tiger_scatter_ctx": TigerScatterCtx {
    params: TigerScatterCtxParams {
      seq_len: u32,
      other_len: u32,
      vh: u32,
      v_dim_n: u32,
      d_k: u32,
      head_flag: TigerScatterFlag,
      d: u32,
    },
    binds: TigerScatterCtxBind {
      sc_ctx: read f32,
      sc_out: read_write f32,
    },
    body: section!("kernels/tiger", "tiger_scatter_ctx"),
    uses: [TIGER_SCATTER_FLAG],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.seq_len.div_ceil(4), p.other_len, 1],
  }

  /// F32 depthwise `Conv1d` + optional `GlobLN` (`skip_norm` path used by `globalatt.dw`).
  TigerDwConvNormKernel = "tiger_dw_conv_norm": TigerDwConv {
    params: TigerDwConvParams {
      in_len: u32,
      c: u32,
      flags: TigerDwConvFlags,
      other_len: u32,
      eps: f32,
    },
    binds: TigerDwConvBind {
      dw_x: read f32,
      dw_w: read f32,
      dw_b: read f32,
      dw_nw: read f32,
      dw_nb: read f32,
      dw_out: read_write f32,
    },
    body: section!("kernels/tiger_dw", "tiger_dw_conv_norm"),
    uses: [TIGER_DW_CONV_FLAGS, TIGER_MOMENTS, TIGER_DW_IO_F32, TIGER_DW_CONV],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| tiger_grid_2d(p.other_len),
  }

  /// Packed F16x2 depthwise `Conv1d` + `GlobLN`.
  TigerDwConvNormHKernel = "tiger_dw_conv_norm_h": TigerDwConvH {
    params: TigerDwConv,
    binds: TigerDwConvHBind {
      dw_x: read u32,
      dw_w: read vec2<f32>,
      dw_b: read f32,
      dw_nw: read vec2<f32>,
      dw_nb: read vec2<f32>,
      dw_out: read_write u32,
    },
    body: section!("kernels/tiger_dw", "tiger_dw_conv_norm_h"),
    uses: [TIGER_DW_CONV_FLAGS, TIGER_MOMENTS, TIGER_DW_IO_H, TIGER_DW_CONV],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| tiger_grid_2d(p.other_len),
  }

  /// Fused IMS gate + val depthwise conv reading F32 input and writing packed F16x2 `u32` pairs.
  TigerDwConvNormPairKernel = "tiger_dw_conv_norm_pair": TigerDwPair {
    params: TigerDwPairParams {
      in_len: u32,
      c: u32,
      kernel: u32,
      other_len: u32,
      eps: f32,
    },
    binds: TigerDwPairBind {
      gp_x: read f32,
      gp_p: read f32,
      gp_gv: read_write u32,
    },
    body: section!("kernels/tiger_dw", "tiger_dw_conv_norm_pair"),
    uses: [TIGER_MOMENTS_PAIR, TIGER_PAIR_IO_F32],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| tiger_grid_2d(p.other_len),
  }

  /// Fused IMS gate + val depthwise conv reading packed F16x2 input and writing `vec2<u32>`.
  TigerDwConvNormPairHKernel = "tiger_dw_conv_norm_pair_h": TigerDwPairH {
    params: TigerDwPair,
    binds: TigerDwPairHBind {
      gph_x: read u32,
      gph_p: read vec2<f32>,
      gph_gv: read_write vec2<u32>,
    },
    body: section!("kernels/tiger_dw", "tiger_dw_conv_norm_pair"),
    uses: [TIGER_MOMENTS_PAIR, TIGER_PAIR_IO_H],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| tiger_grid_2d(p.other_len),
  }

  /// Fused `InjectionMultiSum` reading packed F16x2 and writing packed F16x2 output.
  TigerDwConvNormImsHKernel = "tiger_dw_conv_norm_ims_h": TigerDwImsH {
    params: TigerDwImsParams {
      loc_len: u32,
      glo_len: u32,
      c: u32,
      kernel: u32,
      other_len: u32,
      eps: f32,
    },
    binds: TigerDwImsHBind {
      dw_x: read u32,
      dw_w: read vec2<f32>,
      imh_nw: read vec2<f32>,
      imh_nb: read vec2<f32>,
      imh_gv: read vec2<u32>,
      imh_out: read_write u32,
    },
    body: section!("kernels/tiger_dw", "tiger_dw_conv_norm_ims_h"),
    uses: [TIGER_MOMENTS, TIGER_DW_IO_H, TIGER_DW_CONV, TIGER_IMS_STORE_H],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| tiger_grid_2d(p.other_len),
  }

  /// Fused `InjectionMultiSum` reading packed F16x2 and writing F32 `vec2<f32>` output.
  TigerDwConvNormImsF32Kernel = "tiger_dw_conv_norm_ims_h_f32": TigerDwImsF32 {
    params: TigerDwImsH,
    binds: TigerDwImsF32Bind {
      dw_x: read u32,
      dw_w: read vec2<f32>,
      imh_nw: read vec2<f32>,
      imh_nb: read vec2<f32>,
      imh_gv: read vec2<u32>,
      imh_out: read_write vec2<f32>,
    },
    body: section!("kernels/tiger_dw", "tiger_dw_conv_norm_ims_h"),
    uses: [TIGER_MOMENTS, TIGER_DW_IO_H, TIGER_DW_CONV, TIGER_IMS_STORE_F32],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| tiger_grid_2d(p.other_len),
  }

  /// Fused `out_proj` `PReLU` + `LayerNorm4D(eps=1e-5)` + residual add into `ln_dst`.
  TigerOutProjPostKernel = "tiger_out_proj_post": TigerOutProjPost {
    params: TigerOutProjPostParams {
      rows: u32,
      d: u32,
      d_n: u32,
      d_k: u32,
      prelu_alpha: f32,
    },
    binds: TigerOutProjPostBind {
      ln_src: read f32,
      ln_nw: read f32,
      ln_nb: read f32,
      ln_dst: read_write f32,
    },
    body: section!("kernels/tiger", "tiger_out_proj_post"),
    uses: [TIGER_LN_APPLY],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| tiger_grid_2d(p.rows),
  }

  /// `LayerNorm4D(ln_src, eps=1e-5) + ln_res` transposed `[d0, d1, d_k] -> [d1, d0, d_k]`.
  TigerLnAddResTransposeKernel = "tiger_ln_add_res_transpose": TigerLnAddResTranspose {
    params: TigerLnAddResTransposeParams {
      d0: u32,
      d1: u32,
      d: u32,
      d_k: u32,
    },
    binds: TigerLnAddResTransposeBind {
      ln_src: read f32,
      ln_res: read f32,
      ln_nw: read f32,
      ln_nb: read f32,
      ln_dst: read_write f32,
    },
    body: section!("kernels/tiger", "tiger_ln_add_res_transpose"),
    uses: [TIGER_LN_APPLY_RES],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| [p.d1, p.d0, 1],
  }

  /// In-place `ln_dst += LayerNorm4D(ln_src, eps=1e-5)`.
  TigerLnAddResInplaceKernel = "tiger_ln_add_res_inplace": TigerLnAddResInplace {
    params: TigerLnResParams {
      rows: u32,
      d: u32,
      d_k: u32,
    },
    binds: TigerLnAddResInplaceBind {
      ln_src: read f32,
      ln_nw: read f32,
      ln_nb: read f32,
      ln_dst: read_write f32,
    },
    body: section!("kernels/tiger", "tiger_ln_add_res_inplace"),
    uses: [TIGER_LN_APPLY],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| tiger_grid_2d(p.rows),
  }

  /// Final-iteration `ln_dst = ln_res + LayerNorm4D(ln_src, eps=1e-5)` packed `[rows, d]`.
  TigerLnAddResPackKernel = "tiger_ln_add_res_pack": TigerLnAddResPack {
    params: TigerLnAddResInplace,
    binds: TigerLnAddResPackBind {
      ln_src: read f32,
      ln_res: read f32,
      ln_nw: read f32,
      ln_nb: read f32,
      ln_dst: read_write f32,
    },
    body: section!("kernels/tiger", "tiger_ln_add_res_pack"),
    uses: [TIGER_LN_APPLY_RES],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| tiger_grid_2d(p.rows),
  }
}

bundle! {
  /// Shared explicit layouts and lazy pipeline caches for DBS-TIGER-DnR kernels.
  Tiger(device;) {
    @let qkv_post_abi = Abi::new(device);
    glob_ln: OpSlot<TigerGlobLnKernel>,
    glob_ln_to_h: OpSlot<TigerGlobLnToHKernel>,
    dw_conv_norm: OpSlot<TigerDwConvNormKernel>,
    dw_conv_norm_h: OpSlot<TigerDwConvNormHKernel>,
    dw_conv_norm_pair: OpSlot<TigerDwConvNormPairKernel>,
    dw_conv_norm_pair_h: OpSlot<TigerDwConvNormPairHKernel>,
    dw_conv_norm_ims_h: OpSlot<TigerDwConvNormImsHKernel>,
    dw_conv_norm_ims_f32: OpSlot<TigerDwConvNormImsF32Kernel>,
    avg_pool5_h: OpSlot<TigerAvgPool5HKernel>,
    avg_pool_add_h: OpSlot<TigerAvgPoolAddHKernel>,
    concat_transpose: OpSlot<TigerConcatTransposeKernel>,
    add_pack_res: OpSlot<TigerAddPackResKernel>,
    qkv_post: OpSlot<TigerQkvPostKernel> = OpSlot::with_abi(qkv_post_abi.clone()),
    qkv_post_tiled: OpSlot<TigerQkvPostTiledKernel> = OpSlot::with_abi(qkv_post_abi),
    softmax_rows: OpSlot<TigerSoftmaxRowsKernel>,
    scatter_ctx: OpSlot<TigerScatterCtxKernel>,
    out_proj_post: OpSlot<TigerOutProjPostKernel>,
    ln_add_res_transpose: OpSlot<TigerLnAddResTransposeKernel>,
    ln_add_res_inplace: OpSlot<TigerLnAddResInplaceKernel>,
    ln_add_res_pack: OpSlot<TigerLnAddResPackKernel>,
  }
}
