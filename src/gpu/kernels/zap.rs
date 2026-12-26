// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! GigaAM Zapformer kernel interfaces, packed flags, and lazy pipeline slots.
use super::gemm::{GEMM_SUM64, GEMM_SUM64_SG};
use super::{ACTIVATIONS, REDUCE_WG, REDUCE_WG_SG, ROPE};
use crate::gpu::kernel::{Caps, OpSlot, SgPair, bundle, kernels, packed, section};

packed!(
  /// Packed `im2col2d` padding and image flags (`pt: 0..8`, `pf: 8..15`, `transposed: 15..16`,
  /// `first: 16..32`).
  pub(in crate::gpu) Im2col2dFlags("ic") = IM2COL2D_FLAGS {
    pt: 0..8,
    pf: 8..15,
    transposed: 15..16,
    first: 16..32,
  }
);

kernels! {
  /// 3×3 2D conv `im2col` over batched images (`zap_im2col2d`).
  ZapIm2col2dKernel = "zap_im2col2d": ZapIm2col2d {
    params: ZapIm2col2dParams {
      t: u32,
      f: u32,
      ch: u32,
      stride: u32,
      pad_flags: Im2col2dFlags,
      cs: u32,
      fo: u32,
      width: u32,
    },
    binds: ZapIm2col2dBind {
      ic_x: read f32,
      ic_col: read_write f32,
    },
    body: section!("kernels/zap", "zap_im2col2d"),
    uses: [IM2COL2D_FLAGS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [(p.fo * p.width).div_ceil(256), 1, 1],
  }

  /// Causal depthwise 3×3 ConvNeXt conv + bias (`zap_dw2d`).
  ZapDw2dKernel = "zap_dw2d": ZapDw2d {
    params: ZapDw2dParams {
      t: u32,
      f: u32,
      ch: u32,
    },
    binds: ZapDw2dBind {
      dw_x: read f32,
      dw_w: read f32,
      dw_b: read f32,
      dw_y: read_write f32,
    },
    body: section!("kernels/zap", "zap_dw2d"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [(p.f * p.ch).div_ceil(256), p.t, 1],
  }

  /// Row-wise RMS norm with optional input copy (`zap_rms_norm`).
  pair ZapRmsNormKernel = "zap_rms_norm" / ZapRmsNormSgKernel = "zap_rms_norm_sg": ZapRmsNorm {
    params: ZapRmsNormParams {
      cols: u32,
      eps: f32,
      copy: u32,
    },
    binds: ZapRmsNormBind {
      rn_x: read f32,
      rn_w: read f32,
      rn_y: read_write f32,
      rn_c: read_write f32,
    },
    body: section!("kernels/zap", "zap_rms_norm"),
    uses: [],
    portable: [REDUCE_WG],
    subgroup: [REDUCE_WG_SG],
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }

  /// Single-wave `vec4` RMS norm without copy (`zap_rms_norm_row`).
  pair ZapRmsNormRowKernel = "zap_rms_norm_row" / ZapRmsNormRowSgKernel = "zap_rms_norm_row_sg": ZapRmsNormRow {
    params: ZapRmsNorm,
    binds: ZapRmsNormRowBind {
      rn_x4: read vec4<f32>,
      rn_w4: read vec4<f32>,
      rn_y4: read_write vec4<f32>,
    },
    body: section!("kernels/zap", "zap_rms_norm_row"),
    uses: [],
    portable: [GEMM_SUM64],
    subgroup: [GEMM_SUM64_SG],
    wg: 64,
    axis: (),
    grid: |_| [1, 1, 1],
  }

  /// Layer-end residual mix, RMS norm, and bypass accumulation (`zap_mix_norm`).
  pair ZapMixNormKernel = "zap_mix_norm" / ZapMixNormSgKernel = "zap_mix_norm_sg": ZapMixNorm {
    params: ZapMixNormParams {
      cols: u32,
      alpha: f32,
    },
    binds: ZapMixNormBind {
      mx_x: read_write f32,
      mx_y: read f32,
      mx_w: read f32,
      mx_b: read f32,
      mx_byp: read_write f32,
    },
    body: section!("kernels/zap", "zap_mix_norm"),
    uses: [],
    portable: [REDUCE_WG],
    subgroup: [REDUCE_WG_SG],
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }

  /// Strided sigmoid gate (`zap_gate`).
  ZapGateKernel = "zap_gate": ZapGate {
    params: ZapGateParams {
      cols: u32,
      sx: u32,
      ox: u32,
      sg: u32,
      og: u32,
      so: u32,
    },
    binds: ZapGateBind {
      gt_x: read f32,
      gt_g: read f32,
      gt_o: read_write f32,
    },
    body: section!("kernels/zap", "zap_gate"),
    uses: [ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.cols.div_ceil(256), 1, 1],
  }

  /// Conv-module weighted column mean (`zap_col_mean`).
  ZapColMeanKernel = "zap_col_mean": ZapColMean {
    params: ZapColMeanParams {
      rows: u32,
      cols: u32,
      stride: u32,
    },
    binds: ZapColMeanBind {
      cm_a: read f32,
      cm_w: read f32,
      cm_m: read_write f32,
    },
    body: section!("kernels/zap", "zap_col_mean"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.cols.div_ceil(64), 1, 1],
  }

  /// Centered depthwise conv + weighted mean + sigmoid gate + activation (`zap_conv`).
  ZapConvKernel = "zap_conv": ZapConv {
    params: ZapConvParams {
      t: u32,
      ch: u32,
      kernel: u32,
      act: u32,
    },
    binds: ZapConvBind {
      zc_a: read f32,
      zc_w: read f32,
      zc_b: read f32,
      zc_m: read f32,
      zc_z: read_write f32,
    },
    body: section!("kernels/zap", "zap_conv"),
    uses: [ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.ch.div_ceil(256), p.t, 1],
  }

  /// Split stack input scaling (`zap_scale2`).
  ZapScale2Kernel = "zap_scale2": ZapScale2 {
    params: ZapScale2Params {
      n: u32,
      s0: f32,
      s1: f32,
    },
    binds: ZapScale2Bind {
      sc_h: read_write f32,
      sc_x: read_write f32,
    },
    body: section!("kernels/zap", "zap_scale2"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| {
      let groups = p.n.div_ceil(256);
      [groups.min(65535), groups.div_ceil(65535), 1]
    },
  }

  /// Range zero fill (`zap_zero`).
  ZapZeroKernel = "zap_zero": ZapZero {
    params: ZapZeroParams {
      start: u32,
      n: u32,
    },
    binds: ZapZeroBind { zr_x: read_write f32 },
    body: section!("kernels/zap", "zap_zero"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.n.div_ceil(256).max(1), 1, 1],
  }

  /// Interleaved rotary embedding over pairs `(2i, 2i + 1)` (`zap_rope_pairs`).
  ZapRopePairsKernel = "zap_rope_pairs": ZapRopePairs {
    params: ZapRopePairsParams {
      stride: u32,
      hd: u32,
      heads: u32,
    },
    binds: ZapRopePairsBind {
      ro_t: read f32,
      ro_x: read_write f32,
    },
    body: section!("kernels/zap", "zap_rope_pairs"),
    uses: [ROPE],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [(p.heads * p.hd / 2).div_ceil(256), 1, 1],
  }
}

bundle! {
  /// Shared explicit layouts and lazy pipeline caches for GigaAM Zapformer kernels.
  Zap(device; sg: bool) {
    im2col2d: OpSlot<ZapIm2col2dKernel>,
    dw2d: OpSlot<ZapDw2dKernel>,
    rms_norm: SgPair<ZapRmsNormKernel, ZapRmsNormSgKernel>,
    rms_norm_row: SgPair<ZapRmsNormRowKernel, ZapRmsNormRowSgKernel>,
    mix_norm: SgPair<ZapMixNormKernel, ZapMixNormSgKernel>,
    gate: OpSlot<ZapGateKernel>,
    col_mean: OpSlot<ZapColMeanKernel>,
    conv: OpSlot<ZapConvKernel>,
    scale2: OpSlot<ZapScale2Kernel>,
    zero: OpSlot<ZapZeroKernel>,
    rope: OpSlot<ZapRopePairsKernel>,
  }
}
