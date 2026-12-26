// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! GigaAM Zapformer kernel interfaces, packed flags, and lazy pipeline slots.

use super::gemm::{GEMM_SUM64, GEMM_SUM64_SG};
use super::{ACTIVATIONS, REDUCE_WG, REDUCE_WG_SG, ROPE};
use crate::gpu::kernel::{Caps, OpSlot, SgPair, interface, kernels, packed};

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

interface! {
  /// 3×3 2D conv `im2col` over batched images (`zap_im2col2d`).
  pub(in crate::gpu) ZapIm2col2d,
  ZapIm2col2dParams {
    t: u32,
    f: u32,
    ch: u32,
    stride: u32,
    pad_flags: Im2col2dFlags,
    cs: u32,
    fo: u32,
    width: u32,
  },
  ZapIm2col2dBind {
    ic_x: read f32,
    ic_col: read_write f32,
  },
}

interface! {
  /// Causal depthwise 3×3 ConvNeXt conv + bias (`zap_dw2d`).
  pub(in crate::gpu) ZapDw2d,
  ZapDw2dParams {
    t: u32,
    f: u32,
    ch: u32,
  },
  ZapDw2dBind {
    dw_x: read f32,
    dw_w: read f32,
    dw_b: read f32,
    dw_y: read_write f32,
  },
}

interface! {
  /// Row-wise RMS norm with optional input copy (`zap_rms_norm`).
  pub(in crate::gpu) ZapRmsNorm,
  ZapRmsNormParams {
    cols: u32,
    eps: f32,
    copy: u32,
  },
  ZapRmsNormBind {
    rn_x: read f32,
    rn_w: read f32,
    rn_y: read_write f32,
    rn_c: read_write f32,
  },
}

interface! {
  /// Single-wave `vec4` RMS norm without copy (`zap_rms_norm_row`).
  pub(in crate::gpu) ZapRmsNormRow,
  params: ZapRmsNorm,
  ZapRmsNormRowBind {
    rn_x4: read vec4<f32>,
    rn_w4: read vec4<f32>,
    rn_y4: read_write vec4<f32>,
  },
}

interface! {
  /// Layer-end residual mix, RMS norm, and bypass accumulation (`zap_mix_norm`).
  pub(in crate::gpu) ZapMixNorm,
  ZapMixNormParams {
    cols: u32,
    alpha: f32,
  },
  ZapMixNormBind {
    mx_x: read_write f32,
    mx_y: read f32,
    mx_w: read f32,
    mx_b: read f32,
    mx_byp: read_write f32,
  },
}

interface! {
  /// Strided sigmoid gate (`zap_gate`).
  pub(in crate::gpu) ZapGate,
  ZapGateParams {
    cols: u32,
    sx: u32,
    ox: u32,
    sg: u32,
    og: u32,
    so: u32,
  },
  ZapGateBind {
    gt_x: read f32,
    gt_g: read f32,
    gt_o: read_write f32,
  },
}

interface! {
  /// Conv-module weighted column mean (`zap_col_mean`).
  pub(in crate::gpu) ZapColMean,
  ZapColMeanParams {
    rows: u32,
    cols: u32,
    stride: u32,
  },
  ZapColMeanBind {
    cm_a: read f32,
    cm_w: read f32,
    cm_m: read_write f32,
  },
}

interface! {
  /// Centered depthwise conv + weighted mean + sigmoid gate + activation (`zap_conv`).
  pub(in crate::gpu) ZapConv,
  ZapConvParams {
    t: u32,
    ch: u32,
    kernel: u32,
    act: u32,
  },
  ZapConvBind {
    zc_a: read f32,
    zc_w: read f32,
    zc_b: read f32,
    zc_m: read f32,
    zc_z: read_write f32,
  },
}

interface! {
  /// Split stack input scaling (`zap_scale2`).
  pub(in crate::gpu) ZapScale2,
  ZapScale2Params {
    n: u32,
    s0: f32,
    s1: f32,
  },
  ZapScale2Bind {
    sc_h: read_write f32,
    sc_x: read_write f32,
  },
}

interface! {
  /// Range zero fill (`zap_zero`).
  pub(in crate::gpu) ZapZero,
  ZapZeroParams {
    start: u32,
    n: u32,
  },
  ZapZeroBind { zr_x: read_write f32 },
}

interface! {
  /// Interleaved rotary embedding over pairs `(2i, 2i + 1)` (`zap_rope_pairs`).
  pub(in crate::gpu) ZapRopePairs,
  ZapRopePairsParams {
    stride: u32,
    hd: u32,
    heads: u32,
  },
  ZapRopePairsBind {
    ro_t: read f32,
    ro_x: read_write f32,
  },
}

kernels! {
  /// Portable Zapformer 3×3 2D im2col (`zap_im2col2d.wgsl`).
  ZapIm2col2dKernel = "zap_im2col2d": ZapIm2col2d {
    body: "zap_im2col2d.wgsl",
    uses: [IM2COL2D_FLAGS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [(p.fo * p.width).div_ceil(256), 1, 1],
  }
  /// Portable Zapformer causal depthwise 3×3 ConvNeXt conv (`zap_dw2d.wgsl`).
  ZapDw2dKernel = "zap_dw2d": ZapDw2d {
    body: "zap_dw2d.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [(p.f * p.ch).div_ceil(256), p.t, 1],
  }
  /// Zapformer row RMS norm (`zap_rms_norm.wgsl`).
  pair ZapRmsNormKernel = "zap_rms_norm" / ZapRmsNormSgKernel = "zap_rms_norm_sg": ZapRmsNorm {
    body: "zap_rms_norm.wgsl",
    uses: [],
    portable: [REDUCE_WG],
    subgroup: [REDUCE_WG_SG],
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Zapformer single-wave vec4 RMS norm (`zap_rms_norm_row.wgsl`).
  pair ZapRmsNormRowKernel = "zap_rms_norm_row" / ZapRmsNormRowSgKernel = "zap_rms_norm_row_sg": ZapRmsNormRow {
    body: "zap_rms_norm_row.wgsl",
    uses: [],
    portable: [GEMM_SUM64],
    subgroup: [GEMM_SUM64_SG],
    wg: 64,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Zapformer layer-end mix norm (`zap_mix_norm.wgsl`).
  pair ZapMixNormKernel = "zap_mix_norm" / ZapMixNormSgKernel = "zap_mix_norm_sg": ZapMixNorm {
    body: "zap_mix_norm.wgsl",
    uses: [],
    portable: [REDUCE_WG],
    subgroup: [REDUCE_WG_SG],
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable Zapformer strided sigmoid gate (`zap_gate.wgsl`).
  ZapGateKernel = "zap_gate": ZapGate {
    body: "zap_gate.wgsl",
    uses: [ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.cols.div_ceil(256), 1, 1],
  }
  /// Portable Zapformer conv-module weighted column mean (`zap_col_mean.wgsl`).
  ZapColMeanKernel = "zap_col_mean": ZapColMean {
    body: "zap_col_mean.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.cols.div_ceil(64), 1, 1],
  }
  /// Portable Zapformer depthwise conv module (`zap_conv.wgsl`).
  ZapConvKernel = "zap_conv": ZapConv {
    body: "zap_conv.wgsl",
    uses: [ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.ch.div_ceil(256), p.t, 1],
  }
  /// Portable Zapformer split stack input scaling (`zap_scale2.wgsl`).
  ZapScale2Kernel = "zap_scale2": ZapScale2 {
    body: "zap_scale2.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| {
      let groups = p.n.div_ceil(256);
      [groups.min(65535), groups.div_ceil(65535), 1]
    },
  }
  /// Portable Zapformer range zero fill (`zap_zero.wgsl`).
  ZapZeroKernel = "zap_zero": ZapZero {
    body: "zap_zero.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.n.div_ceil(256).max(1), 1, 1],
  }
  /// Portable Zapformer interleaved rotary embedding (`zap_rope_pairs.wgsl`).
  ZapRopePairsKernel = "zap_rope_pairs": ZapRopePairs {
    body: "zap_rope_pairs.wgsl",
    uses: [ROPE],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [(p.heads * p.hd / 2).div_ceil(256), 1, 1],
  }
}

/// Shared explicit layouts and lazy pipeline caches for GigaAM Zapformer kernels.
pub(in crate::gpu) struct Zap {
  pub(in crate::gpu) sg: bool,
  pub(in crate::gpu) im2col2d: OpSlot<ZapIm2col2dKernel>,
  pub(in crate::gpu) dw2d: OpSlot<ZapDw2dKernel>,
  pub(in crate::gpu) rms_norm: SgPair<ZapRmsNormKernel, ZapRmsNormSgKernel>,
  pub(in crate::gpu) rms_norm_row: SgPair<ZapRmsNormRowKernel, ZapRmsNormRowSgKernel>,
  pub(in crate::gpu) mix_norm: SgPair<ZapMixNormKernel, ZapMixNormSgKernel>,
  pub(in crate::gpu) gate: OpSlot<ZapGateKernel>,
  pub(in crate::gpu) col_mean: OpSlot<ZapColMeanKernel>,
  pub(in crate::gpu) conv: OpSlot<ZapConvKernel>,
  pub(in crate::gpu) scale2: OpSlot<ZapScale2Kernel>,
  pub(in crate::gpu) zero: OpSlot<ZapZeroKernel>,
  pub(in crate::gpu) rope: OpSlot<ZapRopePairsKernel>,
}

impl Zap {
  /// Allocates explicit layouts without compiling shaders; pipelines compile lazily on first use.
  pub(in crate::gpu) fn new(device: &wgpu::Device, sg: bool) -> Self {
    Self {
      sg,
      im2col2d: OpSlot::new(device),
      dw2d: OpSlot::new(device),
      rms_norm: SgPair::new(device),
      rms_norm_row: SgPair::new(device),
      mix_norm: SgPair::new(device),
      gate: OpSlot::new(device),
      col_mean: OpSlot::new(device),
      conv: OpSlot::new(device),
      scale2: OpSlot::new(device),
      zero: OpSlot::new(device),
      rope: OpSlot::new(device),
    }
  }
}
