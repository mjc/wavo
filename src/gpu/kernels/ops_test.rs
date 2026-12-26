// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Test-only row-wise, streaming, and FDDT kernels gated behind `#[cfg(test)]` so production
//! builds compile none of them, while registering every entry in `kernels::ALL` for validation.

use super::gemm::GEMM_RED256;
use super::{ACTIVATIONS, ARGMAX, ARGMAX_SCAN, REDUCE_WG, ROW1024};
use crate::gpu::kernel::{Caps, OpSlot, interface, kernels};

interface! {
  /// Batched row-wise argmax over `am_x[row * stride .. + t]`.
  pub(in crate::gpu) ArgmaxRows,
  ArgmaxRowsParams { t: u32, stride: u32 },
  ArgmaxRowsBind { am_x: read f32, am_out: read_write u32 },
}

interface! {
  /// Frame-level diagonal FDDT over `[t][ch]` (also reused by `add_inplace` and `scale_rows`).
  pub(in crate::gpu) Fddt,
  FddtParams { t: u32, ch: u32 },
  FddtBind {
    fddt_x: read_write f32,
    fddt_w: read f32,
    fddt_b: read f32,
    fddt_m: read f32,
  },
}

interface! {
  /// Vectorized `vec4<f32>` FDDT over `[t][ch]`.
  pub(in crate::gpu) Fddt4,
  params: Fddt,
  Fddt4Bind {
    fddt_x4: read_write vec4<f32>,
    fddt_w4: read vec4<f32>,
    fddt_b4: read vec4<f32>,
    fddt_m: read f32,
  },
}

interface! {
  /// Elementwise in-place residual add over `[t][ch]`.
  pub(in crate::gpu) AddInplace,
  params: Fddt,
  AddInplaceBind { add_dst: read_write f32, add_src: read f32 },
}

interface! {
  /// Causal 3×3 stride-2 Conv2D for Parakeet streaming subsampling.
  pub(in crate::gpu) CausalConv2d,
  CausalConv2dParams {
    t: u32,
    ch: u32,
    head_dim: u32,
    kernel: u32,
    layer_norm: u32,
    stride: u32,
    pad: u32,
  },
  CausalConv2dBind {
    cc2_x: read f32,
    cc2_w: read f32,
    cc2_b: read f32,
    cc2_y: read_write f32,
  },
}

interface! {
  /// Per-frame row scaling `sr_y[t][c] = sr_x[t][c] * sr_m[t]`.
  pub(in crate::gpu) ScaleRows,
  params: Fddt,
  ScaleRowsBind { sr_x: read f32, sr_m: read f32, sr_y: read_write f32 },
}

interface! {
  /// Pass 1 of streaming causal Conformer conv module (GLU + causal depthwise 1D conv + cache).
  pub(in crate::gpu) CausalConvGluP1,
  CausalConvGluParams { t: u32, ch: u32, scale: f32, kernel: u32 },
  CausalConvGluP1Bind {
    ccg_h: read f32,
    ccg_cache: read f32,
    ccg_w: read f32,
    ccg_y_p1: read_write f32,
    ccg_cache_out_p1: read_write f32,
  },
}

interface! {
  /// Pass 2 of streaming causal Conformer conv module (in-place LayerNorm + SiLU).
  pub(in crate::gpu) CausalConvGluP2,
  params: CausalConvGluP1,
  CausalConvGluP2Bind {
    ccg_y_p2: read_write f32,
    ccg_g_p2: read f32,
    ccg_beta_p2: read f32,
  },
}

interface! {
  /// Streaming Transformer-XL relative-position attention over `[T_cache | T_q]` (`f32`).
  pub(in crate::gpu) RelAttnStream,
  RelAttnStreamParams {
    t: u32,
    ch: u32,
    head_dim: u32,
    scale: f32,
    stride: u32,
    pad: u32,
  },
  RelAttnStreamBind {
    ra_qkv: read f32,
    ra_kc: read f32,
    ra_vc: read f32,
    ra_pos: read f32,
    ra_o: read_write f32,
  },
}

interface! {
  /// Subgroup `vec4<f32>` streaming Transformer-XL relative-position attention (`head_dim = 128`).
  pub(in crate::gpu) RelAttnStreamSg,
  params: RelAttnStream,
  RelAttnStreamSgBind {
    ra_qkv: read vec4<f32>,
    ra_kc: read vec4<f32>,
    ra_vc: read vec4<f32>,
    ra_pos: read vec4<f32>,
    ra_o: read_write vec4<f32>,
  },
}

interface! {
  /// Rolling K/V cache shift + append.
  pub(in crate::gpu) ShiftKvCache,
  ShiftKvCacheParams { t: u32, ch: u32, stride: u32 },
  ShiftKvCacheBind {
    sk_qkv: read f32,
    sk_kc: read f32,
    sk_vc: read f32,
    sk_ko: read_write f32,
    sk_vo: read_write f32,
  },
}

kernels! {
  /// Portable batched row-wise argmax (`argmax_rows.wgsl`).
  ArgmaxRowsKernel = "argmax_rows": ArgmaxRows {
    body: "argmax_rows.wgsl",
    uses: [ARGMAX, ARGMAX_SCAN],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable scalar FDDT (`fddt.wgsl`).
  FddtKernel = "fddt": Fddt {
    body: "fddt.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.ch.div_ceil(256), p.t, 1],
  }
  /// Portable vectorized FDDT (`fddt4.wgsl`).
  Fddt4Kernel = "fddt4": Fddt4 {
    body: "fddt4.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| [(p.ch / 4).div_ceil(64), p.t.div_ceil(2), 1],
  }
  /// Portable in-place residual add (`add_inplace.wgsl`).
  AddInplaceKernel = "add_inplace": AddInplace {
    body: "add_inplace.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.ch.div_ceil(256), p.t, 1],
  }
  /// Portable causal 3×3 stride-2 Conv2D (`causal_conv2d.wgsl`).
  CausalConv2dKernel = "causal_conv2d": CausalConv2d {
    body: "causal_conv2d.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.pad, p.stride, 1],
  }
  /// Portable per-frame row scaling (`scale_rows.wgsl`).
  ScaleRowsKernel = "scale_rows": ScaleRows {
    body: "scale_rows.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.ch.div_ceil(256), p.t, 1],
  }
  /// Portable pass 1 of streaming causal Conformer conv module (`causal_conv_glu_p1.wgsl`).
  CausalConvGluP1Kernel = "causal_conv_glu_p1": CausalConvGluP1 {
    body: "causal_conv_glu_p1.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| [p.ch.div_ceil(64), p.t, 1],
  }
  /// Portable pass 2 of streaming causal Conformer conv module (`causal_conv_glu_p2.wgsl`).
  CausalConvGluP2Kernel = "causal_conv_glu_p2": CausalConvGluP2 {
    body: "causal_conv_glu_p2.wgsl",
    uses: [REDUCE_WG, ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.t, 1, 1],
  }
  /// Portable streaming Transformer-XL relative attention (`rel_attn_stream.wgsl`).
  RelAttnStreamKernel = "rel_attn_stream": RelAttnStream {
    body: "rel_attn_stream.wgsl",
    uses: [ROW1024, GEMM_RED256],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| [p.t, p.ch / p.head_dim, 1],
  }
  /// Subgroup `vec4<f32>` streaming Transformer-XL relative attention (`rel_attn_stream_sg.wgsl`).
  RelAttnStreamSgKernel = "rel_attn_stream_sg": RelAttnStreamSg {
    body: "rel_attn_stream_sg.wgsl",
    uses: [],
    needs: Caps::SUBGROUP,
    wg: 64,
    axis: (),
    grid: |p| [p.t.div_ceil(2), p.ch / p.head_dim, 1],
  }
  /// Portable rolling K/V cache shift + append (`shift_kv_cache.wgsl`).
  ShiftKvCacheKernel = "shift_kv_cache": ShiftKvCache {
    body: "shift_kv_cache.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.ch.div_ceil(256), p.stride, 1],
  }
}

/// Shared explicit layouts and lazy pipeline caches for test-only `ops_test` kernels.
pub(in crate::gpu) struct OpsTest {
  pub(in crate::gpu) argmax_rows: OpSlot<ArgmaxRowsKernel>,
  pub(in crate::gpu) fddt: OpSlot<FddtKernel>,
  pub(in crate::gpu) fddt4: OpSlot<Fddt4Kernel>,
  pub(in crate::gpu) add_inplace: OpSlot<AddInplaceKernel>,
  pub(in crate::gpu) causal_conv2d: OpSlot<CausalConv2dKernel>,
  pub(in crate::gpu) scale_rows: OpSlot<ScaleRowsKernel>,
  pub(in crate::gpu) causal_conv_glu_p1: OpSlot<CausalConvGluP1Kernel>,
  pub(in crate::gpu) causal_conv_glu_p2: OpSlot<CausalConvGluP2Kernel>,
  pub(in crate::gpu) rel_attn_stream: OpSlot<RelAttnStreamKernel>,
  pub(in crate::gpu) shift_kv_cache: OpSlot<ShiftKvCacheKernel>,
}

impl OpsTest {
  pub(in crate::gpu) fn new(device: &wgpu::Device) -> Self {
    Self {
      argmax_rows: OpSlot::new(device),
      fddt: OpSlot::new(device),
      fddt4: OpSlot::new(device),
      add_inplace: OpSlot::new(device),
      causal_conv2d: OpSlot::new(device),
      scale_rows: OpSlot::new(device),
      causal_conv_glu_p1: OpSlot::new(device),
      causal_conv_glu_p2: OpSlot::new(device),
      rel_attn_stream: OpSlot::new(device),
      shift_kv_cache: OpSlot::new(device),
    }
  }
}
