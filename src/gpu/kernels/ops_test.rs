// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Test-only row-wise, streaming, and FDDT kernels gated behind `#[cfg(test)]` so production
//! builds compile none of them, while registering every entry in `kernels::ALL` for validation.
use super::gemm::GEMM_RED256;
use super::{ACTIVATIONS, ARGMAX, ARGMAX_SCAN, REDUCE_WG, ROW1024};
use crate::gpu::kernel::{Caps, OpSlot, bundle, kernels, section};

kernels! {
  /// Batched row-wise argmax over `am_x[row * stride .. + t]`.
  ArgmaxRowsKernel = "argmax_rows": ArgmaxRows {
    params: ArgmaxRowsParams { t: u32, stride: u32 },
    binds: ArgmaxRowsBind { am_x: read f32, am_out: read_write u32 },
    body: section!("kernels/ops_test", "argmax_rows"),
    uses: [ARGMAX, ARGMAX_SCAN],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }

  /// Frame-level diagonal FDDT over `[t][ch]` (also reused by `add_inplace` and `scale_rows`).
  FddtKernel = "fddt": Fddt {
    params: FddtParams { t: u32, ch: u32 },
    binds: FddtBind {
      fddt_x: read_write f32,
      fddt_w: read f32,
      fddt_b: read f32,
      fddt_m: read f32,
    },
    body: section!("kernels/ops_test", "fddt"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.ch.div_ceil(256), p.t, 1],
  }

  /// Vectorized `vec4<f32>` FDDT over `[t][ch]`.
  Fddt4Kernel = "fddt4": Fddt4 {
    params: Fddt,
    binds: Fddt4Bind {
      fddt_x4: read_write vec4<f32>,
      fddt_w4: read vec4<f32>,
      fddt_b4: read vec4<f32>,
      fddt_m: read f32,
    },
    body: section!("kernels/ops_test", "fddt4"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| [(p.ch / 4).div_ceil(64), p.t.div_ceil(2), 1],
  }

  /// Elementwise in-place residual add over `[t][ch]`.
  AddInplaceKernel = "add_inplace": AddInplace {
    params: Fddt,
    binds: AddInplaceBind { add_dst: read_write f32, add_src: read f32 },
    body: section!("kernels/ops_test", "add_inplace"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.ch.div_ceil(256), p.t, 1],
  }

  /// Causal 3×3 stride-2 Conv2D for Parakeet streaming subsampling.
  CausalConv2dKernel = "causal_conv2d": CausalConv2d {
    params: CausalConv2dParams {
      t: u32,
      ch: u32,
      head_dim: u32,
      kernel: u32,
      layer_norm: u32,
      stride: u32,
      pad: u32,
    },
    binds: CausalConv2dBind {
      cc2_x: read f32,
      cc2_w: read f32,
      cc2_b: read f32,
      cc2_y: read_write f32,
    },
    body: section!("kernels/ops_test", "causal_conv2d"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.pad, p.stride, 1],
  }

  /// Per-frame row scaling `sr_y[t][c] = sr_x[t][c] * sr_m[t]`.
  ScaleRowsKernel = "scale_rows": ScaleRows {
    params: Fddt,
    binds: ScaleRowsBind { sr_x: read f32, sr_m: read f32, sr_y: read_write f32 },
    body: section!("kernels/ops_test", "scale_rows"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.ch.div_ceil(256), p.t, 1],
  }

  /// Pass 1 of streaming causal Conformer conv module (GLU + causal depthwise 1D conv + cache).
  CausalConvGluP1Kernel = "causal_conv_glu_p1": CausalConvGluP1 {
    params: CausalConvGluParams { t: u32, ch: u32, scale: f32, kernel: u32 },
    binds: CausalConvGluP1Bind {
      ccg_h: read f32,
      ccg_cache: read f32,
      ccg_w: read f32,
      ccg_y_p1: read_write f32,
      ccg_cache_out_p1: read_write f32,
    },
    body: section!("kernels/ops_test", "causal_conv_glu_p1"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| [p.ch.div_ceil(64), p.t, 1],
  }

  /// Pass 2 of streaming causal Conformer conv module (in-place LayerNorm + SiLU).
  CausalConvGluP2Kernel = "causal_conv_glu_p2": CausalConvGluP2 {
    params: CausalConvGluP1,
    binds: CausalConvGluP2Bind {
      ccg_y_p2: read_write f32,
      ccg_g_p2: read f32,
      ccg_beta_p2: read f32,
    },
    body: section!("kernels/ops_test", "causal_conv_glu_p2"),
    uses: [REDUCE_WG, ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.t, 1, 1],
  }

  /// Streaming Transformer-XL relative-position attention over `[T_cache | T_q]` (`f32`).
  RelAttnStreamKernel = "rel_attn_stream": RelAttnStream {
    params: RelAttnStreamParams {
      t: u32,
      ch: u32,
      head_dim: u32,
      scale: f32,
      stride: u32,
      pad: u32,
    },
    binds: RelAttnStreamBind {
      ra_qkv: read f32,
      ra_kc: read f32,
      ra_vc: read f32,
      ra_pos: read f32,
      ra_o: read_write f32,
    },
    body: section!("kernels/ops_test", "rel_attn_stream"),
    uses: [ROW1024, GEMM_RED256],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| [p.t, p.ch / p.head_dim, 1],
  }

  /// Subgroup `vec4<f32>` streaming Transformer-XL relative-position attention (`head_dim = 128`).
  RelAttnStreamSgKernel = "rel_attn_stream_sg": RelAttnStreamSg {
    params: RelAttnStream,
    binds: RelAttnStreamSgBind {
      ra_qkv: read vec4<f32>,
      ra_kc: read vec4<f32>,
      ra_vc: read vec4<f32>,
      ra_pos: read vec4<f32>,
      ra_o: read_write vec4<f32>,
    },
    body: section!("kernels/ops_test", "rel_attn_stream_sg"),
    uses: [],
    needs: Caps::SUBGROUP,
    wg: 64,
    axis: (),
    grid: |p| [p.t.div_ceil(2), p.ch / p.head_dim, 1],
  }

  /// Rolling K/V cache shift + append.
  ShiftKvCacheKernel = "shift_kv_cache": ShiftKvCache {
    params: ShiftKvCacheParams { t: u32, ch: u32, stride: u32 },
    binds: ShiftKvCacheBind {
      sk_qkv: read f32,
      sk_kc: read f32,
      sk_vc: read f32,
      sk_ko: read_write f32,
      sk_vo: read_write f32,
    },
    body: section!("kernels/ops_test", "shift_kv_cache"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.ch.div_ceil(256), p.stride, 1],
  }
}

bundle! {
  /// Shared explicit layouts and lazy pipeline caches for test-only `ops_test` kernels.
  OpsTest(device;) {
    argmax_rows: OpSlot<ArgmaxRowsKernel>,
    fddt: OpSlot<FddtKernel>,
    fddt4: OpSlot<Fddt4Kernel>,
    add_inplace: OpSlot<AddInplaceKernel>,
    causal_conv2d: OpSlot<CausalConv2dKernel>,
    scale_rows: OpSlot<ScaleRowsKernel>,
    causal_conv_glu_p1: OpSlot<CausalConvGluP1Kernel>,
    causal_conv_glu_p2: OpSlot<CausalConvGluP2Kernel>,
    rel_attn_stream: OpSlot<RelAttnStreamKernel>,
    shift_kv_cache: OpSlot<ShiftKvCacheKernel>,
  }
}
