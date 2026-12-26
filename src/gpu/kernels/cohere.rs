// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Cohere Transcribe kernel interfaces, shared fragment, and lazy pipeline slots.

use super::gemm::{GEMM_SUM64, GEMM_SUM64_SG};
use super::{ACTIVATIONS, HALF, ROPE};
use crate::gpu::kernel::{Caps, Frag, OpSlot, SgPair, interface, kernels};

/// Shared RMS-norm + NeoX rotary pair helper for `cohere_head_norm` and `cohere_qkv_norm_pack`.
pub(super) static COHERE_NORM_ROTATE_PAIR: Frag =
  Frag { src: include_str!("cohere_norm_rotate_pair.wgsl"), uses: &[&ROPE] };

interface! {
  /// Per-head RMS norm with optional NeoX rotary embedding (`cohere_head_norm`).
  pub(in crate::gpu) CohereHeadNorm,
  CohereHeadNormParams {
    stride: u32,
    first: u32,
    hd: u32,
    eps: f32,
    w_off: u32,
    pos: u32,
    mode: u32,
    split: u32,
  },
  CohereHeadNormBind {
    hn_x: read_write f32,
    hn_w: read f32,
    hn_t: read f32,
  },
}

interface! {
  /// Fused single-token q/k RMS norm, NeoX RoPE, and F16 KV cache pack (`cohere_qkv_norm_pack`).
  pub(in crate::gpu) CohereQkvNormPack,
  CohereQkvNormPackParams {
    heads: u32,
    kv_heads: u32,
    hd: u32,
    eps: f32,
    cols: u32,
    pos: u32,
    rope_first: u32,
    skip_norm: u32,
  },
  CohereQkvNormPackBind {
    hn_x: read_write f32,
    hn_w: read f32,
    hn_t: read f32,
    qp_kv: read_write u32,
  },
}

interface! {
  /// Row-wise SwiGLU for split or interleaved `[x, gate]` rows (`cohere_swiglu_rows`).
  pub(in crate::gpu) CohereSwigluRows,
  CohereSwigluRowsParams {
    ch: u32,
    interleaved: u32,
  },
  CohereSwigluRowsBind {
    sw_h: read f32,
    sw_y: read_write f32,
  },
}

kernels! {
  /// Cohere per-head RMS norm with optional NeoX RoPE (`cohere_head_norm.wgsl`).
  pair CohereHeadNormKernel = "cohere_head_norm" / CohereHeadNormSgKernel = "cohere_head_norm_sg": CohereHeadNorm {
    body: "cohere_head_norm.wgsl",
    uses: [ROPE, COHERE_NORM_ROTATE_PAIR],
    portable: [GEMM_SUM64],
    subgroup: [GEMM_SUM64_SG],
    wg: 64,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Fused q/k norm, NeoX RoPE, and F16 KV pack (`cohere_qkv_norm_pack.wgsl`).
  pair CohereQkvNormPackKernel = "cohere_qkv_norm_pack" / CohereQkvNormPackSgKernel = "cohere_qkv_norm_pack_sg": CohereQkvNormPack {
    body: "cohere_qkv_norm_pack.wgsl",
    uses: [HALF, ROPE, COHERE_NORM_ROTATE_PAIR],
    portable: [GEMM_SUM64],
    subgroup: [GEMM_SUM64_SG],
    wg: 64,
    axis: (),
    grid: |p| [p.heads + 2 * p.kv_heads, 1, 1],
  }
  /// Portable row-wise SwiGLU (`cohere_swiglu_rows.wgsl`).
  CohereSwigluRowsKernel = "cohere_swiglu_rows": CohereSwigluRows {
    body: "cohere_swiglu_rows.wgsl",
    uses: [ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.ch.div_ceil(256), 1, 1],
  }
}

/// Shared explicit layouts and lazy pipeline caches for Cohere Transcribe kernels.
pub(in crate::gpu) struct Cohere {
  pub(in crate::gpu) sg: bool,
  pub(in crate::gpu) head_norm: SgPair<CohereHeadNormKernel, CohereHeadNormSgKernel>,
  pub(in crate::gpu) qkv_norm_pack: SgPair<CohereQkvNormPackKernel, CohereQkvNormPackSgKernel>,
  pub(in crate::gpu) swiglu_rows: OpSlot<CohereSwigluRowsKernel>,
}

impl Cohere {
  /// Allocates explicit layouts without compiling shaders; pipelines compile lazily on first use.
  pub(in crate::gpu) fn new(device: &wgpu::Device, sg: bool) -> Self {
    Self {
      sg,
      head_norm: SgPair::new(device),
      qkv_norm_pack: SgPair::new(device),
      swiglu_rows: OpSlot::new(device),
    }
  }
}
