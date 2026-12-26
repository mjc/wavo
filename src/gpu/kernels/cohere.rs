// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Cohere Transcribe kernel interfaces, shared fragment, and lazy pipeline slots.
use super::gemm::{GEMM_SUM64, GEMM_SUM64_SG};
use super::{ACTIVATIONS, HALF, ROPE};
use crate::gpu::kernel::{Caps, Frag, OpSlot, SgPair, bundle, kernels, section};

/// Shared RMS-norm + NeoX rotary pair helper for `cohere_head_norm` and `cohere_qkv_norm_pack`.
pub(super) static COHERE_NORM_ROTATE_PAIR: Frag =
  Frag { src: section!("kernels/cohere", "cohere_norm_rotate_pair"), uses: &[&ROPE] };

kernels! {
  /// Per-head RMS norm with optional NeoX rotary embedding (`cohere_head_norm`).
  pair CohereHeadNormKernel = "cohere_head_norm" / CohereHeadNormSgKernel = "cohere_head_norm_sg": CohereHeadNorm {
    params: CohereHeadNormParams {
      stride: u32,
      first: u32,
      hd: u32,
      eps: f32,
      w_off: u32,
      pos: u32,
      mode: u32,
      split: u32,
    },
    binds: CohereHeadNormBind {
      hn_x: read_write f32,
      hn_w: read f32,
      hn_t: read f32,
    },
    body: section!("kernels/cohere", "cohere_head_norm"),
    uses: [ROPE, COHERE_NORM_ROTATE_PAIR],
    portable: [GEMM_SUM64],
    subgroup: [GEMM_SUM64_SG],
    wg: 64,
    axis: (),
    grid: |_| [1, 1, 1],
  }

  /// Fused single-token q/k RMS norm, NeoX RoPE, and F16 KV cache pack (`cohere_qkv_norm_pack`).
  pair CohereQkvNormPackKernel = "cohere_qkv_norm_pack" / CohereQkvNormPackSgKernel = "cohere_qkv_norm_pack_sg": CohereQkvNormPack {
    params: CohereQkvNormPackParams {
      heads: u32,
      kv_heads: u32,
      hd: u32,
      eps: f32,
      cols: u32,
      pos: u32,
      rope_first: u32,
      skip_norm: u32,
    },
    binds: CohereQkvNormPackBind {
      hn_x: read_write f32,
      hn_w: read f32,
      hn_t: read f32,
      qp_kv: read_write u32,
    },
    body: section!("kernels/cohere", "cohere_qkv_norm_pack"),
    uses: [HALF, ROPE, COHERE_NORM_ROTATE_PAIR],
    portable: [GEMM_SUM64],
    subgroup: [GEMM_SUM64_SG],
    wg: 64,
    axis: (),
    grid: |p| [p.heads + 2 * p.kv_heads, 1, 1],
  }

  /// Row-wise SwiGLU for split or interleaved `[x, gate]` rows (`cohere_swiglu_rows`).
  CohereSwigluRowsKernel = "cohere_swiglu_rows": CohereSwigluRows {
    params: CohereSwigluRowsParams {
      ch: u32,
      interleaved: u32,
    },
    binds: CohereSwigluRowsBind {
      sw_h: read f32,
      sw_y: read_write f32,
    },
    body: section!("kernels/cohere", "cohere_swiglu_rows"),
    uses: [ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.ch.div_ceil(256), 1, 1],
  }
}

bundle! {
  /// Shared explicit layouts and lazy pipeline caches for Cohere Transcribe kernels.
  Cohere(device; sg: bool) {
    head_norm: SgPair<CohereHeadNormKernel, CohereHeadNormSgKernel>,
    qkv_norm_pack: SgPair<CohereQkvNormPackKernel, CohereQkvNormPackSgKernel>,
    swiglu_rows: OpSlot<CohereSwigluRowsKernel>,
  }
}
