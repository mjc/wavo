// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Gemma 4 kernel interfaces, shared online-softmax attention fragment, and lazy pipeline slots.
use super::gemm::{GEMM_SUM64, GEMM_SUM64_SG};
use super::{ACTIVATIONS, MAX64, MAX64_SG, ROPE};
use crate::gpu::kernel::{Caps, Frag, OpSlot, SgPair, bundle, kernels, section};

/// Shared online-softmax causal attention helper for `g4_attend_rows` and `g4_attend_rows_pos`.
pub(super) static G4_ATTEND_ROW: Frag =
  Frag { src: section!("kernels/gemma4", "g4_attend_row"), uses: &[] };

kernels! {
  /// GeGLU / PLE gate (`g4_gelu_mul`).
  G4GeluMulKernel = "g4_gelu_mul": G4GeluMul {
    params: G4GeluMulParams {
      cols: u32,
      b_stride: u32,
      b_off: u32,
    },
    binds: G4GeluMulBind {
      g4_a: read f32,
      g4_b: read f32,
      g4_o: read_write f32,
    },
    body: section!("kernels/gemma4", "g4_gelu_mul"),
    uses: [ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.cols.div_ceil(256), 1, 1],
  }

  /// Per-layer input mix (`g4_ple`).
  G4PleKernel = "g4_ple": G4Ple {
    params: G4PleParams {
      n: u32,
      tok_scale: f32,
      scale: f32,
    },
    binds: G4PleBind {
      g4_ctx: read f32,
      g4_tok: read f32,
      g4_o: read_write f32,
    },
    body: section!("kernels/gemma4", "g4_ple"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| {
      let groups = p.n.div_ceil(256);
      [groups.min(65535), groups.div_ceil(65535), 1]
    },
  }

  /// Post-norm residual add with optional output scale (`g4_rms_add_scale`).
  pair G4RmsAddScaleKernel = "g4_rms_add_scale" / G4RmsAddScaleSgKernel = "g4_rms_add_scale_sg": G4RmsAddScale {
    params: G4RmsAddScaleParams {
      cols: u32,
      scale: f32,
      eps: f32,
    },
    binds: G4RmsAddScaleBind {
      g4_out: read f32,
      g4_w: read f32,
      g4_x: read f32,
      g4_dst: read_write f32,
    },
    body: section!("kernels/gemma4", "g4_rms_add_scale"),
    uses: [],
    portable: [GEMM_SUM64],
    subgroup: [GEMM_SUM64_SG],
    wg: 64,
    axis: (),
    grid: |_| [1, 1, 1],
  }

  /// Packs F32 K or V rows as F16 pairs into `g4_dst` (`g4_pack`).
  G4PackKernel = "g4_pack": G4Pack {
    params: G4PackParams {
      pairs: u32,
      src_stride: u32,
      dst_row: u32,
    },
    binds: G4PackBind {
      g4_src: read f32,
      g4_dst: read_write u32,
    },
    body: section!("kernels/gemma4", "g4_pack"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.pairs.div_ceil(256), 1, 1],
  }

  /// Batched F16 KV row packer reading per-lane positions from `g4_pos` (`g4_pack_rows`).
  G4PackRowsKernel = "g4_pack_rows": G4PackRows {
    params: G4Pack,
    binds: G4PackRowsBind {
      g4_src: read f32,
      g4_dst: read_write u32,
      g4_pos: read u32,
    },
    body: section!("kernels/gemma4", "g4_pack_rows"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.pairs.div_ceil(256), 1, 1],
  }

  /// Per-head RMS norm followed by NeoX RoPE at `g4_pos[row]` (`g4_head_norm_rows`).
  pair G4HeadNormRowsKernel = "g4_head_norm_rows" / G4HeadNormRowsSgKernel = "g4_head_norm_rows_sg": G4HeadNormRows {
    params: G4HeadNormRowsParams {
      stride: u32,
      first: u32,
      hd: u32,
      eps: f32,
      w_off: u32,
    },
    binds: G4HeadNormRowsBind {
      g4_x: read_write f32,
      g4_w: read f32,
      g4_table: read f32,
      g4_pos: read u32,
    },
    body: section!("kernels/gemma4", "g4_head_norm_rows"),
    uses: [ROPE],
    portable: [GEMM_SUM64],
    subgroup: [GEMM_SUM64_SG],
    wg: 64,
    axis: (),
    grid: |_| [1, 1, 1],
  }

  /// Causal attention over F16-packed KV caches (`g4_attend_rows`).
  pair G4AttendRowsKernel = "g4_attend_rows" / G4AttendRowsSgKernel = "g4_attend_rows_sg": G4Attend {
    params: G4AttendParams {
      head_dim: u32,
      heads: u32,
      kv_heads: u32,
      pos: u32,
      window: u32,
      base: u32,
    },
    binds: G4AttendBind {
      g4_q: read f32,
      g4_k: read u32,
      g4_v: read u32,
      g4_o: read_write f32,
    },
    body: section!("kernels/gemma4", "g4_attend_rows"),
    uses: [G4_ATTEND_ROW],
    portable: [GEMM_SUM64, MAX64],
    subgroup: [GEMM_SUM64_SG, MAX64_SG],
    wg: 64,
    axis: (),
    grid: |p| [p.heads, 1, 1],
  }

  /// Batched causal attention reading per-lane positions from `g4_pos` (`g4_attend_rows_pos`).
  pair G4AttendRowsPosKernel = "g4_attend_rows_pos" / G4AttendRowsPosSgKernel = "g4_attend_rows_pos_sg": G4AttendPos {
    params: G4Attend,
    binds: G4AttendPosBind {
      g4_q: read f32,
      g4_k: read u32,
      g4_v: read u32,
      g4_o: read_write f32,
      g4_pos: read u32,
    },
    body: section!("kernels/gemma4", "g4_attend_rows_pos"),
    uses: [G4_ATTEND_ROW],
    portable: [GEMM_SUM64, MAX64],
    subgroup: [GEMM_SUM64_SG, MAX64_SG],
    wg: 64,
    axis: (),
    grid: |p| [p.heads, 1, 1],
  }
}

bundle! {
  /// Shared explicit layouts and lazy pipeline caches for Gemma 4 kernels.
  Gemma4(device; sg: bool) {
    gelu_mul: OpSlot<G4GeluMulKernel>,
    ple: OpSlot<G4PleKernel>,
    rms_add_scale: SgPair<G4RmsAddScaleKernel, G4RmsAddScaleSgKernel>,
    pack: OpSlot<G4PackKernel>,
    pack_rows: OpSlot<G4PackRowsKernel>,
    head_norm_rows: SgPair<G4HeadNormRowsKernel, G4HeadNormRowsSgKernel>,
    attend: SgPair<G4AttendRowsKernel, G4AttendRowsSgKernel>,
    attend_pos: SgPair<G4AttendRowsPosKernel, G4AttendRowsPosSgKernel>,
  }
}
