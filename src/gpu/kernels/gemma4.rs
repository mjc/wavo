// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Gemma 4 kernel interfaces, shared online-softmax attention fragment, and lazy pipeline slots.

use super::gemm::{GEMM_SUM64, GEMM_SUM64_SG};
use super::{ACTIVATIONS, MAX64, MAX64_SG, ROPE};
use crate::gpu::kernel::{Caps, Frag, OpSlot, SgPair, interface, kernels};

/// Shared online-softmax causal attention helper for `g4_attend_rows` and `g4_attend_rows_pos`.
pub(super) static G4_ATTEND_ROW: Frag = Frag { src: include_str!("g4_attend_row.wgsl"), uses: &[] };

interface! {
  /// GeGLU / PLE gate (`g4_gelu_mul`).
  pub(in crate::gpu) G4GeluMul,
  G4GeluMulParams {
    cols: u32,
    b_stride: u32,
    b_off: u32,
  },
  G4GeluMulBind {
    g4_a: read f32,
    g4_b: read f32,
    g4_o: read_write f32,
  },
}

interface! {
  /// Per-layer input mix (`g4_ple`).
  pub(in crate::gpu) G4Ple,
  G4PleParams {
    n: u32,
    tok_scale: f32,
    scale: f32,
  },
  G4PleBind {
    g4_ctx: read f32,
    g4_tok: read f32,
    g4_o: read_write f32,
  },
}

interface! {
  /// Post-norm residual add with optional output scale (`g4_rms_add_scale`).
  pub(in crate::gpu) G4RmsAddScale,
  G4RmsAddScaleParams {
    cols: u32,
    scale: f32,
    eps: f32,
  },
  G4RmsAddScaleBind {
    g4_out: read f32,
    g4_w: read f32,
    g4_x: read f32,
    g4_dst: read_write f32,
  },
}

interface! {
  /// Packs F32 K or V rows as F16 pairs into `g4_dst` (`g4_pack`).
  pub(in crate::gpu) G4Pack,
  G4PackParams {
    pairs: u32,
    src_stride: u32,
    dst_row: u32,
  },
  G4PackBind {
    g4_src: read f32,
    g4_dst: read_write u32,
  },
}

interface! {
  /// Batched F16 KV row packer reading per-lane positions from `g4_pos` (`g4_pack_rows`).
  pub(in crate::gpu) G4PackRows,
  params: G4Pack,
  G4PackRowsBind {
    g4_src: read f32,
    g4_dst: read_write u32,
    g4_pos: read u32,
  },
}

interface! {
  /// Per-head RMS norm followed by NeoX RoPE at `g4_pos[row]` (`g4_head_norm_rows`).
  pub(in crate::gpu) G4HeadNormRows,
  G4HeadNormRowsParams {
    stride: u32,
    first: u32,
    hd: u32,
    eps: f32,
    w_off: u32,
  },
  G4HeadNormRowsBind {
    g4_x: read_write f32,
    g4_w: read f32,
    g4_table: read f32,
    g4_pos: read u32,
  },
}

interface! {
  /// Causal attention over F16-packed KV caches (`g4_attend_rows`).
  pub(in crate::gpu) G4Attend,
  G4AttendParams {
    head_dim: u32,
    heads: u32,
    kv_heads: u32,
    pos: u32,
    window: u32,
    base: u32,
  },
  G4AttendBind {
    g4_q: read f32,
    g4_k: read u32,
    g4_v: read u32,
    g4_o: read_write f32,
  },
}

interface! {
  /// Batched causal attention reading per-lane positions from `g4_pos` (`g4_attend_rows_pos`).
  pub(in crate::gpu) G4AttendPos,
  params: G4Attend,
  G4AttendPosBind {
    g4_q: read f32,
    g4_k: read u32,
    g4_v: read u32,
    g4_o: read_write f32,
    g4_pos: read u32,
  },
}

kernels! {
  /// Portable Gemma 4 GeGLU / PLE gate (`g4_gelu_mul.wgsl`).
  G4GeluMulKernel = "g4_gelu_mul": G4GeluMul {
    body: "g4_gelu_mul.wgsl",
    uses: [ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.cols.div_ceil(256), 1, 1],
  }
  /// Portable Gemma 4 per-layer input mix (`g4_ple.wgsl`).
  G4PleKernel = "g4_ple": G4Ple {
    body: "g4_ple.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| {
      let groups = p.n.div_ceil(256);
      [groups.min(65535), groups.div_ceil(65535), 1]
    },
  }
  /// Gemma 4 post-norm residual add with scale (`g4_rms_add_scale.wgsl`).
  pair G4RmsAddScaleKernel = "g4_rms_add_scale" / G4RmsAddScaleSgKernel = "g4_rms_add_scale_sg": G4RmsAddScale {
    body: "g4_rms_add_scale.wgsl",
    uses: [],
    portable: [GEMM_SUM64],
    subgroup: [GEMM_SUM64_SG],
    wg: 64,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable Gemma 4 F16 KV row packer (`g4_pack.wgsl`).
  G4PackKernel = "g4_pack": G4Pack {
    body: "g4_pack.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.pairs.div_ceil(256), 1, 1],
  }
  /// Portable Gemma 4 batched F16 KV row packer (`g4_pack_rows.wgsl`).
  G4PackRowsKernel = "g4_pack_rows": G4PackRows {
    body: "g4_pack_rows.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.pairs.div_ceil(256), 1, 1],
  }
  /// Gemma 4 per-head RMS norm + NeoX RoPE (`g4_head_norm_rows.wgsl`).
  pair G4HeadNormRowsKernel = "g4_head_norm_rows" / G4HeadNormRowsSgKernel = "g4_head_norm_rows_sg": G4HeadNormRows {
    body: "g4_head_norm_rows.wgsl",
    uses: [ROPE],
    portable: [GEMM_SUM64],
    subgroup: [GEMM_SUM64_SG],
    wg: 64,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Gemma 4 causal attention (`g4_attend_rows.wgsl`).
  pair G4AttendRowsKernel = "g4_attend_rows" / G4AttendRowsSgKernel = "g4_attend_rows_sg": G4Attend {
    body: "g4_attend_rows.wgsl",
    uses: [G4_ATTEND_ROW],
    portable: [GEMM_SUM64, MAX64],
    subgroup: [GEMM_SUM64_SG, MAX64_SG],
    wg: 64,
    axis: (),
    grid: |p| [p.heads, 1, 1],
  }
  /// Gemma 4 batched causal attention (`g4_attend_rows_pos.wgsl`).
  pair G4AttendRowsPosKernel = "g4_attend_rows_pos" / G4AttendRowsPosSgKernel = "g4_attend_rows_pos_sg": G4AttendPos {
    body: "g4_attend_rows_pos.wgsl",
    uses: [G4_ATTEND_ROW],
    portable: [GEMM_SUM64, MAX64],
    subgroup: [GEMM_SUM64_SG, MAX64_SG],
    wg: 64,
    axis: (),
    grid: |p| [p.heads, 1, 1],
  }
}

/// Shared explicit layouts and lazy pipeline caches for Gemma 4 kernels.
pub(in crate::gpu) struct Gemma4 {
  pub(in crate::gpu) sg: bool,
  pub(in crate::gpu) gelu_mul: OpSlot<G4GeluMulKernel>,
  pub(in crate::gpu) ple: OpSlot<G4PleKernel>,
  pub(in crate::gpu) rms_add_scale: SgPair<G4RmsAddScaleKernel, G4RmsAddScaleSgKernel>,
  pub(in crate::gpu) pack: OpSlot<G4PackKernel>,
  pub(in crate::gpu) pack_rows: OpSlot<G4PackRowsKernel>,
  pub(in crate::gpu) head_norm_rows: SgPair<G4HeadNormRowsKernel, G4HeadNormRowsSgKernel>,
  pub(in crate::gpu) attend: SgPair<G4AttendRowsKernel, G4AttendRowsSgKernel>,
  pub(in crate::gpu) attend_pos: SgPair<G4AttendRowsPosKernel, G4AttendRowsPosSgKernel>,
}

impl Gemma4 {
  /// Allocates explicit layouts without compiling shaders; pipelines compile lazily on first use.
  pub(in crate::gpu) fn new(device: &wgpu::Device, sg: bool) -> Self {
    Self {
      sg,
      gelu_mul: OpSlot::new(device),
      ple: OpSlot::new(device),
      rms_add_scale: SgPair::new(device),
      pack: OpSlot::new(device),
      pack_rows: OpSlot::new(device),
      head_norm_rows: SgPair::new(device),
      attend: SgPair::new(device),
      attend_pos: SgPair::new(device),
    }
  }
}
