// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Gemma 3 kernel interfaces and lazy pipeline slots (all portable).

use super::{ACTIVATIONS, ATTEND_KEYS_CONST, HALF, KV_DOT_K, KV_V_ACC, REDUCE_WG};
use crate::gpu::kernel::{Caps, OpSlot, interface, kernels};

interface! {
  /// Row-wise GeGLU (`g3_geglu`).
  pub(in crate::gpu) G3Geglu,
  G3GegluParams { ch: u32 },
  G3GegluBind {
    gl_up: read f32,
    gl_gate: read f32,
    gl_out: read_write f32,
  },
}

interface! {
  /// In-place slice scaling (`g3_scale`).
  pub(in crate::gpu) G3Scale,
  G3ScaleParams {
    n: u32,
    factor: f32,
    offset: u32,
  },
  G3ScaleBind { sc_x: read_write f32 },
}

interface! {
  /// Packs K and V rows into an F16 KV cache by position (`g3_kv_pack`).
  pub(in crate::gpu) G3KvPack,
  G3KvPackParams {
    kv_heads: u32,
    hd: u32,
    cols: u32,
    pos: u32,
    src_row: u32,
  },
  G3KvPackBind {
    kp_k: read f32,
    kp_v: read f32,
    kp_kv: read_write u32,
  },
}

interface! {
  /// Sliding-window causal GQA attention over an F16 KV cache (`g3_attend`).
  pub(in crate::gpu) G3Attend,
  G3AttendParams {
    keys: u32,
    hd: u32,
    scale: f32,
    cols: u32,
    group: u32,
    first: u32,
    stride: u32,
    window: u32,
  },
  G3AttendBind {
    at_q: read f32,
    at_kv: read u32,
    at_part: read_write f32,
    at_o: read_write f32,
  },
}

interface! {
  /// Split-attention combine for Gemma 3 (`g3_combine`), sharing `G3AttendParams`.
  pub(in crate::gpu) G3Combine,
  params: G3Attend,
  G3CombineBind {
    cb_part: read f32,
    cb_o: read_write f32,
  },
}

interface! {
  /// In-place residual add of `RMSNorm(t, w, eps)` (`g3_rms_add`).
  pub(in crate::gpu) G3RmsAdd,
  G3RmsAddParams {
    cols: u32,
    offset: u32,
    eps: f32,
  },
  G3RmsAddBind {
    ra_x: read_write f32,
    ra_t: read f32,
    ra_w: read f32,
  },
}

kernels! {
  /// Portable Gemma 3 GeGLU (`gemma3_geglu.wgsl`).
  G3GegluKernel = "g3_geglu": G3Geglu {
    body: "gemma3_geglu.wgsl",
    uses: [ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.ch.div_ceil(256), 1, 1],
  }
  /// Portable Gemma 3 slice scale (`gemma3_scale.wgsl`).
  G3ScaleKernel = "g3_scale": G3Scale {
    body: "gemma3_scale.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.n.div_ceil(256).min(65535), 1, 1],
  }
  /// Portable Gemma 3 F16 KV cache packer (`gemma3_kv_pack.wgsl`).
  G3KvPackKernel = "g3_kv_pack": G3KvPack {
    body: "gemma3_kv_pack.wgsl",
    uses: [HALF],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| [p.kv_heads, 1, 1],
  }
  /// Portable Gemma 3 sliding-window GQA attention (`gemma3_attend.wgsl`).
  G3AttendKernel = "g3_attend": G3Attend {
    body: "gemma3_attend.wgsl",
    uses: [ATTEND_KEYS_CONST, REDUCE_WG, KV_DOT_K, KV_V_ACC],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.keys.div_ceil(256), 1, 1],
  }
  /// Portable Gemma 3 split-attention combine (`gemma3_combine.wgsl`).
  G3CombineKernel = "g3_combine": G3Combine {
    body: "gemma3_combine.wgsl",
    uses: [ATTEND_KEYS_CONST, REDUCE_WG],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
  /// Portable Gemma 3 in-place RMSNorm residual add (`gemma3_rms_add.wgsl`).
  G3RmsAddKernel = "g3_rms_add": G3RmsAdd {
    body: "gemma3_rms_add.wgsl",
    uses: [REDUCE_WG],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
}

/// Shared explicit layouts and lazy pipeline caches for Gemma 3 kernels.
pub(in crate::gpu) struct Gemma3 {
  pub(in crate::gpu) geglu: OpSlot<G3GegluKernel>,
  pub(in crate::gpu) scale: OpSlot<G3ScaleKernel>,
  pub(in crate::gpu) kv_pack: OpSlot<G3KvPackKernel>,
  pub(in crate::gpu) attend: OpSlot<G3AttendKernel>,
  pub(in crate::gpu) combine: OpSlot<G3CombineKernel>,
  pub(in crate::gpu) rms_add: OpSlot<G3RmsAddKernel>,
}

impl Gemma3 {
  /// Allocates explicit layouts without compiling shaders; pipelines compile lazily on first use.
  pub(in crate::gpu) fn new(device: &wgpu::Device) -> Self {
    Self {
      geglu: OpSlot::new(device),
      scale: OpSlot::new(device),
      kv_pack: OpSlot::new(device),
      attend: OpSlot::new(device),
      combine: OpSlot::new(device),
      rms_add: OpSlot::new(device),
    }
  }
}
