// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Gemma 3 kernel interfaces and lazy pipeline slots (all portable).
use super::{ACTIVATIONS, ATTEND_KEYS_CONST, COMBINE_WEIGHTS, GQA_ATTEND_BLOCK, HALF, REDUCE_WG};
use crate::gpu::kernel::{Caps, OpSlot, bundle, kernels, section};

kernels! {
  /// Row-wise GeGLU (`g3_geglu`).
  G3GegluKernel = "g3_geglu": G3Geglu {
    params: G3GegluParams { ch: u32 },
    binds: G3GegluBind {
      gl_up: read f32,
      gl_gate: read f32,
      gl_out: read_write f32,
    },
    body: section!("kernels/gemma3", "gemma3_geglu"),
    uses: [ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.ch.div_ceil(256), 1, 1],
  }

  /// In-place slice scaling (`g3_scale`).
  G3ScaleKernel = "g3_scale": G3Scale {
    params: G3ScaleParams {
      n: u32,
      factor: f32,
      offset: u32,
    },
    binds: G3ScaleBind { sc_x: read_write f32 },
    body: section!("kernels/gemma3", "gemma3_scale"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.n.div_ceil(256).min(65535), 1, 1],
  }

  /// Packs K and V rows into an F16 KV cache by position (`g3_kv_pack`).
  G3KvPackKernel = "g3_kv_pack": G3KvPack {
    params: G3KvPackParams {
      kv_heads: u32,
      hd: u32,
      cols: u32,
      pos: u32,
      src_row: u32,
    },
    binds: G3KvPackBind {
      kp_k: read f32,
      kp_v: read f32,
      kp_kv: read_write u32,
    },
    body: section!("kernels/gemma3", "gemma3_kv_pack"),
    uses: [HALF],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| [p.kv_heads, 1, 1],
  }

  /// Sliding-window causal GQA attention over an F16 KV cache (`g3_attend`).
  G3AttendKernel = "g3_attend": G3Attend {
    params: G3AttendParams {
      keys: u32,
      hd: u32,
      scale: f32,
      cols: u32,
      group: u32,
      first: u32,
      stride: u32,
      window: u32,
    },
    binds: G3AttendBind {
      at_q: read f32,
      at_kv: read u32,
      at_part: read_write f32,
      at_o: read_write f32,
    },
    body: section!("kernels/gemma3", "gemma3_attend"),
    uses: [ATTEND_KEYS_CONST, REDUCE_WG, GQA_ATTEND_BLOCK],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.keys.div_ceil(256), 1, 1],
  }

  /// Split-attention combine for Gemma 3 (`g3_combine`), sharing `G3AttendParams`.
  G3CombineKernel = "g3_combine": G3Combine {
    params: G3Attend,
    binds: G3CombineBind {
      cb_part: read f32,
      cb_o: read_write f32,
    },
    body: section!("kernels/gemma3", "gemma3_combine"),
    uses: [ATTEND_KEYS_CONST, REDUCE_WG, COMBINE_WEIGHTS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }

  /// In-place residual add of `RMSNorm(t, w, eps)` (`g3_rms_add`).
  G3RmsAddKernel = "g3_rms_add": G3RmsAdd {
    params: G3RmsAddParams {
      cols: u32,
      offset: u32,
      eps: f32,
    },
    binds: G3RmsAddBind {
      ra_x: read_write f32,
      ra_t: read f32,
      ra_w: read f32,
    },
    body: section!("kernels/gemma3", "gemma3_rms_add"),
    uses: [REDUCE_WG],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
}

bundle! {
  /// Shared explicit layouts and lazy pipeline caches for Gemma 3 kernels.
  Gemma3(device;) {
    geglu: OpSlot<G3GegluKernel>,
    scale: OpSlot<G3ScaleKernel>,
    kv_pack: OpSlot<G3KvPackKernel>,
    attend: OpSlot<G3AttendKernel>,
    combine: OpSlot<G3CombineKernel>,
    rms_add: OpSlot<G3RmsAddKernel>,
  }
}
