// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Parakeet TDT GPU-resident decoder kernel interfaces and lazy pipeline slots.
use super::ACTIVATIONS;
use super::gemm::GEMM_RED256;
use crate::gpu::kernel::{Caps, Frag, OpSlot, bundle, kernels, section};

static TDT_COMMON: Frag =
  Frag { src: section!("kernels/tdt", "tdt_common"), uses: &[&GEMM_RED256] };

kernels! {
  /// Writes Q8_0 `pred.embed` row `st[2]` (or zeros on step 0) when `st[3] != 0 && st[7] == 0`.
  TdtEmbedKernel = "tdt_embed": TdtEmbed {
    params: TdtEmbedParams {
      k: u32,
    },
    binds: TdtEmbedBind {
      st: read u32,
      w: read u32,
      scales: read u32,
      x4: read_write vec4<f32>,
    },
    body: section!("kernels/tdt", "tdt_embed"),
    uses: [TDT_COMMON],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| [(p.k / 4).div_ceil(64), 1, 1],
  }

  /// Conditional Q8_0 matvec for LSTM `Wx`/`Wh` and `joint.pred` when `st[3] != 0 && st[7] == 0`.
  TdtGemvCondKernel = "tdt_gemv_cond": TdtGemvCond {
    params: TdtGemvCondParams {
      k: u32,
      n: u32,
      add_bias: u32,
      a_off: u32,
    },
    binds: TdtGemvCondBind {
      st: read u32,
      a4: read vec4<f32>,
      bias: read f32,
      w: read u32,
      scales: read u32,
      out: read_write f32,
    },
    body: section!("kernels/tdt", "tdt_gemv_cond"),
    uses: [TDT_COMMON],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.n.div_ceil(8), 1, 1],
  }

  /// Conditional LSTM gate update when `st[3] != 0 && st[7] == 0`.
  TdtLstmUpdateKernel = "tdt_lstm_update": TdtLstmUpdate {
    params: TdtLstmUpdateParams {
      k: u32,
      layer: u32,
    },
    binds: TdtLstmUpdateBind {
      st: read u32,
      gx: read f32,
      gh: read f32,
      state: read_write f32,
      x: read_write f32,
    },
    body: section!("kernels/tdt", "tdt_lstm_update"),
    uses: [ACTIVATIONS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.k.div_ceil(256), 1, 1],
  }

  /// Fused `relu(enc[st[0]] + pred)` + Q8_0 `joint.out` + per-workgroup argmax (or raw logits).
  TdtJointOutKernel = "tdt_joint_out": TdtJointOut {
    params: TdtJointOutParams {
      k: u32,
      enc_stride: u32,
      write_logits: u32,
    },
    binds: TdtJointOutBind {
      st: read u32,
      enc4: read vec4<f32>,
      pred4: read vec4<f32>,
      bias: read f32,
      w: read u32,
      scales: read u32,
      part: read_write u32,
    },
    body: section!("kernels/tdt", "tdt_joint_out"),
    uses: [TDT_COMMON],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }

  /// Reduces token workgroup maxima and advances exact TDT greedy state.
  TdtStepKernel = "tdt_step": TdtStep {
    params: TdtStepParams {
      tok_wgs: u32,
    },
    binds: TdtStepBind {
      st: read_write u32,
      part: read u32,
      out: read_write u32,
    },
    body: section!("kernels/tdt", "tdt_step"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }

  /// Scores raw logits with a packed non-negative `Boost` automaton and advances TDT state.
  TdtStepBoostKernel = "tdt_step_boost": TdtStepBoost {
    params: TdtStepBoostParams {
      classes: u32,
    },
    binds: TdtStepBoostBind {
      st: read_write u32,
      part: read u32,
      boost: read u32,
      out: read_write u32,
    },
    body: section!("kernels/tdt", "tdt_step_boost"),
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |_| [1, 1, 1],
  }
}

bundle! {
  /// Shared explicit layouts and lazy pipeline caches for Parakeet TDT GPU decoding.
  Tdt(device;) {
    embed: OpSlot<TdtEmbedKernel>,
    gemv_cond: OpSlot<TdtGemvCondKernel>,
    lstm_update: OpSlot<TdtLstmUpdateKernel>,
    joint_out: OpSlot<TdtJointOutKernel>,
    step: OpSlot<TdtStepKernel>,
    step_boost: OpSlot<TdtStepBoostKernel>,
  }
}
