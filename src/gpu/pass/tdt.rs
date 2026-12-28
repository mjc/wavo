// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::super::{Buffer, Gpu, Linear};
use super::Pass;
use crate::gpu::kernels::tdt;

fn tdt_bundle(gpu: &Gpu) -> &tdt::Tdt {
  gpu.kernels.tdt.get_or_init(|| tdt::Tdt::new(&gpu.device))
}

impl Pass<'_> {
  /// Conditionally writes Q8_0 `embed` row `st[2]` (or zeros on step 0) into `x`.
  pub(crate) fn tdt_embed(&mut self, st: &Buffer, embed: &Linear, x: &Buffer) {
    let b = tdt_bundle(self.gpu);
    let params = tdt::TdtEmbedParams { k: embed.k as u32 };
    let bind = tdt::TdtEmbedBind {
      st,
      w: embed.weight.buffer(),
      scales: embed.weight.scales().expect("TDT embed requires Q8_0"),
      x4: x,
    };
    self.run_op_slot(&b.embed, &bind, &params);
  }

  /// Conditionally computes `out = a[a_off..] · Wᵀ + (add_bias ? b : 0)` for Q8_0 `l`.
  /// `a_off` is in `f32` elements (must be a multiple of 4).
  pub(crate) fn tdt_gemv_cond(
    &mut self,
    st: &Buffer,
    (a, a_off): (&Buffer, usize),
    l: &Linear,
    out: &Buffer,
    add_bias: bool,
  ) {
    debug_assert!(a_off.is_multiple_of(4));
    let b = tdt_bundle(self.gpu);
    let params = tdt::TdtGemvCondParams {
      k: l.k as u32,
      // The predictor output can be 32-wide even when its weight storage is padded to 64.
      n: l.width() as u32,
      add_bias: add_bias as u32,
      a_off: (a_off / 4) as u32,
    };
    let bind = tdt::TdtGemvCondBind {
      st,
      a4: a,
      bias: &l.bias,
      w: l.weight.buffer(),
      scales: l.weight.scales().expect("TDT gemv requires Q8_0"),
      out,
    };
    self.run_op_slot(&b.gemv_cond, &bind, &params);
  }

  /// Conditionally updates LSTM layer `layer` in `state` and writes its new `h` to `x`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn tdt_lstm_update(
    &mut self,
    st: &Buffer,
    gx: &Buffer,
    gh: &Buffer,
    state: &Buffer,
    x: &Buffer,
    hidden: usize,
    layer: usize,
  ) {
    let b = tdt_bundle(self.gpu);
    let params = tdt::TdtLstmUpdateParams { k: hidden as u32, layer: layer as u32 };
    let bind = tdt::TdtLstmUpdateBind { st, gx, gh, state, x };
    self.run_op_slot(&b.lstm_update, &bind, &params);
  }

  /// Computes `relu(enc[st[0]] + pred) · out_wᵀ + out_b`, writing either workgroup maxima +
  /// duration logits (`write_logits == false`) or raw logits (`write_logits == true`) to `part`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn tdt_joint_out(
    &mut self,
    st: &Buffer,
    (enc, enc_stride): (&Buffer, usize),
    pred: &Buffer,
    out_w: &Linear,
    part: &Buffer,
    outputs: usize,
    write_logits: bool,
  ) {
    debug_assert!(enc_stride.is_multiple_of(4));
    let b = tdt_bundle(self.gpu);
    let params = tdt::TdtJointOutParams {
      k: out_w.k as u32,
      enc_stride: enc_stride as u32,
      write_logits: write_logits as u32,
    };
    let bind = tdt::TdtJointOutBind {
      st,
      enc4: enc,
      pred4: pred,
      bias: &out_w.bias,
      w: out_w.weight.buffer(),
      scales: out_w.weight.scales().expect("TDT joint.out requires Q8_0"),
      part,
    };
    self.run_op_slot_grid(&b.joint_out, &bind, &params, [outputs.div_ceil(8), 1, 1]);
  }

  /// Reduces token maxima in `part` and advances TDT greedy state in `st` and `out`.
  pub(crate) fn tdt_step(&mut self, st: &Buffer, part: &Buffer, out: &Buffer, tok_wgs: usize) {
    let b = tdt_bundle(self.gpu);
    let params = tdt::TdtStepParams { tok_wgs: tok_wgs as u32 };
    let bind = tdt::TdtStepBind { st, part, out };
    self.run_op_slot(&b.step, &bind, &params);
  }

  /// Picks token with a packed `Boost` automaton over raw logits in `part` and advances `st`.
  pub(crate) fn tdt_step_boost(
    &mut self,
    st: &Buffer,
    part: &Buffer,
    boost: &Buffer,
    out: &Buffer,
    classes: usize,
  ) {
    let b = tdt_bundle(self.gpu);
    let params = tdt::TdtStepBoostParams { classes: classes as u32 };
    let bind = tdt::TdtStepBoostBind { st, part, boost, out };
    self.run_op_slot(&b.step_boost, &bind, &params);
  }
}
