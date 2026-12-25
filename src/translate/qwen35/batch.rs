// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use std::sync::PoisonError;

use super::super::lanes;
use super::gpu::{
  GpuBatchBuffers, GpuLayerKind, GpuModel, batch_lanes, cap_lanes_for_binding, decode_ahead,
};
use crate::error::Result;
use crate::gpu::{
  Api, Buffer, DeviceKind, Epilogue, GemvRmsArgs, Gpu, Groups, Pass, Q35ArgmaxArgs, Q35AttendArgs,
  Q35AttnPrepArgs, Q35AttnPrepAt, Q35BatchLanes, Q35ConvArgs, Q35ConvAt, Q35GdnArgs, Q35GdnAt,
  Q35LaneMask, Q35LaneSlice, RmsNormArgs, StackedOut, attend_len,
};
use crate::lanes::{
  ActiveLane, BatchPlan, LaneMask, LaneScheduler, SpeculativeLoop, drive_speculative, sort_lpt,
};

pub(crate) struct BatchedStep<'a> {
  pub(crate) rows: usize,
  pub(crate) token: (&'a Buffer, usize),
  pub(crate) pos_buf: &'a Buffer,
  pub(crate) max_n: usize,
  pub(crate) active_mask: u32,
  pub(crate) lane_map: u32,
  pub(crate) out: (&'a Buffer, usize),
}

struct RefillTarget<'a> {
  gpu: &'a Gpu,
  batched: &'a GpuBatchBuffers,
  id_buf: &'a Buffer,
  read_pre: &'a Buffer,
  pre_groups: &'a mut Groups,
}

struct RefillScratch<'a> {
  fill_ranges: &'a mut Vec<(usize, usize, usize)>,
  fill_zero: &'a mut Vec<usize>,
  fill_ids: &'a mut Vec<f32>,
}

impl GpuModel {
  /// Records one batched decode step for `rows` active rows, mapping compact row `i` to the
  /// `i`-th set bit of `lane_map`, reading input token IDs from `token_ids[token_off..token_off +
  /// rows]`, per-lane positions from `pos_buf`, and writing each active row's argmax token ID into
  /// `out_ids[out_off + i]`.
  pub fn record_step_batched_mapped(
    &self,
    p: &mut Pass,
    b: &GpuBatchBuffers,
    step: BatchedStep<'_>,
  ) {
    let BatchedStep {
      rows,
      token: (token_ids, token_off),
      pos_buf,
      max_n,
      active_mask,
      lane_map,
      out: (out_ids, out_off),
    } = step;
    let c = &self.cfg;
    let ba_off = c.qkvz_dim();
    p.embed_rows(&self.embed, &b.zeros, (&b.x, 0), (token_ids, token_off), rows, 0);
    for l in &self.layers {
      match &l.kind {
        GpuLayerKind::Recurrent(r) => {
          let (conv_state, ssm_state) = &b.recr[r.state_idx];
          p.gemv_batch_rms_stacked(
            &b.x,
            &l.norm_attn,
            &r.qkvz,
            StackedOut { dst: &b.qkvz, scratch: &b.qkv_scratch, stride: self.qkvz_stride, rows },
            c.rms_eps,
          );
          p.q35_conv_silu_b(
            &b.qkvz,
            &r.conv_w,
            conv_state,
            &b.qkv_conv,
            Q35ConvArgs {
              rows,
              conv_dim: c.conv_dim(),
              conv_k: c.conv_k,
              in_stride: self.qkvz_stride,
            },
            Q35LaneMask { active_mask, lane_map },
          );
          p.q35_gdn_prep_at(
            &b.qkv_conv,
            &b.qkvz,
            &r.dt_a,
            rows,
            [c.conv_dim(), c.num_k_heads, c.head_k_dim, c.num_v_heads, self.qkvz_stride, ba_off],
            c.rms_eps,
          );
          p.q35_gdn_recur_b(
            &b.qkv_conv,
            &b.qkvz,
            ssm_state,
            &b.att,
            Q35GdnArgs {
              rows,
              dims: [
                c.conv_dim(),
                c.num_k_heads,
                c.head_k_dim,
                c.num_v_heads,
                self.qkvz_stride,
                ba_off,
              ],
            },
            Q35LaneMask { active_mask, lane_map },
          );
          p.q35_norm_gated(
            &b.att,
            &b.qkvz,
            &r.ssm_norm,
            rows,
            [c.num_v_heads, c.head_k_dim, self.qkvz_stride, c.conv_dim()],
            c.rms_eps,
          );
          p.gemv_batch(&b.att, &r.ssm_out, &b.x, rows, Epilogue::Residual(1.0));
        }
        GpuLayerKind::FullAttn(a) => {
          let cache = &b.kv[a.state_idx];
          p.gemv_batch_rms_stacked(
            &b.x,
            &l.norm_attn,
            &a.qkv,
            StackedOut {
              dst: &b.qkvz,
              scratch: &b.qkv_scratch,
              stride: self.attn_qkv_stride,
              rows,
            },
            c.rms_eps,
          );
          let lanes = Q35BatchLanes { pos_buf, active_mask, lane_map };
          p.q35_attn_prep_b(
            &b.qkvz,
            &a.heads,
            &b.rope,
            cache,
            lanes,
            Q35AttnPrepArgs {
              rows,
              dims: [c.heads, c.kv_heads, c.hd, c.rope_dim, b.cols, self.attn_qkv_stride],
              eps: c.rms_eps,
            },
          );
          let group = c.heads / c.kv_heads;
          p.q35_attend_gated_b(
            &b.qkvz,
            cache,
            &b.part,
            &b.att,
            lanes,
            Q35AttendArgs {
              cache: [max_n, b.cols, self.attn_qkv_stride],
              heads: [c.heads, c.hd, group],
              rows,
            },
          );
          p.gemv_batch(&b.att, &a.out, &b.x, rows, Epilogue::Residual(1.0));
        }
      }
      p.gemv_batch_rms(
        &b.x,
        &l.norm_ffn,
        &l.up,
        &b.f,
        rows,
        GemvRmsArgs { eps: c.rms_eps, swiglu: true },
      );
      p.gemv_batch(&b.f, &l.down, &b.x, rows, Epilogue::Residual(1.0));
    }
    p.rms_norm(&b.x, &self.norm, &b.y, None, RmsNormArgs { rows, cols: c.d, eps: c.rms_eps });
    let head = self.lm_head.as_ref().unwrap_or(&self.embed);
    p.gemv_batch(&b.y, head, &b.logits, rows, Epilogue::Bias);
    p.q35_argmax_b(
      &b.logits,
      &b.argmax_scratch,
      out_ids,
      Q35ArgmaxArgs { batch: rows, n: c.vocab_size, stride: head.width(), out_off, active_mask },
    );
  }

  /// Records a single packed, lane-isolated prefill across all prompts (`ranges` holds
  /// `(lane, start_row, len)` for non-empty prefixes; `zero_lanes` holds lanes with 0 prefix
  /// tokens that still need zeroed recurrent state). All linear projections, norms, and SwiGLU run
  /// once across `total_rows` while conv/GDN/attention write directly into each lane's batch slot.
  fn record_packed_prefill(
    &self,
    p: &mut Pass,
    b: &GpuBatchBuffers,
    id_buf: &Buffer,
    total_rows: usize,
    ranges: &[(usize, usize, usize)],
    zero_lanes: &[usize],
  ) {
    let c = &self.cfg;
    let conv_len = c.conv_dim() * (c.conv_k - 1);
    let ssm_len = c.num_v_heads * c.head_k_dim * c.head_k_dim;
    if total_rows > 0 {
      p.embed_rows(&self.embed, &b.zeros, (&b.x, 0), (id_buf, 0), total_rows, 0);
    }
    p.layers_range(self.layers.len(), |p, li| {
      let l = &self.layers[li];
      if total_rows == 0 {
        if let GpuLayerKind::Recurrent(r) = &l.kind {
          let (dc, ds) = &b.recr[r.state_idx];
          for &lane in zero_lanes {
            p.zero(dc, lane * conv_len, conv_len);
            p.zero(ds, lane * ssm_len, ssm_len);
          }
        }
        return &b.x;
      }
      p.rms_norm(
        &b.x,
        &l.norm_attn,
        &b.y,
        None,
        RmsNormArgs { rows: total_rows, cols: c.d, eps: c.rms_eps },
      );
      match &l.kind {
        GpuLayerKind::Recurrent(r) => {
          let (conv_state, ssm_state) = &b.recr[r.state_idx];
          let ba_off = c.qkvz_dim();
          p.gemm_stacked(
            &b.y,
            &r.qkvz,
            StackedOut {
              dst: &b.qkvz,
              scratch: &b.qkv_scratch,
              stride: self.qkvz_stride,
              rows: total_rows,
            },
            Epilogue::Bias,
          );
          for &lane in zero_lanes {
            p.zero(conv_state, lane * conv_len, conv_len);
            p.zero(ssm_state, lane * ssm_len, ssm_len);
          }
          for &(lane, start, len) in ranges {
            p.q35_conv_silu_at(
              &b.qkvz,
              &r.conv_w,
              conv_state,
              &b.qkv_conv,
              Q35ConvArgs {
                rows: len,
                conv_dim: c.conv_dim(),
                conv_k: c.conv_k,
                in_stride: self.qkvz_stride,
              },
              Q35ConvAt { start_row: start, state_off: lane * conv_len, reset: true },
            );
          }
          p.q35_gdn_prep_at(
            &b.qkv_conv,
            &b.qkvz,
            &r.dt_a,
            total_rows,
            [c.conv_dim(), c.num_k_heads, c.head_k_dim, c.num_v_heads, self.qkvz_stride, ba_off],
            c.rms_eps,
          );
          for &(lane, start, len) in ranges {
            p.q35_gdn_recur_at(
              &b.qkv_conv,
              &b.qkvz,
              ssm_state,
              &b.att,
              Q35GdnArgs {
                rows: len,
                dims: [
                  c.conv_dim(),
                  c.num_k_heads,
                  c.head_k_dim,
                  c.num_v_heads,
                  self.qkvz_stride,
                  ba_off,
                ],
              },
              Q35GdnAt { start_row: start, lane, reset: true },
            );
          }
          p.q35_norm_gated(
            &b.att,
            &b.qkvz,
            &r.ssm_norm,
            total_rows,
            [c.num_v_heads, c.head_k_dim, self.qkvz_stride, c.conv_dim()],
            c.rms_eps,
          );
          p.gemm(&b.att, &r.ssm_out, &b.x, total_rows, Epilogue::Residual(1.0));
        }
        GpuLayerKind::FullAttn(a) => {
          let cache = &b.kv[a.state_idx];
          let group = c.heads / c.kv_heads;
          p.gemm_stacked(
            &b.y,
            &a.qkv,
            StackedOut {
              dst: &b.qkvz,
              scratch: &b.qkv_scratch,
              stride: self.attn_qkv_stride,
              rows: total_rows,
            },
            Epilogue::Bias,
          );
          for &(lane, start, len) in ranges {
            p.q35_attn_prep_at(
              &b.qkvz,
              &a.heads,
              &b.rope,
              cache,
              Q35AttnPrepAt { pos: 0, start_row: start, lane },
              Q35AttnPrepArgs {
                rows: len,
                dims: [c.heads, c.kv_heads, c.hd, c.rope_dim, b.cols, self.attn_qkv_stride],
                eps: c.rms_eps,
              },
            );
            p.q35_attend_gated_at(
              &b.qkvz,
              cache,
              (&b.part, b.part_len),
              &b.att,
              Q35AttendArgs {
                cache: [len, b.cols, self.attn_qkv_stride],
                heads: [c.heads, c.hd, group],
                rows: len,
              },
              Q35LaneSlice { start_row: start, lane },
            );
          }
          p.gemm(&b.att, &a.out, &b.x, total_rows, Epilogue::Residual(1.0));
        }
      }
      p.rms_norm(
        &b.x,
        &l.norm_ffn,
        &b.y,
        None,
        RmsNormArgs { rows: total_rows, cols: c.d, eps: c.rms_eps },
      );
      p.gemm(&b.y, &l.up, &b.h, total_rows, Epilogue::Bias);
      p.swiglu_rows_layout(&b.h, &b.f, total_rows, c.d_ff, true);
      p.gemm(&b.f, &l.down, &b.x, total_rows, Epilogue::Residual(1.0));
      &b.x
    });
  }

  /// Generates up to `max_new` tokens for up to 32 independent prompts in parallel on GPU.
  /// All prompts are prefilled together in one packed, lane-isolated pass directly into the flat
  /// batch state/KV buffers (reading quantized weights once instead of once per prompt), then
  /// decoded step-by-step in lockstep with independent per-lane EOS stopping.
  #[cfg(test)]
  pub fn generate_batch(
    &self,
    gpu: &Gpu,
    prompts: &[&[u32]],
    max_new: usize,
    is_stop: impl Fn(u32) -> bool,
    table: &[f32],
  ) -> Result<Vec<Vec<u32>>> {
    let caps = vec![max_new; prompts.len()];
    let max_lanes = prompts.len().clamp(1, 32);
    self.generate_batch_stream(gpu, prompts, &caps, max_lanes, is_stop, table)
  }

  fn refill_lanes(
    &self,
    target: RefillTarget<'_>,
    prompts: &[&[u32]],
    max_new_per_prompt: &[usize],
    cols: usize,
    sched: &mut LaneScheduler<ActiveLane>,
    scratch: RefillScratch<'_>,
  ) -> Result<bool> {
    let RefillTarget { gpu, batched, id_buf, read_pre, pre_groups } = target;
    let RefillScratch { fill_ranges, fill_zero, fill_ids } = scratch;
    fill_ranges.clear();
    fill_zero.clear();
    fill_ids.clear();
    let filled = sched.refill(|lane, oi| {
      let prompt = prompts[oi];
      let limit = max_new_per_prompt[oi].min(cols.saturating_sub(prompt.len()));
      if prompt.is_empty() || prompt.len() >= cols || limit == 0 {
        return None;
      }
      let last_slot = prompt.len() - 1;
      if last_slot > 0 {
        let start = fill_ids.len();
        fill_ids.extend(prompt[..last_slot].iter().map(|&id| f32::from_bits(id)));
        fill_ranges.push((lane, start, last_slot));
      } else {
        fill_zero.push(lane);
      }
      Some(ActiveLane { item: oi, cur_tok: prompt[last_slot], pos: last_slot, limit })
    });
    let refilled = !filled.is_empty();
    if refilled {
      let total_rows = fill_ids.len();
      if !fill_ids.is_empty() {
        gpu.write(id_buf, fill_ids);
      }
      let mark = if total_rows > 0 {
        &batched.x
      } else {
        batched.recr.last().map(|(_, s)| s).unwrap_or(&batched.x)
      };
      let _ = gpu.run(pre_groups, mark, read_pre, 1, |pass| {
        self.record_packed_prefill(pass, batched, id_buf, total_rows, fill_ranges, fill_zero);
      })?;
    }
    Ok(refilled)
  }

  /// Generates tokens for independent prompts with per-prompt caps and continuous slot refill.
  ///
  /// Prompts are scheduled longest-first (tie-break by original index). Up to `max_lanes`
  /// physical lanes run in parallel: `max_lanes` is clamped to `1..=32` and further capped by the
  /// adapter's dedicated VRAM tier ([`batch_lanes`]) and storage-buffer binding limit
  /// ([`cap_lanes_for_binding`]). When a lane finishes (EOS, cap, or repetition loop) its slot is
  /// refilled with the next pending prompt in one packed prefill pass without touching active
  /// lanes' recurrent/KV state. Results are returned in original caller order.
  pub fn generate_batch_stream(
    &self,
    gpu: &Gpu,
    prompts: &[&[u32]],
    max_new_per_prompt: &[usize],
    max_lanes: usize,
    is_stop: impl Fn(u32) -> bool,
    table: &[f32],
  ) -> Result<Vec<Vec<u32>>> {
    assert_eq!(prompts.len(), max_new_per_prompt.len());
    let n_prompts = prompts.len();
    if n_prompts == 0 {
      return Ok(Vec::new());
    }
    if prompts.iter().all(|p| p.is_empty()) && max_new_per_prompt.iter().all(|&m| m == 0) {
      return Ok(vec![Vec::new(); n_prompts]);
    }

    let max_need = prompts
      .iter()
      .zip(max_new_per_prompt.iter())
      .map(|(p, &m)| p.len().saturating_add(m))
      .max()
      .unwrap_or(0);
    if max_need == 0 {
      return Ok(vec![Vec::new(); n_prompts]);
    }
    let cols = max_need.min(table.len() / self.cfg.rope_dim);
    if cols == 0 {
      return Ok(vec![Vec::new(); n_prompts]);
    }

    let order = sort_lpt(n_prompts, |i| prompts[i].len());

    // Sum of the `lanes` longest prompt lengths so any refill batch fits in id_buf / batched rows.
    let lens: Vec<usize> = order.iter().map(|&i| prompts[i].len()).collect();
    let c = &self.cfg;
    let qkv_stride = self.qkvz_stride.max(self.attn_qkv_stride);
    let att_dim = c.val_dim().max(c.attn_q_dim());
    let head = self.lm_head.as_ref().unwrap_or(&self.embed);
    let max_row_elems =
      (2 * c.d_ff).max(qkv_stride).max(self.qkv_scratch_width).max(att_dim).max(c.d);
    let one_part = attend_len(cols, c.heads, c.hd);
    let max_lane_elems = (cols * c.kv_heads * c.hd)
      .max(c.conv_dim() * (c.conv_k - 1))
      .max(c.num_v_heads * c.head_k_dim * c.head_k_dim)
      .max(head.width())
      .max(one_part);
    let lanes = n_prompts.min(batch_lanes(gpu.vram_bytes(), max_lanes)).max(1);
    let lanes = cap_lanes_for_binding(
      &lens,
      lanes,
      max_row_elems,
      max_lane_elems,
      gpu.max_storage_binding_bytes(),
    );
    let need_rows_sum: usize = lens.iter().take(lanes).sum();
    let need_rows = need_rows_sum.max(lanes);

    let cached_batch = self.batch_cache.lock().unwrap_or_else(PoisonError::into_inner).take();
    let batched = match cached_batch {
      Some(b) if b.batch == lanes && b.cols >= cols && b.rows >= need_rows => b,
      _ => self.batch_buffers_for(gpu, lanes, need_rows, cols, table),
    };
    let id_buf = gpu.buffer(need_rows.max(1));
    let read_pre = gpu.readback(1);
    let slow = gpu.info().kind != DeviceKind::DiscreteGpu || gpu.info().api == Api::Dx12;
    let ahead = decode_ahead(lanes, slow);

    let mut state = Qwen35BatchLoop {
      model: self,
      gpu,
      batched: &batched,
      id_buf: &id_buf,
      read_pre: &read_pre,
      pre_groups: Groups::new(),
      prompts,
      max_new_per_prompt,
      cols,
      ahead,
      lanes,
      sched: LaneScheduler::<ActiveLane>::new(lanes, order),
      out: vec![Vec::new(); n_prompts],
      is_stop,
      fill_ranges: Vec::new(),
      fill_zero: Vec::new(),
      fill_ids: Vec::new(),
      out_bufs: [gpu.buffer((ahead + 1) * lanes), gpu.buffer((ahead + 1) * lanes)],
      pos_bufs: [gpu.buffer(lanes), gpu.buffer(lanes)],
      read_buf: gpu.readback((ahead + 1) * lanes),
      fresh_groups: [Groups::new(), Groups::new()],
      spec_groups: [Groups::new(), Groups::new()],
      tok_bits: vec![0.0f32; lanes],
      pos_bits: vec![0.0f32; lanes],
    };

    // Initial fill.
    state.refill()?;
    drive_speculative(&mut state, |rec, meanwhile| gpu.finish(rec, meanwhile))?;

    let out = state.out;
    *self.batch_cache.lock().unwrap_or_else(PoisonError::into_inner) = Some(batched);
    Ok(out)
  }
}

struct Qwen35BatchLoop<'a, F> {
  model: &'a GpuModel,
  gpu: &'a Gpu,
  batched: &'a GpuBatchBuffers,
  id_buf: &'a Buffer,
  read_pre: &'a Buffer,
  pre_groups: Groups,
  prompts: &'a [&'a [u32]],
  max_new_per_prompt: &'a [usize],
  cols: usize,
  ahead: usize,
  lanes: usize,
  sched: LaneScheduler<ActiveLane>,
  out: Vec<Vec<u32>>,
  is_stop: F,
  fill_ranges: Vec<(usize, usize, usize)>,
  fill_zero: Vec<usize>,
  fill_ids: Vec<f32>,
  out_bufs: [Buffer; 2],
  pos_bufs: [Buffer; 2],
  read_buf: Buffer,
  fresh_groups: [Groups; 2],
  spec_groups: [Groups; 2],
  tok_bits: Vec<f32>,
  pos_bits: Vec<f32>,
}

impl<F: Fn(u32) -> bool> Qwen35BatchLoop<'_, F> {
  fn record_steps(
    model: &GpuModel,
    batched: &GpuBatchBuffers,
    lanes: usize,
    pass: &mut Pass,
    plan: BatchPlan,
    out_buf: &Buffer,
    pos_buf: &Buffer,
  ) {
    let rows = plan.mask.len();
    let step_mask = plan.mask.compact_mask();
    let rec_mask = plan.mask.physical_mask();
    for k in 0..plan.steps {
      let max_n = plan.max_pos + 1 + k;
      model.record_step_batched_mapped(
        pass,
        batched,
        BatchedStep {
          rows,
          token: (out_buf, k * rows),
          pos_buf,
          max_n,
          active_mask: step_mask,
          lane_map: rec_mask,
          out: (out_buf, (k + 1) * rows),
        },
      );
      pass.q35_inc_pos(pos_buf, lanes, rec_mask);
    }
  }
}

impl<F: Fn(u32) -> bool> SpeculativeLoop for Qwen35BatchLoop<'_, F> {
  type Recorded = crate::gpu::Recorded;
  type Output = Vec<f32>;
  type Error = crate::Error;

  fn active_mask(&self) -> LaneMask {
    self.sched.active_mask()
  }

  fn budget(&self, _mask: LaneMask, after: usize) -> usize {
    self.sched.budget(&self.out, Some(self.cols), after, self.ahead)
  }

  fn max_pos(&self) -> usize {
    self.sched.max_pos()
  }

  fn record_fresh(&mut self, plan: BatchPlan) -> Self::Recorded {
    let rows = plan.mask.len();
    self.sched.write_positions(&mut self.pos_bits, 0);
    self.sched.write_tokens(plan.mask, &mut self.tok_bits);
    self.gpu.write(&self.out_bufs[plan.ping], &self.tok_bits[..rows]);
    self.gpu.write(&self.pos_bufs[plan.ping], &self.pos_bits);
    let (model, batched, lanes) = (self.model, self.batched, self.lanes);
    let (out_buf, pos_buf) = (&self.out_bufs[plan.ping], &self.pos_bufs[plan.ping]);
    self.gpu.record(
      &mut self.fresh_groups[plan.ping],
      out_buf,
      &self.read_buf,
      (plan.steps + 1) * rows,
      |pass| Self::record_steps(model, batched, lanes, pass, plan, out_buf, pos_buf),
    )
  }

  fn record_spec(&mut self, prev: BatchPlan, plan: BatchPlan) -> Option<Self::Recorded> {
    let rows = plan.mask.len();
    self.sched.write_positions(&mut self.pos_bits, prev.steps);
    self.gpu.write(&self.pos_bufs[plan.ping], &self.pos_bits);
    let (model, batched, lanes) = (self.model, self.batched, self.lanes);
    let (prev_out, next_out, next_pos) =
      (&self.out_bufs[prev.ping], &self.out_bufs[plan.ping], &self.pos_bufs[plan.ping]);
    Some(self.gpu.record(
      &mut self.spec_groups[plan.ping],
      next_out,
      &self.read_buf,
      (plan.steps + 1) * rows,
      |pass| {
        pass.q35_copy_u32(prev_out, prev.steps * rows, next_out, 0, rows);
        Self::record_steps(model, batched, lanes, pass, plan, next_out, next_pos);
      },
    ))
  }

  fn accept(&mut self, plan: BatchPlan, output: &Self::Output) -> bool {
    let rows = plan.mask.len();
    let mut stopped_any = false;
    for k in 0..plan.steps {
      plan.mask.for_each_lane(|col, lane| {
        let Some(mut st) = self.sched.take(lane) else { return };
        let id = output[(k + 1) * rows + col].to_bits();
        if !lanes::accept_token_guarded(
          &mut self.out[st.item],
          id,
          st.limit,
          &self.is_stop,
          4,
          12,
          4,
        ) {
          stopped_any = true;
          return;
        }
        st.cur_tok = id;
        st.pos += 1;
        self.sched.set(lane, st);
      });
    }
    stopped_any
  }

  fn refill(&mut self) -> Result<bool> {
    if !self.sched.has_queued() {
      return Ok(false);
    }
    self.model.refill_lanes(
      RefillTarget {
        gpu: self.gpu,
        batched: self.batched,
        id_buf: self.id_buf,
        read_pre: self.read_pre,
        pre_groups: &mut self.pre_groups,
      },
      self.prompts,
      self.max_new_per_prompt,
      self.cols,
      &mut self.sched,
      RefillScratch {
        fill_ranges: &mut self.fill_ranges,
        fill_zero: &mut self.fill_zero,
        fill_ids: &mut self.fill_ids,
      },
    )
  }
}
