// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::config::FamilyTok;
use super::lanes;
use crate::error::Result;
use crate::gpu::{Buffer, Gpu, Groups, Pass, Q35ArgmaxArgs};
use crate::lanes::{ActiveLane, BatchPlan, LaneMask, LaneScheduler, SpeculativeLoop};
use crate::qwen3::lm::{Buffers as GpuBuffers, Lm as GpuLm};

/// Decoder steps in one GPU pass, each reading the token chosen by the one before it.
const AHEAD: usize = 8;

pub(super) struct GpuDecodeCtx<'a> {
  pub(super) gpu: &'a Gpu,
  pub(super) id_buf: &'a Buffer,
  pub(super) read_buf: &'a Buffer,
  pub(super) last_slot: usize,
  pub(super) limit: usize,
}

pub(super) fn decode_gpu_steps(
  ctx: GpuDecodeCtx<'_>,
  is_stop: impl Fn(u32) -> bool,
  record_pre: impl Fn(&mut Pass),
  record_step: impl Fn(&mut Pass, usize),
) -> Result<Vec<u32>> {
  let GpuDecodeCtx { gpu, id_buf, read_buf, last_slot, limit } = ctx;
  let mut pre_groups = Groups::new();
  let mut step_groups = Groups::new();
  let mut out = Vec::with_capacity(limit);
  let push_batch = |out: &mut Vec<u32>, vals: &[f32]| -> bool {
    for &val in vals {
      let id = val.to_bits();
      if is_stop(id) {
        return true;
      }
      out.push(id);
    }
    false
  };

  let n0 = AHEAD.min(limit);
  let got = gpu.run(&mut pre_groups, id_buf, read_buf, last_slot + n0 + 1, |pass| {
    if last_slot > 0 {
      record_pre(pass);
    }
    for i in 0..n0 {
      record_step(pass, last_slot + i);
    }
  })?;
  if push_batch(&mut out, &got[last_slot + 1..]) || out.len() >= limit {
    return Ok(out);
  }

  let step_batch = |off: usize| AHEAD.min(limit - off);
  let mut cur_off = out.len();
  let mut cur_n = step_batch(cur_off);
  let mut rec =
    gpu.record(&mut step_groups, id_buf, read_buf, last_slot + cur_off + cur_n + 1, |pass| {
      for i in 0..cur_n {
        record_step(pass, last_slot + cur_off + i);
      }
    });
  loop {
    let next_off = cur_off + cur_n;
    let next_n = step_batch(next_off);
    let mut next_rec = None;
    let got = gpu.finish(rec, || {
      if next_n > 0 {
        next_rec = Some(gpu.record(
          &mut step_groups,
          id_buf,
          read_buf,
          last_slot + next_off + next_n + 1,
          |pass| {
            for i in 0..next_n {
              record_step(pass, last_slot + next_off + i);
            }
          },
        ));
      }
    })?;
    if push_batch(&mut out, &got[last_slot + cur_off + 1..]) {
      return Ok(out);
    }
    let Some(nr) = next_rec else {
      break;
    };
    cur_off = next_off;
    cur_n = next_n;
    rec = nr;
  }
  Ok(out)
}

pub(super) const DENSE_AHEAD: usize = 4;

pub(super) struct DenseBatchLoop<'a> {
  pub(super) gpu: &'a Gpu,
  pub(super) lm: &'a GpuLm,
  pub(super) bufs: &'a GpuBuffers,
  pub(super) family: &'a FamilyTok,
  pub(super) items: &'a [(Vec<u32>, usize)],
  pub(super) out: Vec<Vec<u32>>,
  pub(super) sched: LaneScheduler<ActiveLane>,
  pub(super) lanes: usize,
  pub(super) buf_cols: usize,
  pub(super) vocab: usize,
  pub(super) prefill_id_buf: Buffer,
  pub(super) prefill_read: Buffer,
  pub(super) pre_groups: Groups,
  pub(super) bits_buf: Vec<f32>,
  pub(super) out_bufs: [Buffer; 2],
  pub(super) pos_bufs: [Buffer; 2],
  pub(super) read_buf: Buffer,
  pub(super) fresh_groups: [Groups; 2],
  pub(super) spec_groups: [Groups; 2],
  pub(super) tok_bits: Vec<f32>,
  pub(super) pos_bits: Vec<f32>,
}

impl DenseBatchLoop<'_> {
  fn record_steps(
    lm: &GpuLm,
    bufs: &GpuBuffers,
    [lanes, vocab]: [usize; 2],
    pass: &mut Pass,
    plan: BatchPlan,
    out: &Buffer,
    pos: &Buffer,
  ) {
    let mut active_lanes = [0usize; 8];
    let na = plan.mask.write_lanes(&mut active_lanes);
    let compact_mask = plan.mask.compact_mask();
    let rec_mask = plan.mask.physical_mask();
    let width = lm.logits_width();
    for k in 0..plan.steps {
      lm.record_batch_step_fast(
        pass,
        bufs,
        &active_lanes[..na],
        (out, k * na),
        pos,
        plan.max_pos + k,
      );
      pass.q35_argmax_b(
        &bufs.logits,
        &bufs.arg_scratch,
        out,
        Q35ArgmaxArgs {
          batch: na,
          n: vocab,
          stride: width,
          out_off: (k + 1) * na,
          active_mask: compact_mask,
        },
      );
      pass.q35_inc_pos(pos, lanes, rec_mask);
    }
  }
}

impl SpeculativeLoop for DenseBatchLoop<'_> {
  type Recorded = crate::gpu::Recorded;
  type Output = Vec<f32>;
  type Error = crate::Error;

  fn active_mask(&self) -> LaneMask {
    self.sched.active_mask()
  }

  fn budget(&self, _mask: LaneMask, after: usize) -> usize {
    self.sched.budget(&self.out, None, after, DENSE_AHEAD)
  }

  fn max_pos(&self) -> usize {
    self.sched.max_pos()
  }

  fn record_fresh(&mut self, plan: BatchPlan) -> Self::Recorded {
    let na = plan.mask.len();
    self.sched.write_positions(&mut self.pos_bits, 0);
    self.sched.write_tokens(plan.mask, &mut self.tok_bits);
    self.gpu.write(&self.out_bufs[plan.ping], &self.tok_bits[..na]);
    self.gpu.write(&self.pos_bufs[plan.ping], &self.pos_bits);
    let (lm, bufs, lanes, vocab) = (self.lm, self.bufs, self.lanes, self.vocab);
    let (out_buf, pos_buf) = (&self.out_bufs[plan.ping], &self.pos_bufs[plan.ping]);
    self.gpu.record(
      &mut self.fresh_groups[plan.ping],
      out_buf,
      &self.read_buf,
      (plan.steps + 1) * na,
      |pass| {
        Self::record_steps(lm, bufs, [lanes, vocab], pass, plan, out_buf, pos_buf);
      },
    )
  }

  fn record_spec(&mut self, prev: BatchPlan, plan: BatchPlan) -> Option<Self::Recorded> {
    if plan.max_pos + plan.steps >= self.bufs.cols {
      return None;
    }
    let na = plan.mask.len();
    self.sched.write_positions(&mut self.pos_bits, prev.steps);
    self.gpu.write(&self.pos_bufs[plan.ping], &self.pos_bits);
    let (lm, bufs, lanes, vocab) = (self.lm, self.bufs, self.lanes, self.vocab);
    let (prev_out, next_out, next_pos) =
      (&self.out_bufs[prev.ping], &self.out_bufs[plan.ping], &self.pos_bufs[plan.ping]);
    Some(self.gpu.record(
      &mut self.spec_groups[plan.ping],
      next_out,
      &self.read_buf,
      (plan.steps + 1) * na,
      |pass| {
        pass.q35_copy_u32(prev_out, prev.steps * na, next_out, 0, na);
        Self::record_steps(lm, bufs, [lanes, vocab], pass, plan, next_out, next_pos);
      },
    ))
  }

  fn accept(&mut self, plan: BatchPlan, output: &Self::Output) -> bool {
    let na = plan.mask.len();
    let mut stopped = false;
    plan.mask.for_each_lane(|ci, lane| {
      let Some(mut st) = self.sched.take(lane) else { return };
      let mut keep_lane = true;
      for s in 0..plan.steps {
        let token = output[(s + 1) * na + ci].to_bits();
        if !lanes::accept_token_guarded(
          &mut self.out[st.item],
          token,
          st.limit,
          |id| self.family.is_stop(id),
          4,
          12,
          4,
        ) {
          stopped = true;
          keep_lane = false;
          break;
        }
        st.cur_tok = token;
        st.pos += 1;
      }
      if keep_lane {
        self.sched.set(lane, st);
      }
    });
    stopped
  }

  fn refill(&mut self) -> Result<bool> {
    let (gpu, lm, bufs, items, buf_cols) =
      (self.gpu, self.lm, self.bufs, self.items, self.buf_cols);
    let (prefill_id_buf, prefill_read, pre_groups, bits_buf) =
      (&self.prefill_id_buf, &self.prefill_read, &mut self.pre_groups, &mut self.bits_buf);
    let filled = self.sched.try_refill(|lane, oi| -> Result<Option<ActiveLane>> {
      let ids = &items[oi].0;
      let Some(&last_tok) = ids.last() else {
        return Ok(None);
      };
      let limit = items[oi].1.min(buf_cols.saturating_sub(ids.len()));
      if limit == 0 {
        return Ok(None);
      }
      let last_slot = ids.len() - 1;
      bits_buf.clear();
      bits_buf.extend(ids[..last_slot].iter().map(|&id| f32::from_bits(id)));
      if bits_buf.is_empty() {
        bits_buf.push(0.0);
      }
      gpu.write(prefill_id_buf, bits_buf);
      gpu.run(pre_groups, prefill_id_buf, prefill_read, 1, |pass| {
        if last_slot > 0 {
          lm.record_embed(pass, bufs, (prefill_id_buf, 0), last_slot, 0);
          lm.record_rows_at(pass, bufs, last_slot, 0, lane);
        }
      })?;
      Ok(Some(ActiveLane { item: oi, cur_tok: last_tok, pos: last_slot, limit }))
    })?;
    Ok(!filled.is_empty())
  }
}
