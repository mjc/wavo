// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::super::lanes::{accept_token_guarded, common_prefix_len};
use super::cpu::LayerKv;
use super::gpu::{BatchCache, GpuModel, GpuScratch, RowsSpan};
use crate::error::{Result, bail};
use crate::gpu::{
  Buffer, Epilogue, G4AttendArgs, G4HeadNormArgs, G4RmsAddArgs, Gpu, Groups, Linear as GpuLinear,
  Pass, RmsNormArgs,
};
use crate::lanes::{LaneScheduler, sort_lpt_by};

struct RefillScratch<'s, 'p> {
  scratch: &'s mut Vec<f32>,
  bits: &'s mut Vec<f32>,
  ps: &'s mut Vec<&'p [u32]>,
}

#[derive(Clone, Copy)]
struct PromptBatch<'p> {
  prompts: &'p [&'p [u32]],
  caps: &'p [usize],
  cols: usize,
}

impl GpuModel {
  /// [`Self::mm`] for a batch of up to 8 rows: the batched GEMV reads each weight once for the
  /// whole batch, where the GEMM pads it to its 64-row tile. One row stays the plain GEMV, which
  /// also handles the shorter stored rows `gemv_batch` does not.
  fn mm_batch(p: &mut Pass, a: &Buffer, l: &GpuLinear, c: &Buffer, rows: usize, e: Epilogue) {
    if rows == 1 {
      p.gemv(a, l, c, e, 0);
    } else {
      p.gemv_batch(a, l, c, rows, e);
    }
  }

  /// [`Self::record_ple`] for a batch, whose projection runs as the batched GEMV.
  fn record_ple_batch(&self, p: &mut Pass, s: &GpuScratch, rows: usize) {
    let c = &self.cfg;
    let total = c.layers * c.ple_dim;
    Self::mm_batch(p, &s.x, &self.ple_model_proj, &s.ple_ctx, rows, Epilogue::Bias);
    let eps = c.rms_eps * c.d as f32;
    p.rms_norm(
      &s.ple_ctx,
      &self.ple_norm,
      &s.ple,
      None,
      RmsNormArgs { rows: rows * c.layers, cols: c.ple_dim, eps },
    );
    p.g4_ple(
      &s.ple,
      &s.ple_tok,
      &s.ple_ctx,
      rows * total,
      ((c.ple_dim as f32).sqrt(), std::f32::consts::FRAC_1_SQRT_2),
    );
  }

  /// Records one batched decode step: one token per lane, `lanes` rows, each lane attending its
  /// own KV cache at its own position (in `bc.pos`). The winning token of each lane lands in
  /// `bc.out_ids[r]` (no softcap: greedy argmax is monotonic under it).
  fn record_step_batch(&self, p: &mut Pass, bc: &BatchCache, lanes: usize) {
    let c = &self.cfg;
    let s = &bc.scratch;
    let d = c.d;
    let total = c.layers * c.ple_dim;

    p.embed_rows(&self.embed, &s.zeros, (&s.x, 0), (&bc.ids, 0), lanes, 0);
    p.scale2(&s.x, &s.scratch, lanes * d, (d as f32).sqrt(), 0.0);
    self.record_ple_batch(p, s, lanes);

    for (li, l) in self.layers.iter().enumerate() {
      let hd = l.hd;
      let q_dim = c.heads * hd;
      let kv_dim = c.kv_heads * hd;
      let rope = if l.sliding { &s.rope_swa } else { &s.rope_full };

      p.rms_norm(
        &s.x,
        &l.attn_norm,
        &s.y,
        None,
        RmsNormArgs { rows: lanes, cols: d, eps: c.rms_eps },
      );
      Self::mm_batch(p, &s.y, &l.q, &s.q, lanes, Epilogue::Bias);
      if let LayerKv::Own { k, v, .. } = &l.kv {
        Self::mm_batch(p, &s.y, k, &s.k, lanes, Epilogue::Bias);
        Self::mm_batch(p, &s.y, v, &s.v, lanes, Epilogue::Bias);
      }
      // Every lane has its own position, so the norm, RoPE, KV row and attention of all lanes
      // read their position from `bc.pos`: one dispatch each, against `lanes` times fewer.
      p.g4_head_norm_rows(
        &s.q,
        &l.q_norm,
        rope,
        &bc.pos,
        G4HeadNormArgs { rows: lanes, dims: [q_dim, 0, c.heads, hd], eps: c.rms_eps },
      );
      if let LayerKv::Own { slot, k_norm, .. } = &l.kv {
        p.g4_head_norm_rows(
          &s.k,
          k_norm,
          rope,
          &bc.pos,
          G4HeadNormArgs { rows: lanes, dims: [kv_dim, 0, c.kv_heads, hd], eps: c.rms_eps },
        );
        p.head_norm(&s.v, (&s.ones, 0), lanes, [kv_dim, 0, c.kv_heads, hd], c.rms_eps, None);
        let cache = &bc.lanes_kv[*slot];
        p.g4_pack_rows(&s.k, &cache.k, &bc.pos, kv_dim, lanes, bc.cols);
        p.g4_pack_rows(&s.v, &cache.v, &bc.pos, kv_dim, lanes, bc.cols);
      }
      let cache = &bc.lanes_kv[l.kv.slot()];
      let window = if l.sliding { c.sliding_window } else { 0 };
      p.g4_attend_pos(
        &s.q,
        &cache.k,
        &cache.v,
        &s.att,
        &bc.pos,
        G4AttendArgs { dims: [c.heads, c.kv_heads, hd], cols: bc.cols, window, rows: lanes },
      );
      Self::mm_batch(p, &s.att, &l.o, &s.out, lanes, Epilogue::Bias);
      p.g4_rms_add_scale(
        &s.out,
        &l.post_attn_norm,
        &s.x,
        &s.scratch,
        G4RmsAddArgs { rows: lanes, cols: d, eps: c.rms_eps, scale: 1.0 },
      );

      let ffn = c.ffn[li];
      p.rms_norm(
        &s.scratch,
        &l.ffn_norm,
        &s.y,
        None,
        RmsNormArgs { rows: lanes, cols: d, eps: c.rms_eps },
      );
      Self::mm_batch(p, &s.y, &l.gate, &s.h, lanes, Epilogue::Bias);
      Self::mm_batch(p, &s.y, &l.up, &s.f, lanes, Epilogue::Bias);
      p.g4_gelu_mul(&s.h, &s.f, &s.act, (lanes, ffn), (ffn, 0));
      Self::mm_batch(p, &s.act, &l.down, &s.out, lanes, Epilogue::Bias);
      p.g4_rms_add_scale(
        &s.out,
        &l.post_ffw_norm,
        &s.scratch,
        &s.y,
        G4RmsAddArgs { rows: lanes, cols: d, eps: c.rms_eps, scale: 1.0 },
      );

      Self::mm_batch(p, &s.y, &l.inp_gate, &s.ple_gate, lanes, Epilogue::Bias);
      p.g4_gelu_mul(
        &s.ple_gate,
        &s.ple_ctx,
        &s.ple_act,
        (lanes, c.ple_dim),
        (total, li * c.ple_dim),
      );
      Self::mm_batch(p, &s.ple_act, &l.proj, &s.out, lanes, Epilogue::Bias);
      p.g4_rms_add_scale(
        &s.out,
        &l.post_norm,
        &s.y,
        &s.x,
        G4RmsAddArgs { rows: lanes, cols: d, eps: c.rms_eps, scale: l.out_scale },
      );
    }

    p.rms_norm(&s.x, &self.norm, &s.y, None, RmsNormArgs { rows: lanes, cols: d, eps: c.rms_eps });
    Self::mm_batch(p, &s.y, &self.embed, &bc.logits, lanes, Epilogue::Bias);
    let width = self.embed.width();
    for r in 0..lanes {
      p.argmax_at(&bc.logits, r * width, (&bc.out_ids, r), c.vocab);
    }
  }

  fn batch_cache(
    &self,
    gpu: &Gpu,
    lanes: usize,
    rows: usize,
    cols: usize,
  ) -> std::sync::MutexGuard<'_, Option<BatchCache>> {
    let mut guard = self.batch.lock().unwrap_or_else(|e| e.into_inner());
    let fits = guard.as_ref().is_some_and(|b| b.lanes >= lanes && b.rows >= rows && b.cols >= cols);
    if !fits {
      *guard = Some(self.alloc_batch(gpu, lanes, rows, cols));
    }
    guard
  }

  fn alloc_batch(&self, gpu: &Gpu, lanes: usize, rows: usize, cols: usize) -> BatchCache {
    let max_kv_width = self
      .layers
      .iter()
      .filter_map(|l| match l.kv {
        LayerKv::Own { .. } => Some(self.cfg.kv_heads * l.hd / 2),
        LayerKv::Shared { .. } => None,
      })
      .max()
      .unwrap_or(1);
    BatchCache {
      lanes,
      rows,
      cols,
      scratch: self.alloc_scratch(gpu, rows, cols),
      lanes_kv: self.alloc_kv(gpu, cols * lanes),
      copy_tmp: gpu.buffer(rows * max_kv_width),
      logits: gpu.buffer(lanes * self.embed.width()),
      ids: gpu.buffer(rows),
      pos: gpu.buffer(lanes),
      out_ids: gpu.buffer(lanes),
      read: gpu.readback(lanes),
      ple: Vec::new(),
      bits: Vec::new(),
      pos_bits: Vec::new(),
      pre_groups: Groups::new(),
      step_groups: Groups::new(),
    }
  }

  /// Generates tokens for independent prompts, up to `max_lanes` of them per GPU pass: one read
  /// of the weights serves every lane of a batch. Each lane keeps its own F16 KV cache slice and
  /// stops on `is_stop`, at its cap, or at the end of its columns; its slot is then refilled with
  /// the next pending prompt, so a long cue does not hold finished lanes. Results come back in
  /// caller order.
  pub fn generate_batch_stream(
    &self,
    gpu: &Gpu,
    prompts: &[&[u32]],
    max_new_per_prompt: &[usize],
    max_lanes: usize,
    is_stop: impl Fn(u32) -> bool,
  ) -> Result<Vec<Vec<u32>>> {
    assert_eq!(prompts.len(), max_new_per_prompt.len());
    let c = &self.cfg;
    let mut out: Vec<Vec<u32>> = vec![Vec::new(); prompts.len()];
    if prompts.is_empty()
      || prompts.iter().all(|p| p.is_empty())
      || max_new_per_prompt.iter().all(|&m| m == 0)
    {
      return Ok(out);
    }

    let need = prompts
      .iter()
      .zip(max_new_per_prompt)
      .map(|(p, &m)| p.len().saturating_add(m))
      .max()
      .unwrap_or(0)
      .min(c.max_pos)
      .max(1);
    let cols = need.next_multiple_of(64).min(c.max_pos).max(1);
    for p in prompts {
      if p.len() > cols {
        bail!("gemma4 prompt ({} tokens) exceeds context limit ({cols})", p.len());
      }
    }
    // Empty prompts and zero caps have nothing to decode: leave them out before planning.
    let runnable: Vec<usize> = (0..prompts.len())
      .filter(|&i| {
        !prompts[i].is_empty()
          && max_new_per_prompt[i].min(cols.saturating_sub(prompts[i].len())) > 0
      })
      .collect();
    if runnable.is_empty() {
      return Ok(out);
    }
    let lanes = runnable.len().min(max_lanes.clamp(1, 8)).max(1);
    let max_prompt = runnable.iter().map(|&i| prompts[i].len()).max().unwrap_or(1);
    let rows = max_prompt.saturating_sub(1).max(lanes).max(1);
    let mut order = runnable;
    // Longest first, so a long cue starts early and short cues free their slots for the rest.
    let key = |i: usize| {
      prompts[i].len() + max_new_per_prompt[i].min(cols.saturating_sub(prompts[i].len()))
    };
    sort_lpt_by(&mut order, key);
    let mut sched = LaneScheduler::<LaneRun>::new(lanes, order);

    let mut batch_guard = self.batch_cache(gpu, lanes, rows, cols);
    let bc = batch_guard.as_mut().unwrap();
    let mut pre_groups = std::mem::take(&mut bc.pre_groups);
    let mut step_groups = std::mem::take(&mut bc.step_groups);
    let mut ple = std::mem::take(&mut bc.ple);
    let mut bits = std::mem::take(&mut bc.bits);
    let mut pos_bits = std::mem::take(&mut bc.pos_bits);
    let mut ps: Vec<&[u32]> = Vec::with_capacity(lanes);

    let batch = PromptBatch { prompts, caps: max_new_per_prompt, cols };
    self.refill_slots(
      gpu,
      bc,
      &mut pre_groups,
      RefillScratch { scratch: &mut ple, bits: &mut bits, ps: &mut ps },
      &mut sched,
      batch,
    )?;

    let total = c.layers * c.ple_dim;
    loop {
      if sched.active_mask().is_empty() {
        let filled = self.refill_slots(
          gpu,
          bc,
          &mut pre_groups,
          RefillScratch { scratch: &mut ple, bits: &mut bits, ps: &mut ps },
          &mut sched,
          batch,
        )?;
        if !filled {
          break;
        }
      }
      ple.resize(lanes * total, 0.0);
      bits.resize(lanes, 0.0);
      pos_bits.resize(lanes, 0.0);
      for (lane, slot) in sched.slots().iter().enumerate() {
        let Some(run) = slot else {
          bits[lane] = 0.0;
          pos_bits[lane] = 0.0;
          continue;
        };
        bits[lane] = f32::from_bits(run.cur);
        pos_bits[lane] = f32::from_bits(run.pos as u32);
        self.ple_tok.row_into(run.cur as usize, &mut ple[lane * total..(lane + 1) * total]);
      }
      gpu.write(&bc.ids, &bits[..lanes]);
      gpu.write(&bc.pos, &pos_bits[..lanes]);
      gpu.write(&bc.scratch.ple_tok, &ple[..lanes * total]);
      let got = gpu.run(&mut step_groups, &bc.out_ids, &bc.read, lanes, |pass| {
        self.record_step_batch(pass, bc, lanes);
      })?;
      for (lane, slot) in sched.slots_mut().iter_mut().enumerate() {
        if let Some(run) = slot
          && !run.advance(got[lane].to_bits(), &is_stop, cols)
        {
          out[run.item] = std::mem::take(&mut run.out);
          *slot = None;
        }
      }
      self.refill_slots(
        gpu,
        bc,
        &mut pre_groups,
        RefillScratch { scratch: &mut ple, bits: &mut bits, ps: &mut ps },
        &mut sched,
        batch,
      )?;
    }
    bc.pre_groups = pre_groups;
    bc.step_groups = step_groups;
    bc.ple = ple;
    bc.bits = bits;
    bc.pos_bits = pos_bits;
    Ok(out)
  }

  /// Fills empty `sched` slots and prefills those prompts into their lanes' KV caches.
  /// Prompts that share a prefix run it once into the first filled lane and copy its K/V rows to
  /// the others. Returns whether any slot was filled.
  fn refill_slots<'p>(
    &self,
    gpu: &Gpu,
    bc: &mut BatchCache,
    pre_groups: &mut Groups,
    work: RefillScratch<'_, 'p>,
    sched: &mut LaneScheduler<LaneRun>,
    batch: PromptBatch<'p>,
  ) -> Result<bool> {
    let RefillScratch { scratch, bits, ps } = work;
    let PromptBatch { prompts, caps, cols } = batch;
    let filled = schedule_fill(sched, prompts, caps, cols);
    if filled.is_empty() {
      return Ok(false);
    }
    ps.clear();
    ps.extend(filled.iter().map(|&l| prompts[sched.get(l).unwrap().item]));
    let prefix = common_prefix_len(ps);
    let src = filled[0];
    if prefix > 0 {
      let shared = &ps[0][..prefix];
      bits.clear();
      bits.extend(shared.iter().map(|&t| f32::from_bits(t)));
      gpu.write(&bc.ids, bits);
      self.fill_ple_tok_into(gpu, &bc.scratch.ple_tok, shared, scratch);
      gpu.run(pre_groups, &bc.scratch.x, &bc.read, 1, |pass| {
        let base = src * bc.cols;
        self.record_rows_kv(
          pass,
          &bc.scratch,
          &bc.lanes_kv,
          (&bc.ids, 0),
          RowsSpan { rows: prefix, pos: 0, kv_base: base },
        );
      })?;
      if filled.len() > 1 {
        // Stage through `bc.copy_tmp` so source and destination are always distinct buffers.
        gpu.run(pre_groups, &bc.scratch.x, &bc.read, 1, |pass| {
          for layer in &self.layers {
            let LayerKv::Own { slot, .. } = &layer.kv else { continue };
            let width = self.cfg.kv_heads * layer.hd / 2;
            let spec = KvCopySpec { src, filled: &filled, cols: bc.cols, prefix, width };
            copy_kv_prefix(pass, &bc.lanes_kv[*slot].k, &bc.copy_tmp, spec);
            copy_kv_prefix(pass, &bc.lanes_kv[*slot].v, &bc.copy_tmp, spec);
          }
        })?;
      }
    }
    for &lane in &filled {
      let prompt = prompts[sched.get(lane).unwrap().item];
      let last = prompt.len() - 1;
      let rows = last - prefix;
      if rows == 0 {
        continue;
      }
      bits.clear();
      bits.extend(prompt[..last].iter().map(|&t| f32::from_bits(t)));
      gpu.write(&bc.ids, bits);
      self.fill_ple_tok_into(gpu, &bc.scratch.ple_tok, &prompt[prefix..last], scratch);
      gpu.run(pre_groups, &bc.scratch.x, &bc.read, 1, |pass| {
        let base = lane * bc.cols;
        let (ids, s) = ((&bc.ids, prefix), &bc.scratch);
        self.record_rows_kv(
          pass,
          s,
          &bc.lanes_kv,
          ids,
          RowsSpan { rows, pos: prefix, kv_base: base },
        );
      })?;
    }
    Ok(true)
  }
}

// ============================================================================
// Batched decode bookkeeping
// ============================================================================

/// One prompt's decode lane: where it is in its own KV cache, how much it may still emit and
/// what it has emitted. A stopped lane's slot is freed for the next prompt.
#[derive(Clone, Debug)]
pub(super) struct LaneRun {
  /// The caller's index of this prompt.
  pub(super) item: usize,
  /// The token whose row the next step computes.
  pub(super) cur: u32,
  /// Its position in the lane's KV cache.
  pub(super) pos: usize,
  /// Tokens still allowed (the prompt's cap, bounded by the columns left).
  pub(super) limit: usize,
  pub(super) out: Vec<u32>,
  pub(super) done: bool,
}

impl LaneRun {
  pub(super) fn new(item: usize, prompt: &[u32], max_new: usize, cols: usize) -> Self {
    let limit = max_new.min(cols.saturating_sub(prompt.len()));
    Self {
      item,
      cur: prompt.last().copied().unwrap_or(0),
      pos: prompt.len().saturating_sub(1),
      limit,
      out: Vec::new(),
      done: prompt.is_empty() || limit == 0,
    }
  }

  /// Takes the token the model produced at this lane's position: stops on `is_stop` or at the
  /// end of the columns without emitting it, trims a trailing repeated n-gram loop (`4..=12`
  /// tokens repeated 4 times), and stops at `limit` after emitting. Returns whether the lane
  /// keeps running.
  pub(super) fn advance(&mut self, next: u32, is_stop: &impl Fn(u32) -> bool, cols: usize) -> bool {
    if self.done {
      return false;
    }
    // Keep the lane's KV row inside the columns, then apply the stop, cap and repeat-loop rules.
    if self.pos + 1 >= cols
      || !accept_token_guarded(&mut self.out, next, self.limit, is_stop, 4, 12, 4)
    {
      self.done = true;
      return false;
    }
    self.cur = next;
    self.pos += 1;
    true
  }
}

/// Copies `prefix` K or V rows from lane `src` of `kv` to every other lane in `filled` via the
/// distinct staging buffer `tmp` (`wgpu` rejects `copy_buffer_to_buffer` on identical buffers even
/// when ranges are disjoint).
#[derive(Clone, Copy)]
pub(super) struct KvCopySpec<'a> {
  pub(super) src: usize,
  pub(super) filled: &'a [usize],
  pub(super) cols: usize,
  pub(super) prefix: usize,
  pub(super) width: usize,
}

pub(super) fn copy_kv_prefix(pass: &mut Pass, kv: &Buffer, tmp: &Buffer, spec: KvCopySpec<'_>) {
  let KvCopySpec { src, filled, cols, prefix, width } = spec;
  if prefix == 0 || filled.iter().all(|&l| l == src) {
    return;
  }
  pass.copy_rows(kv, tmp, &[(src * cols, 0, prefix)], width);
  for &dst in filled.iter().filter(|&&l| l != src) {
    pass.copy_rows(tmp, kv, &[(0, dst * cols, prefix)], width);
  }
}

/// Fills the empty `sched` slots, skipping prompts with nothing to decode (empty, or no room left
/// in the columns). Returns the lanes filled.
pub(super) fn schedule_fill(
  sched: &mut LaneScheduler<LaneRun>,
  prompts: &[&[u32]],
  caps: &[usize],
  cols: usize,
) -> Vec<usize> {
  sched.refill(|_, item| {
    let prompt = prompts[item];
    if prompt.is_empty() || caps[item].min(cols.saturating_sub(prompt.len())) == 0 {
      return None;
    }
    Some(LaneRun::new(item, prompt, caps[item], cols))
  })
}
