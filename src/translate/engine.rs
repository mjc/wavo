// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use super::config::{
  Arch, Config, FamilyConfig, FamilyTok, FormattedPrompt, ModelGeom, lm_layer_name,
};
use super::gpu_decode::{DENSE_AHEAD, DenseBatchLoop, GpuDecodeCtx, decode_gpu_steps};
use super::pretok::is_cjk;
#[cfg(test)]
use super::prompt::format_prompt;
use super::tokenizer::Tok;
use super::{gemma3, gemma4, prefix, qwen35};
use crate::Device;
use crate::ane::{Backend as DeviceBackend, Target};
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::gpu::{Buffer, Gpu, Groups};
use crate::lanes::{ActiveLane, LaneScheduler, SpeculativeLoop, drive_speculative};
use crate::qwen3::cpu::Lm as CpuLm;
use crate::qwen3::lm::{Buffers as GpuBuffers, Lm as GpuLm};
use crate::transformer::rope_table;

pub(super) const MAX_CTX: usize = 2048;
pub(super) const DEFAULT_MAX_TOKENS: usize = 256;

/// Single-lane greedy decode: takes the first generated token `first`, then repeatedly calls
/// `step(token, pos)` until `is_stop(token)` or `max_new` tokens are collected.
pub(crate) fn greedy(
  first: u32,
  prefill: usize,
  max_new: usize,
  is_stop: impl Fn(u32) -> bool,
  mut step: impl FnMut(u32, usize) -> u32,
) -> Vec<u32> {
  let mut out = Vec::new();
  let mut next = first;
  for step_idx in 0..max_new {
    if is_stop(next) {
      break;
    }
    out.push(next);
    if step_idx + 1 == max_new {
      break;
    }
    next = step(next, prefill + step_idx);
  }
  out
}

enum OnGpu {
  Dense {
    lm: Box<GpuLm>,
    rope: Vec<f32>,
    prefix: Mutex<PrefixSlot<GpuBuffers>>,
  },
  Qwen35 {
    lm: Box<qwen35::GpuModel>,
    rope: Vec<f32>,
  },
  Gemma3 {
    lm: Box<gemma3::GpuModel>,
    rope: Vec<f32>,
    prefix: Mutex<PrefixSlot<gemma3::GpuBuffers>>,
  },
  Gemma4 {
    lm: Box<gemma4::GpuModel>,
    prefix: Mutex<PrefixSlot<()>>,
  },
}

enum OnCpu {
  Dense { lm: CpuLm, rope: Vec<f32>, prefix: Box<Mutex<PrefixSlot<crate::qwen3::cpu::Cache>>> },
  Qwen35 { lm: qwen35::CpuModel, rope: Vec<f32> },
  Gemma3 { lm: Box<gemma3::CpuModel>, rope: Vec<f32> },
  Gemma4(gemma4::CpuModel),
}

struct RunIo {
  cap: usize,
  id_buf: Buffer,
  read_buf: Buffer,
}

/// Reusable prompt token buffer, readback buffer, and host staging slice for `run_gpu`.
#[derive(Default)]
struct RunIoSlot {
  bufs: Option<RunIo>,
  bits: Vec<f32>,
}

impl RunIoSlot {
  fn prepare(&mut self, gpu: &Gpu, prompt: &[u32], cap: usize) -> (&Buffer, &Buffer) {
    let io = match self.bufs.take() {
      Some(io) if io.cap >= cap => io,
      _ => {
        let fit = cap.next_multiple_of(64);
        RunIo { cap: fit, id_buf: gpu.buffer(fit), read_buf: gpu.readback(fit) }
      }
    };
    let io = self.bufs.insert(io);
    self.bits.clear();
    self.bits.extend(prompt.iter().map(|&id| f32::from_bits(id)));
    self.bits.resize(cap, 0.0);
    gpu.write(&io.id_buf, &self.bits);
    (&io.id_buf, &io.read_buf)
  }
}

/// Prefix KV reuse state paired with its own reusable buffer type and run I/O scratch, kept behind
/// a mutex so `Translator` stays `Sync` and the session and KV cache are always locked together.
pub(super) struct PrefixSlot<B> {
  pub(super) session: prefix::SessionPrefix,
  pub(super) bufs: Option<B>,
  io: RunIoSlot,
}

impl<B> PrefixSlot<B> {
  pub(super) fn new(budget: prefix::KvBudget) -> Self {
    Self { session: prefix::SessionPrefix::new(budget), bufs: None, io: RunIoSlot::default() }
  }
}

/// Holds a [`PrefixSlot`] lock for one translation run.
///
/// Clears the session on drop unless [`Self::commit`] succeeded with a prefix key, so early
/// returns, errors, keyless runs, and panics can never leave stale KV validity metadata behind.
pub(super) struct PrefixRun<'a, B> {
  slot: MutexGuard<'a, PrefixSlot<B>>,
  key: Option<&'a prefix::PrefixKey>,
  prompt: &'a [u32],
  committed: bool,
}

impl<'a, B> PrefixRun<'a, B> {
  pub(super) fn begin(
    slot: &'a Mutex<PrefixSlot<B>>,
    key: Option<&'a prefix::PrefixKey>,
    prompt: &'a [u32],
  ) -> Self {
    let guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    Self { slot: guard, key, prompt, committed: false }
  }

  /// Maximum reusable prefix length, clamped to exclude the final prompt token whose logits depend
  /// on its own input token.
  pub(super) fn plan(&self, last_slot: usize) -> usize {
    match self.key {
      Some(k) => self.slot.session.plan(k, self.prompt).prefill_from.min(last_slot),
      None => 0,
    }
  }

  /// Takes the cached buffer if `fits` accepts it at the planned reuse length, else builds a fresh
  /// one and resets reuse to `0`. Always rolls the session back to the retained prefix.
  pub(super) fn take_or_build(
    &mut self,
    last_slot: usize,
    fits: impl FnOnce(&B, usize) -> bool,
    build: impl FnOnce() -> B,
  ) -> (usize, B) {
    let mut reuse = self.plan(last_slot);
    let bufs = match self.slot.bufs.take() {
      Some(b) if fits(&b, reuse) => b,
      _ => {
        reuse = 0;
        build()
      }
    };
    self.slot.session.rollback(reuse);
    (reuse, bufs)
  }

  pub(super) fn rollback(&mut self, reuse: usize) {
    self.slot.session.rollback(reuse);
  }

  pub(super) fn restore(&mut self, bufs: B) {
    self.slot.bufs = Some(bufs);
  }

  /// Marks the full prompt prefix valid when this run has a prefix key; keyless runs clear on drop.
  pub(super) fn commit(mut self) {
    if let Some(k) = self.key {
      self.slot.session.commit(k.clone(), self.prompt);
      self.committed = true;
    }
  }
}

impl<B> Drop for PrefixRun<'_, B> {
  fn drop(&mut self) {
    if !self.committed {
      self.slot.session.clear();
    }
  }
}

pub(crate) struct Engine {
  geom: ModelGeom,
  pub(super) family: FamilyTok,
  backend: DeviceBackend<OnGpu, OnCpu>,
}

impl Engine {
  pub fn load(g: &Gguf, target: Target) -> Result<Self> {
    let cfg = Config::load(g)?;
    let max_ctx = cfg.geom.max_pos.min(MAX_CTX);
    let make_rope = || rope_table(cfg.geom.rope_theta, cfg.geom.rope_dim, max_ctx);
    // The KV cache is F16 on both the GPU and the CPU, so `element_bytes` is 2.
    let budget = prefix::KvBudget {
      layers: cfg.geom.layers,
      max_tokens: max_ctx,
      kv_heads: cfg.geom.kv_heads,
      head_dim: cfg.geom.head_dim,
      element_bytes: 2,
    };
    let (tok_res, backend) = std::thread::scope(|s| {
      let tok = s.spawn(|| Tok::load(g, &cfg.family));
      let backend = DeviceBackend::new(
        target,
        |gpu| match &cfg.family {
          FamilyConfig::Gemma4(mcfg) => Ok(OnGpu::Gemma4 {
            lm: Box::new(gemma4::GpuModel::load(gpu, g, mcfg.clone())?),
            prefix: Mutex::new(PrefixSlot::new(budget)),
          }),
          FamilyConfig::Gemma3(mcfg) => Ok(OnGpu::Gemma3 {
            lm: Box::new(gemma3::GpuModel::load(gpu, g, mcfg.clone())?),
            rope: make_rope(),
            prefix: Mutex::new(PrefixSlot::new(budget)),
          }),
          FamilyConfig::Qwen35(qcfg) => Ok(OnGpu::Qwen35 {
            lm: Box::new(qwen35::GpuModel::load(gpu, g, qcfg.clone())?),
            rope: make_rope(),
          }),
          FamilyConfig::Dense(dcfg) => Ok(OnGpu::Dense {
            lm: Box::new(GpuLm::load_with_head(
              gpu,
              g,
              cfg.geom.lm_config(dcfg),
              cfg.geom.vocab_size,
              crate::qwen3::lm::TensorNames {
                embed: "token_embd.weight",
                head: Some("output.weight"),
                norm: "output_norm.weight",
              },
              lm_layer_name,
            )?),
            rope: make_rope(),
            prefix: Mutex::new(PrefixSlot::new(budget)),
          }),
        },
        || match &cfg.family {
          FamilyConfig::Gemma4(mcfg) => Ok(OnCpu::Gemma4(gemma4::CpuModel::load(g, mcfg.clone())?)),
          FamilyConfig::Gemma3(mcfg) => Ok(OnCpu::Gemma3 {
            lm: Box::new(gemma3::CpuModel::load(g, mcfg.clone())?),
            rope: make_rope(),
          }),
          FamilyConfig::Qwen35(qcfg) => {
            Ok(OnCpu::Qwen35 { lm: qwen35::CpuModel::load(g, qcfg.clone())?, rope: make_rope() })
          }
          FamilyConfig::Dense(dcfg) => Ok(OnCpu::Dense {
            lm: CpuLm::load_with(
              g,
              cfg.geom.lm_config(dcfg),
              cfg.geom.vocab_size,
              "token_embd.weight",
              "output_norm.weight",
              lm_layer_name,
            )?,
            rope: make_rope(),
            prefix: Box::new(Mutex::new(PrefixSlot::new(budget))),
          }),
        },
      );
      (tok.join().unwrap(), backend)
    });
    let family = tok_res?.into_family(cfg.family)?;
    Ok(Self { geom: cfg.geom, family, backend: backend? })
  }

  pub fn device(&self) -> &Device {
    self.backend.device()
  }

  /// The identity of the KV prefix a translation may share with the previous one. A `client_scope`
  /// of `0` disables reuse (see [`prefix::SessionPrefix::plan`]).
  pub(crate) fn prefix_key(
    &self,
    source_lang: Option<&str>,
    target_lang: &str,
    client_scope: u64,
  ) -> prefix::PrefixKey {
    prefix_key_for(
      &self.geom,
      self.family.arch(),
      self.device(),
      source_lang,
      target_lang,
      client_scope,
    )
  }

  #[cfg(test)]
  pub fn translate(
    &self,
    text: &str,
    source: &str,
    target: &str,
    context: Option<&str>,
    max_new: usize,
  ) -> Result<String> {
    if text.trim().is_empty() {
      return Ok(String::new());
    }
    let prompt = format_prompt(text, source, target, context);
    self.translate_formatted_for(Some(source), target, &FormattedPrompt::Single(prompt), max_new)
  }

  #[cfg(test)]
  pub fn translate_prompt(&self, prompt: &str, max_new: usize) -> Result<String> {
    self.translate_formatted(&FormattedPrompt::Single(prompt.to_owned()), max_new)
  }

  fn translate_formatted(&self, prompt: &FormattedPrompt, max_new: usize) -> Result<String> {
    // Direction is unknown here (e.g., `translate_prompt` and batch fallbacks), so never reuse
    // session KV across potentially different language pairs.
    self.translate_prompt_with_prefix(None, prompt, max_new)
  }

  /// [`Self::translate_formatted`] with the language pair in the prefix key, so a change of
  /// direction can never reuse the previous direction's KV.
  pub(super) fn translate_formatted_for(
    &self,
    source: Option<&str>,
    target: &str,
    prompt: &FormattedPrompt,
    max_new: usize,
  ) -> Result<String> {
    let key = self.prefix_key(source, target, client_scope());
    self.translate_prompt_with_prefix(Some(&key), prompt, max_new)
  }

  fn encode_prompt(&self, prompt: &FormattedPrompt) -> Vec<u32> {
    self.family.encode_prompt(prompt)
  }

  /// Decodes generated token IDs, trimming each transcript's surrounding whitespace.
  fn decode_all(&self, outs: &[Vec<u32>]) -> Vec<String> {
    outs.iter().map(|ids| self.family.decode(ids).trim().to_string()).collect()
  }

  /// [`Engine::translate_prompt`], reusing the KV prefix `key` identifies across calls.
  pub(crate) fn translate_prompt_with_prefix(
    &self,
    key: Option<&prefix::PrefixKey>,
    prompt: &FormattedPrompt,
    max_new: usize,
  ) -> Result<String> {
    let ids = self.encode_prompt(prompt);
    let cols = self.geom.max_pos.min(MAX_CTX);
    if ids.len() + 1 >= cols {
      bail!("translation prompt ({} tokens) exceeds context limit ({cols})", ids.len());
    }
    let limit = max_new.min(cols - ids.len());
    let out_ids = match &self.backend {
      DeviceBackend::Gpu(g) => self.run_gpu(&g.0, &g.1, &ids, limit, key)?,
      DeviceBackend::Cpu(on) => self.run_cpu(on, &ids, limit, key),
      DeviceBackend::Ane(..) => bail!("translator does not run on ANE"),
    };
    Ok(self.family.decode(&out_ids).trim().to_string())
  }

  /// Translates independent prompts together on GPU when supported; falls back to sequential
  /// [`Self::translate_prompt`] on CPU or when batched decode is unavailable.
  #[cfg(all(test, feature = "hub"))]
  pub(crate) fn translate_batch_prompts(
    &self,
    prompts: &[&str],
    max_new: usize,
  ) -> Result<Vec<String>> {
    let owned: Vec<FormattedPrompt> =
      prompts.iter().map(|&p| FormattedPrompt::Single(p.to_owned())).collect();
    let capped: Vec<(&FormattedPrompt, usize)> = owned.iter().map(|p| (p, max_new)).collect();
    self.translate_batch_prompts_capped(&capped)
  }

  fn encode_batch_prompts(
    &self,
    prompts: &[(&FormattedPrompt, usize)],
    cols: usize,
  ) -> Result<Vec<(Vec<u32>, usize)>> {
    let mut items = Vec::with_capacity(prompts.len());
    for (p, cap) in prompts {
      let ids = self.encode_prompt(p);
      if ids.len() + 1 >= cols {
        bail!("translation prompt ({} tokens) exceeds context limit ({cols})", ids.len());
      }
      items.push((ids, *cap));
    }
    Ok(items)
  }

  /// Translates independent `(prompt, max_new)` pairs, batching on GPU when supported.
  pub(crate) fn translate_batch_prompts_capped(
    &self,
    prompts: &[(&FormattedPrompt, usize)],
  ) -> Result<Vec<String>> {
    if prompts.is_empty() {
      return Ok(Vec::new());
    }
    if prompts.len() == 1 {
      return Ok(vec![self.translate_formatted(prompts[0].0, prompts[0].1)?]);
    }
    if let DeviceBackend::Gpu(g) = &self.backend {
      match &g.1 {
        OnGpu::Qwen35 { lm, rope } => {
          let cols = self.geom.max_pos.min(MAX_CTX);
          let items = self.encode_batch_prompts(prompts, cols)?;
          // `generate_batch_stream` schedules longest-first itself and returns caller order.
          let refs: Vec<&[u32]> = items.iter().map(|(ids, _)| ids.as_slice()).collect();
          let caps: Vec<usize> =
            items.iter().map(|(ids, cap)| (*cap).min(cols.saturating_sub(ids.len() + 1))).collect();
          let outs =
            lm.generate_batch_stream(&g.0, &refs, &caps, 32, |id| self.family.is_stop(id), rope)?;
          return Ok(self.decode_all(&outs));
        }
        OnGpu::Dense { lm, rope, .. } => {
          // The batched step handles a model with or without learned Q/K head norms (the kernel
          // skips them and rotates interleaved pairs); the Q8_0 KV pack needs hd %32 == 0.
          if prompts.len() >= 2
            && self.geom.head_dim.is_multiple_of(32)
            && self.geom.head_dim <= 128
          {
            return self.translate_dense_batched(&g.0, lm, rope, prompts);
          }
        }
        OnGpu::Gemma3 { lm, rope, .. } => {
          let cols = self.geom.max_pos.min(MAX_CTX);
          let items = self.encode_batch_prompts(prompts, cols)?;
          let refs: Vec<&[u32]> = items.iter().map(|(ids, _)| ids.as_slice()).collect();
          let caps: Vec<usize> = items.iter().map(|(_, cap)| *cap).collect();
          let lanes = dense_batch_lanes(&self.geom, items.len());
          let outs = lm.generate_batch_stream(
            &g.0,
            &refs,
            &caps,
            lanes,
            |id| self.family.is_stop(id),
            rope,
          )?;
          return Ok(self.decode_all(&outs));
        }
        OnGpu::Gemma4 { lm, .. } => {
          let cols = self.geom.max_pos.min(MAX_CTX);
          let items = self.encode_batch_prompts(prompts, cols)?;
          let lanes = dense_batch_lanes(&self.geom, items.len());
          let refs: Vec<&[u32]> = items.iter().map(|(ids, _)| ids.as_slice()).collect();
          let caps: Vec<usize> = items.iter().map(|(_, cap)| *cap).collect();
          let outs =
            lm.generate_batch_stream(&g.0, &refs, &caps, lanes, |id| self.family.is_stop(id))?;
          return Ok(self.decode_all(&outs));
        }
      }
    }
    prompts.iter().map(|(p, cap)| self.translate_formatted(p, *cap)).collect()
  }

  fn translate_dense_batched(
    &self,
    gpu: &Gpu,
    lm: &GpuLm,
    rope: &[f32],
    prompts: &[(&FormattedPrompt, usize)],
  ) -> Result<Vec<String>> {
    let cols = self.geom.max_pos.min(MAX_CTX);
    let items = self.encode_batch_prompts(prompts, cols)?;
    let lanes = dense_batch_lanes(&self.geom, items.len());
    let max_prompt_all = items.iter().map(|(ids, _)| ids.len()).max().unwrap_or(1);
    let max_need = items
      .iter()
      .map(|(ids, cap)| ids.len() + (*cap).min(cols.saturating_sub(ids.len() + 1)))
      .max()
      .unwrap_or(1);
    let buf_cols = max_need.min(cols);
    let bufs = lm.batch_buffers_q8(gpu, max_prompt_all, buf_cols, lanes, rope);
    let vocab = self.geom.vocab_size;

    let mut state = DenseBatchLoop {
      gpu,
      lm,
      bufs: &bufs,
      family: &self.family,
      items: &items,
      out: vec![Vec::new(); items.len()],
      sched: LaneScheduler::<ActiveLane>::from_lpt(lanes, items.len(), |i| items[i].0.len()),
      lanes,
      buf_cols,
      vocab,
      prefill_id_buf: gpu.buffer(max_prompt_all.max(1)),
      prefill_read: gpu.readback(1),
      pre_groups: Groups::new(),
      bits_buf: Vec::with_capacity(max_prompt_all),
      out_bufs: [gpu.buffer((DENSE_AHEAD + 1) * lanes), gpu.buffer((DENSE_AHEAD + 1) * lanes)],
      pos_bufs: [gpu.buffer(lanes), gpu.buffer(lanes)],
      read_buf: gpu.readback((DENSE_AHEAD + 1) * lanes),
      fresh_groups: [Groups::new(), Groups::new()],
      spec_groups: [Groups::new(), Groups::new()],
      tok_bits: vec![0.0f32; lanes],
      pos_bits: vec![0.0f32; lanes],
    };
    state.refill()?;
    drive_speculative(&mut state, |rec, meanwhile| gpu.finish(rec, meanwhile))?;

    Ok(self.decode_all(&state.out))
  }

  fn run_cpu(
    &self,
    on: &OnCpu,
    prompt: &[u32],
    max_new: usize,
    key: Option<&prefix::PrefixKey>,
  ) -> Vec<u32> {
    match on {
      // Gated DeltaNet keeps recurrent state, not an append-only KV cache: no prefix reuse.
      OnCpu::Qwen35 { lm, rope } => lm.generate(prompt, max_new, rope),
      OnCpu::Gemma3 { lm, rope } => lm.generate(prompt, max_new, rope),
      OnCpu::Gemma4(lm) => lm.generate(prompt, max_new),
      OnCpu::Dense { lm, rope, prefix } => {
        let prefill = prompt.len();
        let last_slot = prefill - 1;
        // Without a key the run is independent: leave the session's cache untouched.
        let mut run = key.map(|k| PrefixRun::begin(prefix, Some(k), prompt));
        // `Cache::ensure` grows it, so only the reused positions must already be stored.
        let (reuse, mut cache) = match run.as_mut() {
          Some(r) => r.take_or_build(
            last_slot,
            |c, reuse| reuse == 0 || c.cols() >= reuse,
            || lm.cache(prefill + max_new),
          ),
          None => (0, lm.cache(prefill + max_new)),
        };
        let mut scratch = lm.scratch();
        if prefill - 1 > reuse {
          let x = lm.embed(&prompt[reuse..last_slot]);
          lm.rows(&mut cache, x, reuse, rope, false);
        }
        let first = lm.step_argmax(&mut cache, &mut scratch, prompt[last_slot], last_slot, rope);
        let out = greedy(
          first,
          prefill,
          max_new,
          |id| self.family.is_stop(id),
          |tok, pos| lm.step_argmax(&mut cache, &mut scratch, tok, pos, rope),
        );
        if let Some(mut r) = run {
          r.restore(cache);
          r.commit();
        }
        out
      }
    }
  }

  fn run_gpu(
    &self,
    gpu: &Gpu,
    on: &OnGpu,
    prompt: &[u32],
    max_new: usize,
    key: Option<&prefix::PrefixKey>,
  ) -> Result<Vec<u32>> {
    let prefill = prompt.len();
    let cols = (prefill + max_new).min(self.geom.max_pos.min(MAX_CTX));
    let limit = max_new.min(cols.saturating_sub(prefill));
    if prefill == 0 || limit == 0 {
      return Ok(Vec::new());
    }
    let cap = prefill + limit + 1;
    let last_slot = prefill - 1;
    let vocab = self.geom.vocab_size;
    let is_stop = |id: u32| self.family.is_stop(id);

    match on {
      OnGpu::Dense { lm, rope, prefix } => match key {
        Some(k) => {
          let mut run = PrefixRun::begin(prefix, Some(k), prompt);
          // `Buffers` are reusable only while they still cover this call: `x`, `y`, `qkv`, ... are
          // sized from the `rows` given at creation and the KV cache from `cols`, so reusing a
          // smaller one would write out of bounds. Dropping it also drops its KV, so no prefix is
          // reused then: the run starts at token 0.
          let (reuse, bufs): (usize, GpuBuffers) = run.take_or_build(
            last_slot,
            |b, reuse| b.rows >= (last_slot - reuse).max(1) && b.cols >= prefill + limit,
            || lm.buffers(gpu, prefill.max(1), cols, rope),
          );
          let prefill_rows = last_slot - reuse;
          let out = {
            let (id_buf, read_buf) = run.slot.io.prepare(gpu, prompt, cap);
            decode_gpu_steps(
              GpuDecodeCtx { gpu, id_buf, read_buf, last_slot, limit },
              is_stop,
              |pass| {
                if prefill_rows > 0 {
                  lm.record_embed(pass, &bufs, (id_buf, reuse), prefill_rows, 0);
                  lm.record_rows(pass, &bufs, prefill_rows, reuse);
                }
              },
              |pass, slot| {
                lm.record_step(pass, &bufs, (id_buf, slot), slot);
                pass.argmax(&bufs.logits, (id_buf, slot + 1), vocab);
              },
            )
          }?;
          // A failed run may leave partial rows in the cache, so keep it only on success.
          run.restore(bufs);
          run.commit();
          Ok(out)
        }
        // Without a key the run is independent: leave the session's buffers untouched.
        None => {
          let mut local_io = RunIoSlot::default();
          let (id_buf, read_buf) = local_io.prepare(gpu, prompt, cap);
          let bufs = lm.buffers(gpu, prefill.max(1), cols, rope);
          decode_gpu_steps(
            GpuDecodeCtx { gpu, id_buf, read_buf, last_slot, limit },
            is_stop,
            |pass| {
              lm.record_embed(pass, &bufs, (id_buf, 0), last_slot, 0);
              lm.record_rows(pass, &bufs, last_slot, 0);
            },
            |pass, slot| {
              lm.record_step(pass, &bufs, (id_buf, slot), slot);
              pass.argmax(&bufs.logits, (id_buf, slot + 1), vocab);
            },
          )
        }
      },
      // Gated DeltaNet keeps recurrent state, not an append-only KV cache: no prefix reuse.
      OnGpu::Qwen35 { lm, rope } => {
        let mut local_io = RunIoSlot::default();
        let (id_buf, read_buf) = local_io.prepare(gpu, prompt, cap);
        let bufs = lm.buffers(gpu, prefill.max(1), cols, rope);
        decode_gpu_steps(
          GpuDecodeCtx { gpu, id_buf, read_buf, last_slot, limit },
          is_stop,
          |pass| {
            lm.record_embed(pass, &bufs, (id_buf, 0), last_slot, 0);
            lm.record_rows(pass, &bufs, last_slot, 0);
          },
          |pass, slot| {
            lm.record_step(pass, &bufs, (id_buf, slot), slot);
            pass.argmax(&bufs.logits, (id_buf, slot + 1), vocab);
          },
        )
      }
      // Sliding-window KV is an append-only cache: older rows stay valid while attention masks
      // each layer's window, so exact common-prefix reuse works the same as `OnGpu::Dense`. Always
      // lock `prefix` so keyless calls keep reusing buffers and clear stale prefix state.
      OnGpu::Gemma3 { lm, rope, prefix } => {
        let mut run = PrefixRun::begin(prefix, key, prompt);
        let (reuse, bufs) = run.take_or_build(
          last_slot,
          |b, reuse| b.rows >= (last_slot - reuse).max(1) && b.cols >= prefill + limit,
          || lm.buffers(gpu, prefill.max(1), cols, rope),
        );
        let prefill_rows = last_slot - reuse;
        let out = {
          let (id_buf, read_buf) = run.slot.io.prepare(gpu, prompt, cap);
          decode_gpu_steps(
            GpuDecodeCtx { gpu, id_buf, read_buf, last_slot, limit },
            is_stop,
            |pass| {
              if prefill_rows > 0 {
                lm.record_embed(pass, &bufs, (id_buf, reuse), prefill_rows, 0);
                lm.record_rows(pass, &bufs, prefill_rows, reuse);
              }
            },
            |pass, slot| {
              lm.record_step(pass, &bufs, (id_buf, slot), slot);
              pass.argmax(&bufs.logits, (id_buf, slot + 1), vocab);
            },
          )
        };
        // A failed run may leave partial rows in the cache, but dropping `run` clears the session:
        // keep the buffers either way.
        run.restore(bufs);
        let out = out?;
        run.commit();
        Ok(out)
      }
      // Sliding-window KV is append-only; lock `prefix` before `lm.cache` so even a direction-less
      // call clears stale session bookkeeping when it overwrites the shared cache.
      OnGpu::Gemma4 { lm, prefix } => {
        let mut run = PrefixRun::begin(prefix, key, prompt);
        let requested_reuse = run.plan(last_slot);
        let (mut guard, reused) =
          lm.cache_reused(gpu, (last_slot - requested_reuse).max(1), prefill.max(1), cols);
        let reuse = if reused { requested_reuse } else { 0 };
        run.rollback(reuse);
        let tokens = {
          let (id_buf, read_buf) = run.slot.io.prepare(gpu, prompt, cap);
          let gemma4::GpuCache { buffers, pre_groups, step_groups, ple } = guard.as_mut().unwrap();
          let bufs: &gemma4::GpuBuffers = buffers;
          let mut tokens = Vec::with_capacity(limit);
          let prefill_rows = last_slot - reuse;
          if prefill_rows > 0 {
            lm.fill_ple_tok(gpu, bufs, &prompt[reuse..last_slot], ple);
            let _ = gpu.run(pre_groups, id_buf, read_buf, 1, |pass| {
              lm.record_rows(pass, bufs, (id_buf, reuse), prefill_rows, reuse);
            })?;
          }
          let mut cur = prompt[last_slot];
          for i in 0..limit {
            let slot = last_slot + i;
            lm.fill_ple_tok(gpu, bufs, &[cur], ple);
            let got = gpu.run(step_groups, id_buf, read_buf, slot + 2, |pass| {
              lm.record_step(pass, bufs, (id_buf, slot), slot);
              pass.argmax(&bufs.logits, (id_buf, slot + 1), vocab);
            })?;
            let next = got[slot + 1].to_bits();
            if is_stop(next) {
              break;
            }
            tokens.push(next);
            cur = next;
          }
          Ok::<_, crate::Error>(tokens)
        }?;
        run.commit();
        Ok(tokens)
      }
    }
  }
}

/// The prompt template a model family uses, part of a [`prefix::PrefixKey`].
pub(super) fn template_id(arch: Arch) -> &'static str {
  match arch {
    Arch::HunyuanDense => "hunyuan-dense-chat",
    Arch::Qwen3 => "qwen3-chat",
    Arch::Qwen35 => "qwen35-inst-trans",
    Arch::Gemma3 => "gemma3-chat",
    Arch::Gemma4 => "gemma4-subtitle-chat",
    Arch::Llama => "riva-chat",
  }
}

/// The model's identity in a [`prefix::PrefixKey`]: the family and the geometry that shapes its
/// KV, so a differently sized model never shares a prefix.
pub(super) fn model_id(geom: &ModelGeom, arch: Arch) -> prefix::ModelId {
  prefix::ModelId {
    arch,
    layers: geom.layers,
    heads: geom.heads,
    kv_heads: geom.kv_heads,
    head_dim: geom.head_dim,
    vocab_size: geom.vocab_size,
  }
}

/// A per-cue generation cap that keeps short subtitle lines from stalling a batch.
pub(super) fn cue_max_new(source_text: &str, max_new: usize) -> usize {
  if max_new < 64 {
    return max_new;
  }
  let src_tokens = estimate_src_tokens(source_text);
  (src_tokens.saturating_mul(3) + 48).clamp(64, max_new)
}

pub(super) fn estimate_src_tokens(text: &str) -> usize {
  let mut n = 0usize;
  for tok in text.split_whitespace() {
    let mut cjk = 0usize;
    let mut non_cjk = 0usize;
    for c in tok.chars() {
      if is_cjk(c) {
        cjk += 1;
      } else {
        non_cjk += 1;
      }
    }
    n += cjk + non_cjk.div_ceil(4).max(usize::from(non_cjk > 0));
  }
  n.max(1)
}

/// Max concurrent dense decode lanes for a batched translation.
pub(super) fn dense_batch_lanes(geom: &ModelGeom, prompts: usize) -> usize {
  let max = if geom.hidden >= 2560 { 4 } else { 8 };
  prompts.min(max).max(1)
}

static NEXT_CLIENT_SCOPE: AtomicU64 = AtomicU64::new(1);

thread_local! {
  /// The client scope of this thread's translations, part of a [`prefix::PrefixKey`].
  ///
  /// One thread is one client here: `serve` handles each connection on its own thread, so two
  /// clients never share a cached prefix, while a CLI's consecutive cues run on one thread and
  /// reuse theirs. Ids come from a counter starting at 1 and are never reused, so a later thread
  /// can never read an earlier client's KV; `0` disables reuse entirely.
  static CLIENT_SCOPE: u64 = NEXT_CLIENT_SCOPE.fetch_add(1, Ordering::Relaxed);
}

pub(super) fn client_scope() -> u64 {
  // During thread teardown the scope is already gone; `0` disables reuse, never panics.
  CLIENT_SCOPE.try_with(|&id| id).unwrap_or(0)
}

pub(super) fn prefix_key_for(
  geom: &ModelGeom,
  arch: Arch,
  device: &Device,
  source_lang: Option<&str>,
  target_lang: &str,
  client_scope: u64,
) -> prefix::PrefixKey {
  prefix::PrefixKey {
    model_id: model_id(geom, arch),
    adapter_digest: None, // `Engine` holds no adapter.
    template_id: template_id(arch),
    source_lang: source_lang.map(str::to_owned),
    target_lang: target_lang.to_owned(),
    backend: device.api,
    precision: "f16", // The KV cache is F16 on the GPU and the CPU.
    client_scope,
  }
}
