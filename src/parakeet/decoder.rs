// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! TDT greedy decoding: GPU-resident in batches for 2-layer Q8_0 models when running on a GPU,
//! else on the CPU. A predictor of stacked LSTM layers over the last emitted token,
//! and a joint `out(relu(enc + pred(h)))` whose outputs are the token logits, then one logit per
//! duration (how many frames to advance). The encoder side of the joint is projected on the GPU.
//! Q8_0 weights stay Q8_0. Q4_0 and Q5_0 are stored as signed codes with the block scale, so an
//! LSTM step and a joint (V3's: 13.5 MB) stay in the performance cores' L2. Q4_K keeps nibbles
//! and the f32 products `d·scale` and `dmin·min` per 32 weights; the dot subtracts the minimum
//! in that pass. Q4_1 and Q5_1 expand to f32 because each block has a minimum. F32 and F16 ones
//! (some converted models) are kept as f32. Hotwords rank the token logits again when the model
//! picks a token (`hotwords`).

use std::sync::{Mutex, PoisonError};

use crate::cpu::{Matrix, argmax, matvecs_into};
use crate::error::{Result, bail};
use crate::gguf::{Gguf, TensorFile, Type};
use crate::gpu::{Buffer, Gpu, Groups, Linear};
use crate::hotwords::Boost;

/// TDT decisions executed per GPU submission in the batched GPU decoder.
const GPU_TDT_BATCH: usize = 64;
/// Words in the GPU TDT control/state buffer (`st[0..16]` state/config, `st[16..32]` durations).
const GPU_ST_WORDS: usize = 32;
/// Maximum duration logits supported by the GPU TDT decoder state buffer.
const GPU_MAX_DURATIONS: usize = 16;

struct GpuLstm {
  wx: Linear,
  wh: Linear,
}

struct GpuState {
  st: Buffer,
  st_read: Buffer,
  lstm_state: Buffer,
  x: Buffer,
  gx: Buffer,
  gh: Buffer,
  pred: Buffer,
  part: Buffer,
  part_read: Buffer,
  out: Buffer,
  out_read: Buffer,
  /// Zeroed 4-word dummy buffer bound when `has_boost == false` (never read by `tdt_step`).
  dummy_boost: Buffer,
  max_out: usize,
  last_enc_cap: usize,
  batch_groups: Groups,
  step_groups: Groups,
  read_groups: Groups,
  zeros_state: Vec<f32>,
}

struct GpuDecoder {
  embed: Linear,
  lstm: [GpuLstm; 2],
  pred_w: Linear,
  out_w: Linear,
  tok_wgs: usize,
  outputs: usize,
  st: Mutex<Option<GpuState>>,
}

impl GpuDecoder {
  fn try_load(
    g: &Gguf,
    gpu: &Gpu,
    hidden: usize,
    joint: usize,
    n_layers: usize,
    outputs: usize,
    durations: &[usize],
  ) -> Result<Option<Self>> {
    if n_layers != 2
      || !hidden.is_multiple_of(32)
      || !joint.is_multiple_of(32)
      || hidden == 0
      || joint == 0
      || durations.len() > GPU_MAX_DURATIONS
    {
      return Ok(None);
    }
    let is_q8 =
      |name: &str, dims: &[usize]| -> Result<bool> { Ok(g.tensor(name, dims)?.ty == Type::Q8_0) };
    let all_q8 = is_q8("pred.embed.weight", &[hidden, outputs - durations.len()])?
      && is_q8("pred.lstm.0.Wx", &[hidden, 4 * hidden])?
      && is_q8("pred.lstm.0.Wh", &[hidden, 4 * hidden])?
      && is_q8("pred.lstm.1.Wx", &[hidden, 4 * hidden])?
      && is_q8("pred.lstm.1.Wh", &[hidden, 4 * hidden])?
      && is_q8("joint.pred.weight", &[hidden, joint])?
      && is_q8("joint.out.weight", &[joint, outputs])?;
    if !all_q8 {
      return Ok(None);
    }
    let classes = outputs - durations.len();
    let t_f32 = |name: &str, dims: &[usize]| g.tensor(name, dims).and_then(|t| t.to_f32());
    let embed = gpu.linear(&[g.tensor("pred.embed.weight", &[hidden, classes])?], &[])?;
    let load_lstm = |l: usize| -> Result<GpuLstm> {
      let bias = t_f32(&format!("pred.lstm.{l}.bias"), &[4 * hidden])?;
      let wx =
        gpu.linear(&[g.tensor(&format!("pred.lstm.{l}.Wx"), &[hidden, 4 * hidden])?], &bias)?;
      let wh =
        gpu.linear(&[g.tensor(&format!("pred.lstm.{l}.Wh"), &[hidden, 4 * hidden])?], &[])?;
      Ok(GpuLstm { wx, wh })
    };
    let lstm = [load_lstm(0)?, load_lstm(1)?];
    let pred_b = t_f32("joint.pred.bias", &[joint])?;
    let pred_w = gpu.linear(&[g.tensor("joint.pred.weight", &[hidden, joint])?], &pred_b)?;
    let out_b = t_f32("joint.out.bias", &[outputs])?;
    let out_w = gpu.linear(&[g.tensor("joint.out.weight", &[joint, outputs])?], &out_b)?;
    let tok_wgs = classes.div_ceil(8);
    Ok(Some(Self { embed, lstm, pred_w, out_w, tok_wgs, outputs, st: Mutex::new(None) }))
  }

  #[allow(clippy::too_many_arguments)]
  fn ensure_state<'a>(
    slot: &'a mut Option<GpuState>,
    gpu: &Gpu,
    hidden: usize,
    joint: usize,
    outputs: usize,
    tok_wgs: usize,
    n_dur: usize,
    frames: usize,
    enc_cap: usize,
  ) -> &'a mut GpuState {
    let want_out = (frames * 2).clamp(1024, 16384);
    let rebuild = slot.as_ref().is_none_or(|s| s.max_out < want_out);
    if rebuild {
      let max_out = slot.as_ref().map_or(want_out, |s| s.max_out.max(want_out));
      let part_len = outputs.max(tok_wgs * 2 + n_dur);
      *slot = Some(GpuState {
        st: gpu.buffer(GPU_ST_WORDS),
        st_read: gpu.readback(GPU_ST_WORDS),
        lstm_state: gpu.buffer(4 * hidden),
        x: gpu.buffer(hidden),
        gx: gpu.buffer(4 * hidden),
        gh: gpu.buffer(4 * hidden),
        pred: gpu.buffer(joint),
        part: gpu.buffer(part_len),
        part_read: gpu.readback(outputs),
        out: gpu.buffer(max_out * 2),
        out_read: gpu.readback(max_out * 2),
        dummy_boost: gpu.buffer(4),
        max_out,
        last_enc_cap: enc_cap,
        batch_groups: Groups::new(),
        step_groups: Groups::new(),
        read_groups: Groups::new(),
        zeros_state: vec![0.0; 4 * hidden],
      });
    }
    let s = slot.as_mut().unwrap();
    if s.last_enc_cap != enc_cap {
      s.batch_groups.clear();
      s.step_groups.clear();
      s.last_enc_cap = enc_cap;
    }
    s
  }
}

/// Embedding table streamed row-by-row from the GGUF file when file-backed.
enum EmbedTable {
  File(TensorFile),
  Memory(Matrix),
}

impl EmbedTable {
  fn load(g: &Gguf, name: &str, width: usize, rows: usize) -> Result<Self> {
    let t = g.tensor(name, &[width, rows])?;
    if let Some(file) = t.row_file()? {
      Ok(Self::File(file))
    } else {
      Ok(Self::Memory(Matrix::new(&t)?))
    }
  }

  fn row_into(&self, row: usize, raw: &mut Vec<u8>, out: &mut [f32]) -> Result<()> {
    match self {
      Self::File(file) => file.row_into(row, raw, out),
      Self::Memory(mat) => {
        if row >= mat.len() {
          bail!("parakeet embedding row {row} out of bounds ({})", mat.len());
        }
        mat.row_into(row, out);
        Ok(())
      }
    }
  }
}

pub struct Decoder {
  hidden: usize,
  joint: usize,
  /// Token classes, blank included.
  classes: usize,
  blank: usize,
  durations: Vec<usize>,
  /// How many symbols the search may emit: per frame, or over the whole clip.
  budget: SymbolBudget,
  kind: DecoderKind,
}

struct CpuDecoder {
  /// `[classes][hidden]`
  embed: EmbedTable,
  lstm: Vec<Lstm>,
  /// `[joint][hidden]`
  pred_w: Matrix,
  pred_b: Vec<f32>,
  /// `[classes + durations][joint]`
  out_w: Matrix,
  out_b: Vec<f32>,
}

enum DecoderKind {
  Cpu(Box<CpuDecoder>),
  Gpu(Box<GpuDecoder>),
}

struct Lstm {
  /// `[4·hidden][hidden]`, gates i, f, g, o.
  wx: Matrix,
  wh: Matrix,
  /// `bias_ih + bias_hh`
  bias: Vec<f32>,
}

/// How many symbols the search may emit: `PerFrame` resets on each frame advance, `Global`
/// counts every decision of the clip (Parakeet Ultra's `max_symbols` per frame overall).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SymbolBudget {
  PerFrame(usize),
  Global(usize),
}

impl Decoder {
  pub fn new(g: &Gguf, classes: usize, blank: usize, gpu: Option<&Gpu>) -> Result<Self> {
    let u = |key: &str| g.get::<u32>(&format!("stt.parakeet.{key}")).map(|v| v as usize);
    let (hidden, joint) = (u("predictor.hidden")?, u("joint.hidden")?);
    let durations = g.array::<i32>("stt.parakeet.tdt.durations")?;
    let max_symbols = u("tdt.max_symbols")?;
    g.check("stt.parakeet.joint.activation", &["relu"])?;
    g.check("stt.parakeet.predictor.vocab", &[classes as u32])?;
    if u("joint.num_extra_outputs")? != durations.len() || durations.iter().any(|&d| d < 0) {
      bail!("TDT durations {durations:?} don't match the joint's extra outputs");
    }
    if durations.is_empty() {
      bail!("TDT durations are empty");
    }
    let global = match g.optional::<&str>("stt.parakeet.tdt.symbol_budget")? {
      None | Some("per_frame") => false,
      Some("global") => true,
      Some(other) => bail!("stt.parakeet.tdt.symbol_budget is {other:?}"),
    };
    if max_symbols == 0 {
      bail!("stt.parakeet.tdt.max_symbols is 0");
    }
    if hidden == 0 || joint == 0 {
      bail!("parakeet: predictor.hidden {hidden} or joint.hidden {joint} is 0");
    }
    if classes == 0 || blank >= classes {
      bail!("parakeet: {classes} token classes, blank {blank}");
    }
    let budget =
      if global { SymbolBudget::Global(max_symbols) } else { SymbolBudget::PerFrame(max_symbols) };
    let n_layers = u("predictor.n_layers")?;
    let durations: Vec<usize> = durations.into_iter().map(|d| d as usize).collect();
    let outputs = classes + durations.len();
    let kind = if let Some(gpu) = gpu
      && let Some(gd) = GpuDecoder::try_load(g, gpu, hidden, joint, n_layers, outputs, &durations)?
    {
      DecoderKind::Gpu(Box::new(gd))
    } else {
      let t = |name: &str, dims: &[usize]| g.tensor(name, dims).and_then(|t| t.to_f32());
      let q = |name: &str, dims: &[usize]| g.tensor(name, dims).and_then(|t| Matrix::new(&t));
      let lstm = (0..n_layers)
        .map(|l| {
          Ok(Lstm {
            wx: q(&format!("pred.lstm.{l}.Wx"), &[hidden, 4 * hidden])?,
            wh: q(&format!("pred.lstm.{l}.Wh"), &[hidden, 4 * hidden])?,
            bias: t(&format!("pred.lstm.{l}.bias"), &[4 * hidden])?,
          })
        })
        .collect::<Result<_>>()?;
      DecoderKind::Cpu(Box::new(CpuDecoder {
        embed: EmbedTable::load(g, "pred.embed.weight", hidden, classes)?,
        lstm,
        pred_w: q("joint.pred.weight", &[hidden, joint])?,
        pred_b: t("joint.pred.bias", &[joint])?,
        out_w: q("joint.out.weight", &[joint, outputs])?,
        out_b: t("joint.out.bias", &[outputs])?,
      }))
    };
    Ok(Self { hidden, joint, classes, blank, durations, budget, kind })
  }

  pub(super) fn is_gpu(&self) -> bool {
    matches!(self.kind, DecoderKind::Gpu(_))
  }

  fn init_gpu_state(&self, frames: usize, max_out: usize, tok_wgs: usize) -> [u32; GPU_ST_WORDS] {
    let (max_symbols, global) = match self.budget {
      SymbolBudget::PerFrame(n) => (n as u32, 0u32),
      SymbolBudget::Global(n) => (n as u32, 1u32),
    };
    let left = if global != 0 {
      (max_symbols as usize).saturating_mul(frames).min(u32::MAX as usize) as u32
    } else {
      u32::MAX
    };
    let mut st = [0u32; GPU_ST_WORDS];
    st[0] = 0; // t
    st[1] = frames as u32;
    st[2] = 0; // token
    st[3] = 1; // emitted (run initial predictor step on zero input)
    st[4] = 0; // symbols
    st[5] = left;
    st[6] = 0; // out_len
    st[7] = u32::from(frames == 0 || (global != 0 && left == 0));
    st[8] = 1; // zero_input for initial step
    st[9] = max_out as u32;
    st[10] = global;
    st[11] = max_symbols;
    st[12] = self.blank as u32;
    st[13] = self.classes as u32;
    st[14] = self.durations.len() as u32;
    st[15] = (tok_wgs * 2) as u32;
    for (dst, &d) in st[16..].iter_mut().zip(&self.durations) {
      *dst = d as u32;
    }
    st
  }

  /// Runs TDT decoding directly over a GPU-resident encoder buffer `enc` (`[frames][enc_width]`).
  pub(super) fn decode_gpu(
    &self,
    gpu: &Gpu,
    enc: &Buffer,
    frames: usize,
    enc_width: usize,
    enc_cap: usize,
    boost: Option<&Boost>,
  ) -> Result<Vec<(u32, u32)>> {
    let DecoderKind::Gpu(gd) = &self.kind else {
      unreachable!("decode_gpu called on CPU decoder");
    };
    if frames == 0 || enc_width == 0 {
      return Ok(Vec::new());
    }
    let mut guard = gd.st.lock().unwrap_or_else(PoisonError::into_inner);
    let s = GpuDecoder::ensure_state(
      &mut guard,
      gpu,
      self.hidden,
      self.joint,
      gd.outputs,
      gd.tok_wgs,
      self.durations.len(),
      frames,
      enc_cap,
    );
    let init = self.init_gpu_state(frames, s.max_out, gd.tok_wgs);
    let init_f32: [f32; GPU_ST_WORDS] = init.map(f32::from_bits);
    gpu.write(&s.st, &init_f32);
    gpu.write(&s.lstm_state, &s.zeros_state);

    let record_pred = |p: &mut crate::gpu::Pass| {
      p.tdt_embed(&s.st, &gd.embed, &s.x);
      p.tdt_gemv_cond(&s.st, (&s.x, 0), &gd.lstm[0].wx, &s.gx, true);
      p.tdt_gemv_cond(&s.st, (&s.lstm_state, 0), &gd.lstm[0].wh, &s.gh, false);
      p.tdt_lstm_update(&s.st, &s.gx, &s.gh, &s.lstm_state, &s.x, self.hidden, 0);
      p.tdt_gemv_cond(&s.st, (&s.x, 0), &gd.lstm[1].wx, &s.gx, true);
      p.tdt_gemv_cond(&s.st, (&s.lstm_state, 2 * self.hidden), &gd.lstm[1].wh, &s.gh, false);
      p.tdt_lstm_update(&s.st, &s.gx, &s.gh, &s.lstm_state, &s.x, self.hidden, 1);
      p.tdt_gemv_cond(&s.st, (&s.x, 0), &gd.pred_w, &s.pred, true);
    };

    // Hotwords path: pack the Boost automaton onto the GPU for the same batched loop; keep the
    // per-decision logits readback only if a bonus is negative or non-finite.
    let mut boost_buf = None;
    let mut boost_groups = Groups::new();
    let mut boost_start = None;
    if let Some(boost) = boost {
      if let Some(packed) = boost.pack_gpu(self.classes, self.blank) {
        let buf = gpu.buffer(packed.len());
        gpu.write(&buf, bytemuck::cast_slice(&packed));
        boost_buf = Some(buf);
        boost_start = Some(boost.start() as u32);
      } else {
        let mut out = Vec::new();
        let mut st = init;
        let mut at = boost.start();
        let (max_symbols, global) = match self.budget {
          SymbolBudget::PerFrame(n) => (n, false),
          SymbolBudget::Global(n) => (n, true),
        };
        let mut t = 0usize;
        let mut symbols = 0usize;
        let mut left = if global { max_symbols.saturating_mul(frames) } else { usize::MAX };
        let mut logits = vec![0.0f32; gd.outputs];
        while t < frames && left > 0 {
          let got = gpu.run(&mut s.step_groups, &s.part, &s.part_read, gd.outputs, |p| {
            record_pred(p);
            p.tdt_joint_out(&s.st, (enc, enc_width), &s.pred, &gd.out_w, &s.part, gd.outputs, true);
          })?;
          logits.copy_from_slice(&got);
          let (mut token, d) = choose(&mut logits, self.classes, self.blank, Some((boost, at)));
          if global && self.durations[d] == 0 && repeats_pair(&out, t, token) {
            token = self.blank;
          }
          st[8] = 0;
          if token != self.blank {
            out.push((token as u32, t as u32));
            at = boost.next(at, token);
            st[2] = token as u32;
            st[3] = 1;
          } else {
            st[3] = 0;
          }
          if global {
            left -= 1;
            t += if token == self.blank { self.durations[d].max(1) } else { self.durations[d] };
          } else {
            t += self.durations[d];
            symbols += 1;
            if self.durations[d] != 0 {
              symbols = 0;
            } else if symbols >= max_symbols || token == self.blank {
              t += 1;
              symbols = 0;
            }
          }
          st[0] = t as u32;
          st[7] = u32::from(t >= frames || (global && left == 0));
          gpu.write(&s.st, &st.map(f32::from_bits));
        }
        return Ok(out);
      }
    }

    if let Some(start) = boost_start {
      let mut st_init = init;
      st_init[15] = start;
      gpu.write(&s.st, &st_init.map(f32::from_bits));
    }

    let mut out = Vec::new();
    let global = matches!(self.budget, SymbolBudget::Global(_));
    loop {
      let (groups, bb, count, has_boost) = match boost_buf.as_ref() {
        Some(bb) => (&mut boost_groups, bb, self.classes, true),
        None => (&mut s.batch_groups, &s.dummy_boost, gd.tok_wgs, false),
      };
      let st_raw = gpu.run(groups, &s.st, &s.st_read, 16, |p| {
        for _ in 0..GPU_TDT_BATCH {
          record_pred(p);
          p.tdt_joint_out(
            &s.st,
            (enc, enc_width),
            &s.pred,
            &gd.out_w,
            &s.part,
            gd.outputs,
            has_boost,
          );
          p.tdt_step(&s.st, &s.part, bb, &s.out, count, has_boost);
        }
      })?;
      let mut st = [0u32; 16];
      for (dst, &v) in st.iter_mut().zip(&st_raw) {
        *dst = v.to_bits();
      }
      if st[7] == 0 {
        continue;
      }
      let out_len = st[6] as usize;
      let t = st[0] as usize;
      let left = st[5] as usize;
      let done = t >= frames || (global && left == 0);
      if out_len == 0 {
        break;
      }
      let raw_pairs = gpu.run(&mut s.read_groups, &s.out, &s.out_read, out_len * 2, |_| {})?;
      // Only the global budget checks for ABABA cycles across output buffer boundaries.
      let keep = if global && !done { 4 } else { 0 };
      let history = flush_gpu_output(&mut out, &raw_pairs, keep);
      if done {
        break;
      }
      if !history.is_empty() {
        gpu.write(&s.out, history);
      }
      let mut resume = self.init_gpu_state(frames, s.max_out, gd.tok_wgs);
      resume[..16].copy_from_slice(&st);
      resume[6] = keep as u32;
      resume[7] = 0;
      gpu.write(&s.st, &resume.map(f32::from_bits));
    }
    Ok(out)
  }

  /// Greedy search over `enc`, rows of `width` that start with the joint's encoder projection
  /// (with bias), biased by `boost`. Returns `(token, frame)` pairs. The first predictor input and
  /// state are zeros.
  pub fn decode(
    &self,
    enc: &[f32],
    width: usize,
    boost: Option<&Boost>,
  ) -> Result<Vec<(u32, u32)>> {
    let DecoderKind::Cpu(cpu) = &self.kind else {
      unreachable!("decode called on GPU decoder");
    };
    if width == 0 {
      return Ok(Vec::new());
    }
    let j = self.joint;
    let state_len = 2 * cpu.lstm.len() * self.hidden;
    let mut sc = DecoderScratch {
      state: vec![0.0; state_len],
      next: vec![0.0; state_len],
      raw: Vec::new(),
      x: vec![0.0; self.hidden],
      gx: vec![0.0; 4 * self.hidden],
      gh: vec![0.0; 4 * self.hidden],
      pred: vec![0.0; j],
      z: vec![0.0; j],
      logits: vec![0.0; cpu.out_w.len()],
    };
    self.predict(None, &mut sc)?;
    let mut at = boost.map_or(0, Boost::start);
    let mut err = None;
    let out = greedy(enc.len() / width, self.blank, &self.durations, self.budget, |t, emitted| {
      if err.is_some() {
        return (self.blank, 0);
      }
      if let Some(token) = emitted {
        std::mem::swap(&mut sc.state, &mut sc.next);
        if let Err(e) = self.predict(Some(token), &mut sc) {
          err = Some(e);
          return (self.blank, 0);
        }
        at = boost.map_or(0, |b| b.next(at, token));
      }
      self.joint(&enc[t * width..][..j], &mut sc, boost.map(|b| (b, at)))
    });
    if let Some(e) = err {
      return Err(e);
    }
    Ok(out)
  }

  /// One step of the LSTM layers from `sc.state` (per layer h, then c) on the embedding of `token`,
  /// or zeros. Writes the next state to `sc.next` and the joint's predictor projection to
  /// `sc.pred`.
  fn predict(&self, token: Option<usize>, sc: &mut DecoderScratch) -> Result<()> {
    let DecoderKind::Cpu(cpu) = &self.kind else {
      unreachable!("predict called on GPU decoder");
    };
    let n = self.hidden;
    match token {
      None => sc.x.fill(0.0),
      Some(t) => cpu.embed.row_into(t, &mut sc.raw, &mut sc.x)?,
    }
    for ((l, s), out) in
      cpu.lstm.iter().zip(sc.state.chunks_exact(2 * n)).zip(sc.next.chunks_exact_mut(2 * n))
    {
      let (h, c) = s.split_at(n);
      matvecs_into([(&l.wx, &sc.x, &mut sc.gx), (&l.wh, h, &mut sc.gh)]);
      let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
      let gate = |i: usize| sc.gx[i] + sc.gh[i] + l.bias[i];
      let (nh, nc) = out.split_at_mut(n);
      for k in 0..n {
        let (i, f, g, o) = (gate(k), gate(n + k), gate(2 * n + k), gate(3 * n + k));
        nc[k] = sigmoid(f) * c[k] + sigmoid(i) * g.tanh();
        nh[k] = sigmoid(o) * nc[k].tanh();
      }
      sc.x.copy_from_slice(nh);
    }
    matvecs_into([(&cpu.pred_w, &sc.x, &mut sc.pred)]);
    for (d, b) in sc.pred.iter_mut().zip(&cpu.pred_b) {
      *d += b;
    }
    Ok(())
  }

  /// The joint's token and duration index for one frame, with `boost` in its state.
  fn joint(
    &self,
    enc: &[f32],
    sc: &mut DecoderScratch,
    boost: Option<(&Boost, usize)>,
  ) -> (usize, usize) {
    let DecoderKind::Cpu(cpu) = &self.kind else {
      unreachable!("joint called on GPU decoder");
    };
    for ((z, &e), &p) in sc.z.iter_mut().zip(enc).zip(&sc.pred) {
      *z = (e + p).max(0.0);
    }
    matvecs_into([(&cpu.out_w, &sc.z, &mut sc.logits)]);
    for (d, b) in sc.logits.iter_mut().zip(&cpu.out_b) {
      *d += b;
    }
    choose(&mut sc.logits, self.classes, self.blank, boost)
  }
}

struct DecoderScratch {
  state: Vec<f32>,
  next: Vec<f32>,
  raw: Vec<u8>,
  x: Vec<f32>,
  gx: Vec<f32>,
  gh: Vec<f32>,
  pred: Vec<f32>,
  z: Vec<f32>,
  logits: Vec<f32>,
}

/// The token and duration index of the joint's `logits` (`classes` tokens, then durations), each
/// the first maximum; `boost` picks a non-blank token again.
fn choose(
  logits: &mut [f32],
  classes: usize,
  blank: usize,
  boost: Option<(&Boost, usize)>,
) -> (usize, usize) {
  let (tokens, durations) = logits.split_at_mut(classes);
  let token = match (argmax(tokens), boost) {
    (token, Some((b, state))) if token != blank => b.pick(state, tokens, blank),
    (token, _) => token,
  };

  (token, argmax(durations))
}

/// Append completed token/frame pairs. The GPU returns the retained history again on the next
/// readback, so it must appear only in that later batch.
fn flush_gpu_output<'a>(out: &mut Vec<(u32, u32)>, words: &'a [f32], keep: usize) -> &'a [f32] {
  let (completed, history) = words.split_at(words.len() - 2 * keep);
  for &[token, frame] in completed.as_chunks::<2>().0 {
    out.push((token.to_bits(), frame.to_bits()));
  }
  history
}

/// In ABABA, the last AB and the proposed A must all be on the current frame.
/// The first pair can come from real speech on preceding frames.
fn repeats_pair(out: &[(u32, u32)], frame: usize, token: usize) -> bool {
  matches!(out, [.., (a, _), (b, _), (c, start), (d, _)]
    if *start == frame as u32 && a == c && b == d && *a == token as u32)
}

/// TDT greedy search over `frames`, as `decode_tdt_greedy` in transcribe.cpp's
/// `src/arch/parakeet/decoder.cpp`. `joint(t, emitted)` scores frame t and returns the token and
/// duration index; `emitted` is the token of the previous decision if it emitted one, for the
/// predictor to step on. A token is emitted at the current frame; then the frame advances by the
/// duration, and a blank of duration 0 moves on one frame. `budget`: decisions on one frame are
/// capped at `SymbolBudget::PerFrame`'s count, or `SymbolBudget::Global`'s over the whole clip,
/// `max_symbols` times the frames (saturating, so a crafted value can't overflow).
fn greedy(
  frames: usize,
  blank: usize,
  durations: &[usize],
  budget: SymbolBudget,
  mut joint: impl FnMut(usize, Option<usize>) -> (usize, usize),
) -> Vec<(u32, u32)> {
  let (max_symbols, global) = match budget {
    SymbolBudget::PerFrame(n) => (n, false),
    SymbolBudget::Global(n) => (n, true),
  };
  let (mut out, mut t, mut symbols, mut emitted) = (Vec::new(), 0, 0, None);
  let mut left = if global { max_symbols.saturating_mul(frames) } else { usize::MAX };
  while t < frames && left > 0 {
    let (token, d) = joint(t, emitted.take());
    // A global budget lets a zero-duration cycle consume the rest of the clip.
    // Treat the stalled repeat as a blank so the predictor keeps its last real token.
    let token =
      if global && durations[d] == 0 && repeats_pair(&out, t, token) { blank } else { token };
    if token != blank {
      out.push((token as u32, t as u32));
      emitted = Some(token);
    }

    if global {
      left -= 1;
      t += if token == blank { durations[d].max(1) } else { durations[d] };
      continue;
    }

    t += durations[d];
    symbols += 1;
    if durations[d] != 0 {
      symbols = 0;
    } else if symbols >= max_symbols || token == blank {
      t += 1;
      symbols = 0;
    }
  }
  out
}

#[cfg(test)]
mod tests {
  use crate::hotwords::Boost;

  const BLANK: usize = 9;

  #[test]
  fn gpu_output_retains_cycle_history_without_repeating_tokens() {
    let mut out = Vec::new();
    let first = [8, 0, 1, 1, 2, 1, 1, 2, 2, 2].map(f32::from_bits);
    let history = super::flush_gpu_output(&mut out, &first, 4);
    assert_eq!(history, &first[2..]);
    let mut next = history.to_vec();
    next.extend([7, 3].map(f32::from_bits));
    let history = super::flush_gpu_output(&mut out, &next, 4);
    assert!(super::flush_gpu_output(&mut out, history, 0).is_empty());
    assert_eq!(out, [(8, 0), (1, 1), (2, 1), (1, 2), (2, 2), (7, 3)]);
  }

  /// Per decision: the frame, and the token passed to the predictor.
  type Calls = Vec<(usize, Option<usize>)>;

  /// `greedy` over scripted decisions.
  fn run(
    frames: usize,
    durations: &[usize],
    script: &[(usize, usize)],
  ) -> (Vec<(u32, u32)>, Calls) {
    run_budget(frames, durations, super::SymbolBudget::PerFrame(10), script)
  }

  fn run_budget(
    frames: usize,
    durations: &[usize],
    budget: super::SymbolBudget,
    script: &[(usize, usize)],
  ) -> (Vec<(u32, u32)>, Calls) {
    let mut calls = Vec::new();
    let mut script = script.iter();
    let out = super::greedy(frames, BLANK, durations, budget, |t, emitted| {
      calls.push((t, emitted));
      *script.next().expect("script too short")
    });
    assert!(script.next().is_none(), "script too long");
    (out, calls)
  }

  #[test]
  fn blank_moves_on_and_tokens_stay() {
    // Duration indices map to the metadata values: 2 → 3 frames.
    let script = [(BLANK, 0), (5, 0), (6, 2), (BLANK, 1), (7, 1)];
    let (out, calls) = run(6, &[0, 1, 3], &script);
    assert_eq!(out, [(5, 1), (6, 1), (7, 5)]);
    assert_eq!(calls, [(0, None), (1, None), (1, Some(5)), (4, Some(6)), (5, None)]);
  }

  #[test]
  fn ten_decisions_per_frame() {
    // Frame 0: ten tokens of duration 0, then the cap moves on. Frame 1: nine tokens and a blank
    // of duration 0, which is the tenth decision.
    let mut script = vec![(5, 0); 19];
    script.extend([(BLANK, 0), (6, 1)]);
    let (out, calls) = run(3, &[0, 1], &script);
    let frames: Vec<u32> = out.iter().map(|&(_, t)| t).collect();
    assert_eq!(frames, [vec![0; 10], vec![1; 9], vec![2]].concat());
    assert_eq!(calls.iter().filter(|c| c.0 == 1).count(), 10);
  }

  #[test]
  fn global_cycle_advances_without_feeding_the_repeat_to_the_predictor() {
    // A word and its punctuation start repeating without consuming audio.
    let script = [(5, 1), (6, 1), (5, 0), (6, 0), (5, 0), (7, 1)];
    let (out, calls) = run_budget(4, &[0, 1], super::SymbolBudget::Global(10), &script);
    assert_eq!(out, [(5, 0), (6, 1), (5, 2), (6, 2), (7, 3)]);
    assert_eq!(calls[4..], [(2, Some(6)), (3, None)]);
  }

  #[test]
  fn global_repeats_can_progress_or_form_a_different_word() {
    // Repeats across frames, a repeated pair ending with a positive duration,
    // and a same-frame ABA without a preceding AB are all valid.
    let script = [(5, 1), (6, 1), (5, 1), (6, 0), (5, 0), (6, 1), (7, 0), (5, 0), (7, 0), (8, 1)];
    let (out, _) = run_budget(5, &[0, 1], super::SymbolBudget::Global(10), &script);
    assert_eq!(
      out,
      [(5, 0), (6, 1), (5, 2), (6, 3), (5, 3), (6, 3), (7, 4), (5, 4), (7, 4), (8, 4)]
    );
  }

  #[test]
  fn global_budget() {
    // Twelve tokens on frame 0, past the per-frame cap of 10, and a blank; then the budget of
    // 10 · 2 decisions ends the search on frame 1, without a blank.
    let mut script: Vec<_> = (0..12).map(|n| (n % 5, 0)).collect();
    script.push((BLANK, 0));
    script.extend((0..7).map(|n| (n, 0)));
    let (out, calls) = run_budget(2, &[0, 1], super::SymbolBudget::Global(10), &script);
    let frames: Vec<u32> = out.iter().map(|&(_, t)| t).collect();
    assert_eq!(frames, [vec![0; 12], vec![1; 7]].concat());
    assert_eq!(calls.len(), 20);
  }

  #[test]
  fn global_budget_saturates() {
    // `usize::MAX` symbols over two frames would overflow `max_symbols * frames`; the search
    // runs its script instead of panicking.
    let mut script = vec![(5, 0); 3];
    script.extend([(BLANK, 1); 2]);
    let (out, calls) = run_budget(2, &[0, 1], super::SymbolBudget::Global(usize::MAX), &script);
    assert_eq!(out, [(5, 0), (5, 0), (5, 0)]);
    assert_eq!(calls.len(), 5);
    assert_eq!(super::SymbolBudget::Global(usize::MAX), super::SymbolBudget::Global(usize::MAX));
    assert_ne!(super::SymbolBudget::Global(1), super::SymbolBudget::PerFrame(1));
  }

  #[test]
  fn hotwords_rank_tokens_not_blank() {
    // The term 4 5: from 4, token 5 earns 3.
    let boost = Boost::new(&[(vec![4, 5], 1)], 3.0, None);
    let after = boost.next(boost.start(), 4);
    // Logits of tokens 0..10 (blank 9), then of two durations.
    let mut logits = vec![0.0; 12];
    (logits[6], logits[5], logits[BLANK], logits[11]) = (2.0, 0.0, 1.0, 1.0);
    let plain = super::choose(&mut logits.clone(), 10, BLANK, None);
    assert_eq!(plain, (6, 1));
    assert_eq!(super::choose(&mut logits.clone(), 10, BLANK, Some((&boost, after))), (5, 1));
    // Where the model picks blank, blank it stays, however near the term's token.
    logits[BLANK] = 2.5;
    assert_eq!(super::choose(&mut logits, 10, BLANK, Some((&boost, after))), (BLANK, 1));
  }

  #[test]
  fn tdt_step_boost_matches_cpu_adverse_cases() {
    use super::{GPU_ST_WORDS, SymbolBudget, choose, repeats_pair};
    use crate::gpu::{Gpu, Groups};

    let gpu = Gpu::new(false, None).expect("gpu init");
    let classes = 300usize;
    let blank = 299usize;
    let durations = [0usize, 1, 3];
    let max_out = 8usize;
    let frames = 20usize;

    let run_case = |boost: &Boost, budget: SymbolBudget, steps: &[(Vec<f32>, usize)]| {
      let packed = boost.pack_gpu(classes, blank).expect("pack boost");
      let st_buf = gpu.buffer(GPU_ST_WORDS);
      let st_read = gpu.readback(GPU_ST_WORDS);
      let part_buf = gpu.buffer(classes + durations.len());
      let boost_buf = gpu.buffer(packed.len());
      let out_buf = gpu.buffer(max_out * 2);
      let out_read = gpu.readback(max_out * 2);
      let mut groups = Groups::new();
      let mut read_groups = Groups::new();
      gpu.write(&boost_buf, bytemuck::cast_slice(&packed));

      let (max_symbols, global) = match budget {
        SymbolBudget::PerFrame(n) => (n, false),
        SymbolBudget::Global(n) => (n, true),
      };
      let mut st = [0u32; GPU_ST_WORDS];
      st[1] = frames as u32;
      st[3] = 1;
      st[5] = if global { (max_symbols * frames) as u32 } else { u32::MAX };
      st[8] = 1;
      st[9] = max_out as u32;
      st[10] = u32::from(global);
      st[11] = max_symbols as u32;
      st[12] = blank as u32;
      st[13] = classes as u32;
      st[14] = durations.len() as u32;
      st[15] = boost.start() as u32;
      for (dst, &d) in st[16..].iter_mut().zip(&durations) {
        *dst = d as u32;
      }
      gpu.write(&st_buf, &st.map(f32::from_bits));

      let mut gpu_out = Vec::new();
      let mut cpu_out = Vec::new();
      let (mut ct, mut csym, mut cleft, mut cat) =
        (0usize, 0usize, if global { max_symbols * frames } else { usize::MAX }, boost.start());

      for (tok_logits, d_pick) in steps {
        if ct >= frames || (global && cleft == 0) {
          break;
        }
        let mut full = vec![-10.0f32; classes + durations.len()];
        full[..tok_logits.len()].copy_from_slice(tok_logits);
        full[classes + d_pick] = 5.0;

        // CPU oracle step.
        let mut cfull = full.clone();
        let (mut ctok, cd) = choose(&mut cfull, classes, blank, Some((boost, cat)));
        assert_eq!(cd, *d_pick);
        if global && durations[cd] == 0 && repeats_pair(&cpu_out, ct, ctok) {
          ctok = blank;
        }
        if ctok != blank {
          cpu_out.push((ctok as u32, ct as u32));
          cat = boost.next(cat, ctok);
        }
        if global {
          cleft -= 1;
          ct += if ctok == blank { durations[cd].max(1) } else { durations[cd] };
        } else {
          ct += durations[cd];
          csym += 1;
          if durations[cd] != 0 {
            csym = 0;
          } else if csym >= max_symbols || ctok == blank {
            ct += 1;
            csym = 0;
          }
        }

        // GPU step, handling `out` rollover identically to `decode_gpu`.
        let mut retry = true;
        while retry {
          gpu.write(&part_buf, &full);
          let raw = gpu
            .run(&mut groups, &st_buf, &st_read, 16, |p| {
              p.tdt_step(&st_buf, &part_buf, &boost_buf, &out_buf, classes, true);
            })
            .expect("gpu step");
          let cur: Vec<u32> = raw.into_iter().map(f32::to_bits).collect();
          if cur[7] == 0 {
            assert_eq!(cur[15] as usize, cat, "boost state diverged");
            assert_eq!(cur[0] as usize, ct, "frame diverged");
            retry = false;
            continue;
          }
          let out_len = cur[6] as usize;
          let done = cur[0] as usize >= frames || (global && cur[5] == 0);
          let pairs =
            gpu.run(&mut read_groups, &out_buf, &out_read, out_len * 2, |_| {}).expect("read out");
          let keep = if global && !done { 4 } else { 0 };
          let hist = super::flush_gpu_output(&mut gpu_out, &pairs, keep);
          if done {
            assert_eq!(cur[15] as usize, cat, "final boost state diverged");
            break;
          }
          // Overflow must not commit or advance `bstate` before retrying the same step.
          assert_eq!(cur[3], 0, "overflow must clear emitted flag");
          assert_eq!(
            cur[0] as usize,
            ct - if global {
              if ctok == blank { durations[cd].max(1) } else { durations[cd] }
            } else if durations[cd] != 0 || (csym != 0 && ctok != blank) {
              durations[cd]
            } else {
              1
            },
            "overflow moved frame early"
          );
          gpu.write(&out_buf, hist);
          st[..16].copy_from_slice(&cur);
          st[6] = keep as u32;
          st[7] = 0;
          gpu.write(&st_buf, &st.map(f32::from_bits));
        }
      }
      // Flush any pairs left in `out_buf` after the last scripted step.
      let mut st_read_groups = Groups::new();
      let tail_st: Vec<u32> = gpu
        .run(&mut st_read_groups, &st_buf, &st_read, 16, |_| {})
        .expect("read final state")
        .into_iter()
        .map(f32::to_bits)
        .collect();
      if tail_st[7] == 0 && tail_st[6] > 0 {
        let pairs = gpu
          .run(&mut read_groups, &out_buf, &out_read, tail_st[6] as usize * 2, |_| {})
          .expect("read final out");
        super::flush_gpu_output(&mut gpu_out, &pairs, 0);
      }
      assert_eq!(gpu_out, cpu_out);
    };

    let make = |entries: &[(usize, f32)]| {
      let mut v = vec![-10.0f32; classes];
      for &(i, x) in entries {
        v[i] = x;
      }
      v
    };

    // Overlapping terms, tail match, failure fallback, raw-blank veto, ties, ABABA, and rollover.
    let boost = Boost::new(
      &[(vec![1, 2, 3, 4], 1), (vec![2, 3], 1), (vec![2, 5], 1), (vec![7, 1], 1)],
      3.0,
      None,
    );
    let global_steps = vec![
      // Raw 1 enters state [1].
      (make(&[(1, 4.0), (2, 1.0)]), 1),
      // Raw blank beats everything: must emit blank and keep state [1].
      (make(&[(blank, 9.0), (2, 8.0)]), 0),
      // Raw 20 = 4.0 vs boosted 2 = 1.0 + 3.0 = 4.0 (2 < 20 -> tie goes to 2!).
      (make(&[(20, 4.0), (2, 1.0)]), 1),
      // From [1,2], raw 3 is inside bonus (4.0+3.0=7.0), boosted 5 is 4.0+3.0=7.0 (3 < 5 -> 3!).
      (make(&[(3, 4.0), (5, 4.0)]), 0),
      // From [1,2,3], raw 20 = 4.0 vs boosted 4 = 1.0 + 3.0 = 4.0 (4 < 20 -> 4, completes term!).
      (make(&[(20, 4.0), (4, 1.0)]), 0),
      // Enter [1,2], then failure fallback to [2,5] where 5 keeps bonus.
      (make(&[(1, 5.0)]), 0),
      (make(&[(2, 2.0), (25, 4.0)]), 0),
      (make(&[(5, 2.0), (25, 4.0)]), 0),
      // Now force rollover around max_out = 8 and push past it.
      (make(&[(1, 5.0)]), 0),
      (make(&[(2, 2.0), (25, 4.0)]), 0),
      (make(&[(5, 2.0), (25, 4.0)]), 1),
      // Build ABAB (6, 8, 6, 8) then boosted 6 with dur=0 triggers ABABA veto -> blank!
      (make(&[(1, 5.0)]), 1),
      (make(&[(2, 2.0), (30, 4.0)]), 1),
      // Unboosted 6, 8, then boosted pair completing 1->2 cycle on same frame.
      (make(&[(1, 5.0)]), 0),
      (make(&[(2, 2.0), (30, 4.0)]), 0),
      (make(&[(1, 2.0), (30, 4.0)]), 0),
    ];
    run_case(&boost, SymbolBudget::Global(10), &global_steps);

    // Exact tie where unboosted raw_best < boosted candidate: lower index wins.
    let tie_steps = vec![
      (make(&[(7, 5.0)]), 1),
      // From [7], 1 earns +3 -> 4.0, unboosted 0 is 4.0 (0 < 1 -> unboosted 0 wins!).
      (make(&[(0, 4.0), (1, 1.0)]), 1),
      // Per-frame cap and blank advance.
      (make(&[(7, 5.0)]), 0),
      (make(&[(1, 2.0), (20, 4.0)]), 0),
      (make(&[(blank, 9.0), (2, 8.0)]), 0),
    ];
    run_case(&boost, SymbolBudget::PerFrame(2), &tie_steps);

    // Empty boost automaton.
    let empty = Boost::new(&[], 3.0, None);
    run_case(&empty, SymbolBudget::Global(10), &tie_steps);

    // Trigger explicit ABABA veto via a boosted token (term [10, 11], bonus on 11).
    let ababa_boost = Boost::new(&[(vec![10, 11], 1)], 3.0, None);
    let ababa_steps = vec![
      (make(&[(11, 5.0)]), 1),
      (make(&[(10, 5.0)]), 1),
      (make(&[(11, 5.0)]), 0),
      (make(&[(10, 5.0)]), 0),
      // State is [10], out has [(11,0),(10,1),(11,2),(10,2)]; boosted 11 beats 50 -> ABABA ->
      // blank!
      (make(&[(11, 2.0), (50, 4.0)]), 0),
      // Next step still has state [10] (veto did NOT advance!), so 11 still earns +3!
      (make(&[(11, 2.0), (50, 4.0)]), 1),
    ];
    run_case(&ababa_boost, SymbolBudget::Global(10), &ababa_steps);

    // Non-boosted partial-maxima mode (`has_boost == false`) with zeroed dummy boost binding.
    let tok_wgs = classes.div_ceil(8);
    let st_buf = gpu.buffer(GPU_ST_WORDS);
    let st_read = gpu.readback(GPU_ST_WORDS);
    let part_buf = gpu.buffer(tok_wgs * 2 + durations.len());
    let dummy_boost = gpu.buffer(4);
    let out_buf = gpu.buffer(max_out * 2);
    let out_read = gpu.readback(max_out * 2);
    let mut groups = Groups::new();
    let mut st = [0u32; GPU_ST_WORDS];
    st[1] = frames as u32;
    st[5] = (10 * frames) as u32;
    st[9] = max_out as u32;
    st[10] = 1;
    st[11] = 10;
    st[12] = blank as u32;
    st[13] = classes as u32;
    st[14] = durations.len() as u32;
    st[15] = (tok_wgs * 2) as u32;
    for (dst, &d) in st[16..].iter_mut().zip(&durations) {
      *dst = d as u32;
    }
    gpu.write(&st_buf, &st.map(f32::from_bits));
    let mut part = vec![0.0f32; tok_wgs * 2 + durations.len()];
    for w in 0..tok_wgs {
      part[2 * w] = -10.0;
      part[2 * w + 1] = f32::from_bits((w * 8) as u32);
    }
    // Exact tie at 5.0 between w=20 (idx 160) and w=5 (idx 42): lowest index 42 must win.
    part[2 * 20] = 5.0;
    part[2 * 20 + 1] = f32::from_bits(160);
    part[2 * 5] = 5.0;
    part[2 * 5 + 1] = f32::from_bits(42);
    part[tok_wgs * 2 + 1] = 5.0;
    gpu.write(&part_buf, &part);
    let raw = gpu
      .run(&mut groups, &st_buf, &st_read, 16, |p| {
        p.tdt_step(&st_buf, &part_buf, &dummy_boost, &out_buf, tok_wgs, false);
      })
      .expect("regular tdt_step");
    let after: Vec<u32> = raw.into_iter().map(f32::to_bits).collect();
    assert_eq!(after[6], 1);
    assert_eq!(after[15] as usize, tok_wgs * 2, "regular mode must preserve st[15]");
    let mut r_groups = Groups::new();
    let pairs = gpu.run(&mut r_groups, &out_buf, &out_read, 2, |_| {}).expect("read out");
    assert_eq!((pairs[0].to_bits(), pairs[1].to_bits()), (42, 0));
  }
}
