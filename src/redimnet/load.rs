// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use std::path::Path;
use std::sync::Arc;

use super::gpu::GpuEncoder;
use super::model::{
  AttnBlock, CX_KERNELS, ConvNeXt1d, HEAD_OUT, LayerNorm, Linear, N_FREQ, N_HEAD, N_MELS, ResBlock,
  SpeakerEmbedder, Stage, Stem, TIME_STRIDE, TimeContext, WIN_LEN,
};
use super::types::EMB_DIM;
use crate::ane::ComputeTarget;
use crate::error::{Error, Result, bail};
use crate::gguf::{Gguf, Tensor, Type};
use crate::gpu::Gpu;
use crate::{Backend, cpu};

const STREAM_CHUNK: usize = 1 << 20;

pub(super) struct StageSpec {
  pub(super) in_c: usize,
  pub(super) in_f: usize,
  pub(super) out_c: usize,
  pub(super) out_f: usize,
  pub(super) hc: usize,
  pub(super) kf: usize,
  pub(super) kt: usize,
  pub(super) n_blocks: usize,
  pub(super) has_proj: bool,
  pub(super) tc_h: usize,
}

pub(super) struct ModelSpec {
  pub(super) preemph: f32,
  pub(super) base_c: usize,
  pub(super) base_f: usize,
  pub(super) cf: usize,
  pub(super) stages: Vec<StageSpec>,
  pub(super) final_c: usize,
  pub(super) final_f: usize,
  pub(super) pool_dim: usize,
}

pub(super) fn fold_depthwise_affine(dw: &mut [f32], dwb: &mut [f32], scale: &[f32], shift: &[f32]) {
  let dim = dwb.len();
  for tap in dw.chunks_exact_mut(dim) {
    for (w, &s) in tap.iter_mut().zip(scale) {
      *w *= s;
    }
  }
  for ((b, &s), &sh) in dwb.iter_mut().zip(scale).zip(shift) {
    *b = *b * s + sh;
  }
}

fn fold_raw_affine(w: &mut [f32], b: &mut [f32], in_dim: usize, scale: &[f32], shift: &[f32]) {
  for o in 0..b.len() {
    let s = scale[o];
    for v in &mut w[o * in_dim..(o + 1) * in_dim] {
      *v *= s;
    }
    b[o] = b[o] * s + shift[o];
  }
}

pub(super) fn pack_down_w(raw: &[f32], in_c: usize, out_c: usize, taps: usize) -> Vec<f32> {
  let k = taps * in_c;
  let mut dense = vec![0.0f32; out_c * k];
  for tap in 0..taps {
    let src_tap = &raw[tap * out_c * in_c..(tap + 1) * out_c * in_c];
    for o in 0..out_c {
      dense[o * k + tap * in_c..][..in_c].copy_from_slice(&src_tap[o * in_c..(o + 1) * in_c]);
    }
  }
  cpu::gemm::panels(&dense, k, out_c, k, k, false)
}

fn f32_tensor<'a>(g: &'a Gguf, name: &str, expect_dims: &[usize]) -> Result<Tensor<'a>> {
  let t = g.tensor(name, expect_dims)?;
  if t.ty != Type::F32 {
    bail!("redimnet: {name} is {:?}, expected F32", t.ty);
  }
  Ok(t)
}

fn read_f32_stream(t: Tensor<'_>, mut f: impl FnMut(f32)) -> Result<()> {
  t.read(STREAM_CHUNK, |offset, piece| {
    debug_assert!(offset.is_multiple_of(4) && piece.len().is_multiple_of(4));
    let (chunks, rem) = piece.as_chunks::<4>();
    debug_assert!(rem.is_empty());
    for &b in chunks {
      f(f32::from_le_bytes(b));
    }
  })
}

pub(super) fn read_f32(g: &Gguf, name: &str, expect_dims: &[usize]) -> Result<Vec<f32>> {
  let t = f32_tensor(g, name, expect_dims)?;
  let mut out = vec![0.0f32; t.len()];
  let mut i = 0;
  read_f32_stream(t, |v| {
    out[i] = v;
    i += 1;
  })?;
  Ok(out)
}

/// Streams `[in_dim, out_dim]` F32 weights directly into column-major `[in_dim][out_dim]` order
/// with optional row-wise affine folding, avoiding both a full raw copy and panel packing.
pub(super) fn read_linear_col_major(
  g: &Gguf,
  prefix: &str,
  in_dim: usize,
  out_dim: usize,
  affine: Option<(&[f32], &[f32])>,
) -> Result<(Vec<f32>, Vec<f32>)> {
  let w_t = f32_tensor(g, &format!("{prefix}.w"), &[in_dim, out_dim])?;
  let mut b = read_f32(g, &format!("{prefix}.b"), &[out_dim])?;
  if let Some((scale, shift)) = affine {
    if scale.len() != out_dim || shift.len() != out_dim {
      bail!("redimnet: {prefix} affine len mismatch for out_dim={out_dim}");
    }
    for ((bv, &s), &sh) in b.iter_mut().zip(scale).zip(shift) {
      *bv = *bv * s + sh;
    }
  }
  let len = in_dim
    .checked_mul(out_dim)
    .ok_or_else(|| Error::Model("redimnet: linear weight size overflow".into()))?;
  let mut wt = vec![0.0f32; len];
  let scale = affine.map(|(s, _)| s);
  let mut o = 0usize;
  let mut k = 0usize;
  let mut row_scale = scale.map_or(1.0, |s| s[0]);
  read_f32_stream(w_t, |val| {
    wt[k * out_dim + o] = if scale.is_some() { val * row_scale } else { val };
    k += 1;
    if k == in_dim {
      k = 0;
      o += 1;
      if let Some(s) = scale
        && o < out_dim
      {
        row_scale = s[o];
      }
    }
  })?;
  Ok((wt, b))
}

/// Streams `[in_c, out_c, taps]` F32 downsample weights directly into column-major
/// `[taps * in_c][out_c]` order, matching `pack_down_w` followed by panel unpacking.
pub(super) fn read_down_col_major(
  g: &Gguf,
  name: &str,
  in_c: usize,
  out_c: usize,
  taps: usize,
) -> Result<Vec<f32>> {
  let k_total = taps
    .checked_mul(in_c)
    .ok_or_else(|| Error::Model("redimnet: down weight k overflow".into()))?;
  let len = k_total
    .checked_mul(out_c)
    .ok_or_else(|| Error::Model("redimnet: down weight size overflow".into()))?;
  let t = f32_tensor(g, name, &[in_c, out_c, taps])?;
  let mut wt = vec![0.0f32; len];
  let mut tap = 0usize;
  let mut o = 0usize;
  let mut c = 0usize;
  read_f32_stream(t, |val| {
    wt[(tap * in_c + c) * out_c + o] = val;
    c += 1;
    if c == in_c {
      c = 0;
      o += 1;
      if o == out_c {
        o = 0;
        tap += 1;
      }
    }
  })?;
  Ok(wt)
}

fn read_cx(g: &Gguf, prefix: &str, dim: usize, k: usize) -> Result<ConvNeXt1d> {
  let mut dw = read_f32(g, &format!("{prefix}.dw"), &[dim, k])?;
  let mut dwb = read_f32(g, &format!("{prefix}.dwb"), &[dim])?;
  let scale = read_f32(g, &format!("{prefix}.scale"), &[dim])?;
  let shift = read_f32(g, &format!("{prefix}.shift"), &[dim])?;
  fold_depthwise_affine(&mut dw, &mut dwb, &scale, &shift);
  Ok(ConvNeXt1d { k, dw, dwb, pw: read_linear(g, &format!("{prefix}.pw"), dim, dim)? })
}

fn read_linear_affine(
  g: &Gguf,
  prefix: &str,
  in_dim: usize,
  out_dim: usize,
  affine: Option<(&[f32], &[f32])>,
) -> Result<Linear> {
  let mut raw = read_f32(g, &format!("{prefix}.w"), &[in_dim, out_dim])?;
  let mut b = read_f32(g, &format!("{prefix}.b"), &[out_dim])?;
  if let Some((scale, shift)) = affine {
    fold_raw_affine(&mut raw, &mut b, in_dim, scale, shift);
  }
  let w = cpu::gemm::panels(&raw, in_dim, out_dim, in_dim, in_dim, false);
  Ok(Linear { in_dim, out_dim, w, b })
}

fn read_linear(g: &Gguf, prefix: &str, in_dim: usize, out_dim: usize) -> Result<Linear> {
  read_linear_affine(g, prefix, in_dim, out_dim, None)
}

fn read_ln(g: &Gguf, prefix: &str, dim: usize) -> Result<LayerNorm> {
  let w = read_f32(g, &format!("{prefix}.w"), &[dim])?;
  let b = read_f32(g, &format!("{prefix}.b"), &[dim])?;
  Ok(LayerNorm { w, b })
}

fn read_i32_array(g: &Gguf, key: &str, len: usize) -> Result<Vec<usize>> {
  let vals: Vec<i32> = g.array(key)?;
  if vals.len() != len {
    bail!("redimnet: {key} has {} items, expected {len}", vals.len());
  }
  let mut out = Vec::with_capacity(len);
  for v in vals {
    if v <= 0 {
      bail!("redimnet: {key} has non-positive entry {v}");
    }
    out.push(v as usize);
  }
  Ok(out)
}

fn parse_spec(g: &Gguf) -> Result<ModelSpec> {
  let arch: &str = g.get("general.architecture")?;
  if arch != "redimnet" {
    bail!("expected redimnet architecture, got {arch:?}");
  }
  let preemph: f32 = g.get("redimnet.preemph")?;
  let base_c = g.get::<i32>("redimnet.C")?;
  let base_f = g.get::<i32>("redimnet.F")?;
  if base_c <= 0 || base_f != N_MELS as i32 {
    bail!("redimnet: unsupported C={base_c}, F={base_f}");
  }
  let base_c = base_c as usize;
  let base_f = base_f as usize;
  let cf = base_c
    .checked_mul(base_f)
    .ok_or_else(|| Error::Model(format!("redimnet: C={base_c}, F={base_f} overflow")))?;
  let kf_list = read_i32_array(g, "redimnet.kf", 6)?;
  let kt_list = read_i32_array(g, "redimnet.kt", 6)?;
  let blocks_list = read_i32_array(g, "redimnet.blocks", 6)?;

  let mut cur_c = base_c;
  let mut cur_f = base_f;
  let mut stages = Vec::with_capacity(6);
  for si in 0..6 {
    let sp = format!("s{si}");
    let kf = kf_list[si];
    let kt = kt_list[si];
    if !TIME_STRIDE.is_multiple_of(kt) {
      bail!("redimnet: s{si} time stride {kt} does not divide {TIME_STRIDE}");
    }
    if !cur_f.is_multiple_of(kf) {
      bail!("redimnet: s{si} f={cur_f} not divisible by kf={kf}");
    }
    let out_c = cur_c
      .checked_mul(kf)
      .ok_or_else(|| Error::Model(format!("redimnet: s{si} out_c overflow")))?;
    let out_f = cur_f / kf;
    if out_c.checked_mul(out_f) != Some(cf) {
      bail!("redimnet: s{si} cf mismatch");
    }
    let down_dims = g.dims(&format!("{sp}.down.w"))?;
    if down_dims.len() != 3 {
      bail!("redimnet: {sp}.down.w must be 3D");
    }
    let hc = down_dims[1];
    if hc == 0 {
      bail!("redimnet: {sp} hc is 0");
    }
    let has_proj = if g.dims(&format!("{sp}.proj.w")).is_ok() {
      true
    } else if hc == out_c {
      false
    } else {
      bail!("redimnet: {sp} missing proj for hc={hc} -> out_c={out_c}");
    };
    let tc_red_dims = g.dims(&format!("{sp}.tc.red.w"))?;
    if tc_red_dims.len() != 2 {
      bail!("redimnet: {sp}.tc.red.w must be 2D");
    }
    let tc_h = tc_red_dims[1];
    if tc_h == 0 || !tc_h.is_multiple_of(N_HEAD) {
      bail!("redimnet: {sp} invalid tc_h={tc_h}");
    }
    stages.push(StageSpec {
      in_c: cur_c,
      in_f: cur_f,
      out_c,
      out_f,
      hc,
      kf,
      kt,
      n_blocks: blocks_list[si],
      has_proj,
      tc_h,
    });
    cur_c = out_c;
    cur_f = out_f;
  }

  let pool_dim = HEAD_OUT
    .checked_mul(cur_f)
    .ok_or_else(|| Error::Model(format!("redimnet: pool_dim overflow for final_f={cur_f}")))?;
  Ok(ModelSpec { preemph, base_c, base_f, cf, stages, final_c: cur_c, final_f: cur_f, pool_dim })
}

fn check_linear(g: &Gguf, prefix: &str, in_dim: usize, out_dim: usize) -> Result<()> {
  f32_tensor(g, &format!("{prefix}.w"), &[in_dim, out_dim])?;
  f32_tensor(g, &format!("{prefix}.b"), &[out_dim])?;
  Ok(())
}

fn check_ln(g: &Gguf, prefix: &str, dim: usize) -> Result<()> {
  f32_tensor(g, &format!("{prefix}.w"), &[dim])?;
  f32_tensor(g, &format!("{prefix}.b"), &[dim])?;
  Ok(())
}

fn validate_gguf(g: &Gguf, spec: &ModelSpec) -> Result<()> {
  f32_tensor(g, "mel.dft", &[WIN_LEN, N_FREQ * 2])?;
  f32_tensor(g, "mel.bank", &[N_FREQ, N_MELS])?;
  f32_tensor(g, "stem.w", &[1, spec.base_c, 9])?;
  f32_tensor(g, "stem.b", &[spec.base_c])?;
  check_ln(g, "stem.ln", spec.base_c)?;

  for (si, st) in spec.stages.iter().enumerate() {
    let sp = format!("s{si}");
    let taps = st
      .kf
      .checked_mul(st.kt)
      .ok_or_else(|| Error::Model(format!("redimnet: s{si} taps overflow")))?;
    f32_tensor(g, &format!("{sp}.agg"), &[spec.cf, si + 1])?;
    f32_tensor(g, &format!("{sp}.down.w"), &[st.in_c, st.hc, taps])?;
    f32_tensor(g, &format!("{sp}.down.b"), &[st.hc])?;
    for bi in 0..st.n_blocks {
      let bp = format!("{sp}.b{bi}");
      f32_tensor(g, &format!("{bp}.bn2.scale"), &[st.hc])?;
      f32_tensor(g, &format!("{bp}.bn2.shift"), &[st.hc])?;
      f32_tensor(g, &format!("{bp}.dw1"), &[st.hc, 9])?;
      check_linear(g, &format!("{bp}.pw1"), st.hc, st.hc)?;
      f32_tensor(g, &format!("{bp}.bn1.scale"), &[st.hc])?;
      f32_tensor(g, &format!("{bp}.bn1.shift"), &[st.hc])?;
      f32_tensor(g, &format!("{bp}.dw2"), &[st.hc, 9])?;
      check_linear(g, &format!("{bp}.pw2"), st.hc, st.hc)?;
    }
    if st.has_proj {
      f32_tensor(g, &format!("{sp}.proj.scale"), &[st.out_c])?;
      f32_tensor(g, &format!("{sp}.proj.shift"), &[st.out_c])?;
      check_linear(g, &format!("{sp}.proj"), st.hc, st.out_c)?;
    }
    let tcp = format!("{sp}.tc");
    for (ci, &k) in CX_KERNELS.iter().enumerate() {
      let cp = format!("{tcp}.cx{ci}");
      f32_tensor(g, &format!("{cp}.dw"), &[st.tc_h, k])?;
      f32_tensor(g, &format!("{cp}.dwb"), &[st.tc_h])?;
      f32_tensor(g, &format!("{cp}.scale"), &[st.tc_h])?;
      f32_tensor(g, &format!("{cp}.shift"), &[st.tc_h])?;
      check_linear(g, &format!("{cp}.pw"), st.tc_h, st.tc_h)?;
    }
    let ap = format!("{tcp}.att");
    for name in ["q", "k", "v", "o"] {
      check_linear(g, &format!("{ap}.{name}"), st.tc_h, st.tc_h)?;
    }
    check_ln(g, &format!("{ap}.ln1"), st.tc_h)?;
    check_linear(g, &format!("{ap}.ff1"), st.tc_h, st.tc_h)?;
    check_linear(g, &format!("{ap}.ff2"), st.tc_h, st.tc_h)?;
    check_ln(g, &format!("{ap}.ln2"), st.tc_h)?;
    check_linear(g, &format!("{tcp}.red"), spec.cf, st.tc_h)?;
    check_ln(g, &format!("{tcp}.ln"), st.tc_h)?;
    check_linear(g, &format!("{tcp}.exp"), st.tc_h, spec.cf)?;
  }

  let pool_x3 = spec
    .pool_dim
    .checked_mul(3)
    .ok_or_else(|| Error::Model("redimnet: pool_dim * 3 overflow".into()))?;
  let pool_x2 = spec
    .pool_dim
    .checked_mul(2)
    .ok_or_else(|| Error::Model("redimnet: pool_dim * 2 overflow".into()))?;
  f32_tensor(g, "fin.agg", &[spec.cf, spec.stages.len() + 1])?;
  check_linear(g, "head", spec.final_c, HEAD_OUT)?;
  check_linear(g, "pool.l1", pool_x3, 128)?;
  check_linear(g, "pool.l2", 128, spec.pool_dim)?;
  f32_tensor(g, "emb.bn.scale", &[pool_x2])?;
  f32_tensor(g, "emb.bn.shift", &[pool_x2])?;
  check_linear(g, "emb", pool_x2, EMB_DIM)?;
  Ok(())
}

impl SpeakerEmbedder {
  /// Loads a `ReDimNet2+` F32 GGUF model on `backend`. Not part of wavo's public API.
  #[doc(hidden)]
  pub fn _load_with(path: impl AsRef<Path>, backend: Backend) -> Result<Self> {
    let target = ComputeTarget::resolve(backend, "the speaker embedding model runs")?;
    let g = Gguf::open(path.as_ref())?;
    let spec = parse_spec(&g)?;
    validate_gguf(&g, &spec)?;
    match target {
      ComputeTarget::Cpu => Self::load_cpu(&g, &spec),
      ComputeTarget::Gpu(index) => {
        GpuEncoder::validate_spec(&spec)?;
        let mel_dft = read_f32(&g, "mel.dft", &[WIN_LEN, N_FREQ * 2])?;
        let mel_bank = read_f32(&g, "mel.bank", &[N_FREQ, N_MELS])?;
        // The speaker encoder uses its own portable F32 pipelines.
        let gpu = Arc::new(Gpu::new(false, index)?);
        let enc = GpuEncoder::load_gguf(gpu, &g, &spec)?;
        Ok(Self::from_gpu(&spec, mel_dft, mel_bank, enc))
      }
    }
  }

  /// Loads and validates a `ReDimNet2+` F32 GGUF model from `path`.
  ///
  /// # Errors
  ///
  /// Returns [`Error::Io`](crate::Error::Io) if the file cannot be read, or
  /// [`Error::Model`](crate::Error::Model) if it is not a valid `redimnet` F32 GGUF.
  pub fn load(path: impl AsRef<Path>) -> Result<Self> {
    let g = Gguf::open(path.as_ref())?;
    let spec = parse_spec(&g)?;
    validate_gguf(&g, &spec)?;
    Self::load_cpu(&g, &spec)
  }

  fn load_cpu(g: &Gguf, spec: &ModelSpec) -> Result<Self> {
    let mel_dft = read_f32(g, "mel.dft", &[WIN_LEN, N_FREQ * 2])?;
    let mel_bank = read_f32(g, "mel.bank", &[N_FREQ, N_MELS])?;

    let stem = Stem {
      w: read_f32(g, "stem.w", &[1, spec.base_c, 9])?,
      b: read_f32(g, "stem.b", &[spec.base_c])?,
      ln: read_ln(g, "stem.ln", spec.base_c)?,
    };

    let mut stages = Vec::with_capacity(spec.stages.len());
    for (si, st) in spec.stages.iter().enumerate() {
      let sp = format!("s{si}");
      let agg = read_f32(g, &format!("{sp}.agg"), &[spec.cf, si + 1])?;
      let down_raw = read_f32(g, &format!("{sp}.down.w"), &[st.in_c, st.hc, st.kf * st.kt])?;
      let down_w = pack_down_w(&down_raw, st.in_c, st.hc, st.kf * st.kt);
      let down_b = read_f32(g, &format!("{sp}.down.b"), &[st.hc])?;

      let mut blocks = Vec::with_capacity(st.n_blocks);
      for bi in 0..st.n_blocks {
        let bp = format!("{sp}.b{bi}");
        let bn2_scale = read_f32(g, &format!("{bp}.bn2.scale"), &[st.hc])?;
        let bn2_shift = read_f32(g, &format!("{bp}.bn2.shift"), &[st.hc])?;
        blocks.push(ResBlock {
          hc: st.hc,
          dw1: read_f32(g, &format!("{bp}.dw1"), &[st.hc, 9])?,
          pw1: read_linear(g, &format!("{bp}.pw1"), st.hc, st.hc)?,
          bn1_scale: read_f32(g, &format!("{bp}.bn1.scale"), &[st.hc])?,
          bn1_shift: read_f32(g, &format!("{bp}.bn1.shift"), &[st.hc])?,
          dw2: read_f32(g, &format!("{bp}.dw2"), &[st.hc, 9])?,
          pw2: read_linear_affine(
            g,
            &format!("{bp}.pw2"),
            st.hc,
            st.hc,
            Some((&bn2_scale, &bn2_shift)),
          )?,
        });
      }

      let proj = if st.has_proj {
        let sc = read_f32(g, &format!("{sp}.proj.scale"), &[st.out_c])?;
        let sh = read_f32(g, &format!("{sp}.proj.shift"), &[st.out_c])?;
        Some(read_linear_affine(g, &format!("{sp}.proj"), st.hc, st.out_c, Some((&sc, &sh)))?)
      } else {
        None
      };

      let tcp = format!("{sp}.tc");
      let cx = [
        read_cx(g, &format!("{tcp}.cx0"), st.tc_h, CX_KERNELS[0])?,
        read_cx(g, &format!("{tcp}.cx1"), st.tc_h, CX_KERNELS[1])?,
        read_cx(g, &format!("{tcp}.cx2"), st.tc_h, CX_KERNELS[2])?,
        read_cx(g, &format!("{tcp}.cx3"), st.tc_h, CX_KERNELS[3])?,
      ];
      let ap = format!("{tcp}.att");
      let att = AttnBlock {
        q: read_linear(g, &format!("{ap}.q"), st.tc_h, st.tc_h)?,
        k: read_linear(g, &format!("{ap}.k"), st.tc_h, st.tc_h)?,
        v: read_linear(g, &format!("{ap}.v"), st.tc_h, st.tc_h)?,
        o: read_linear(g, &format!("{ap}.o"), st.tc_h, st.tc_h)?,
        ln1: read_ln(g, &format!("{ap}.ln1"), st.tc_h)?,
        ff1: read_linear(g, &format!("{ap}.ff1"), st.tc_h, st.tc_h)?,
        ff2: read_linear(g, &format!("{ap}.ff2"), st.tc_h, st.tc_h)?,
        ln2: read_ln(g, &format!("{ap}.ln2"), st.tc_h)?,
      };
      let tc = TimeContext {
        red: read_linear(g, &format!("{tcp}.red"), spec.cf, st.tc_h)?,
        ln: read_ln(g, &format!("{tcp}.ln"), st.tc_h)?,
        cx,
        att,
        exp: read_linear(g, &format!("{tcp}.exp"), st.tc_h, spec.cf)?,
      };

      stages.push(Stage {
        agg,
        in_c: st.in_c,
        in_f: st.in_f,
        out_f: st.out_f,
        hc: st.hc,
        kf: st.kf,
        kt: st.kt,
        down_w,
        down_b,
        blocks,
        proj,
        tc,
      });
    }

    let fin_agg = read_f32(g, "fin.agg", &[spec.cf, spec.stages.len() + 1])?;
    let head = read_linear(g, "head", spec.final_c, HEAD_OUT)?;
    let pool_l1 = read_linear(g, "pool.l1", spec.pool_dim * 3, 128)?;
    let pool_l2 = read_linear(g, "pool.l2", 128, spec.pool_dim)?;
    let emb_bn_scale = read_f32(g, "emb.bn.scale", &[spec.pool_dim * 2])?;
    let emb_bn_shift = read_f32(g, "emb.bn.shift", &[spec.pool_dim * 2])?;
    let emb = read_linear(g, "emb", spec.pool_dim * 2, EMB_DIM)?;

    Ok(Self {
      preemph: spec.preemph,
      base_c: spec.base_c,
      base_f: spec.base_f,
      cf: spec.cf,
      mel_dft,
      mel_bank,
      stem,
      stages,
      fin_agg,
      head,
      pool_l1,
      pool_l2,
      emb_bn_scale,
      emb_bn_shift,
      emb,
      final_f: spec.final_f,
      pool_dim: spec.pool_dim,
      gpu: None,
    })
  }
}
