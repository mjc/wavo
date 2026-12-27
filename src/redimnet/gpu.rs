// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! GPU execution for the ReDimNet2+ speaker-embedding backbone using portable F32 WGSL kernels.

use std::mem::size_of;
use std::sync::{Arc, Mutex, PoisonError};

use super::load::{self, ModelSpec, StageSpec};
use super::model::{CX_KERNELS, HEAD_OUT, LN_EPS, N_HEAD, N_MELS, POOL_EPS, TIME_STRIDE};
use super::types::{EMB_DIM, UnitVec};
use crate::error::{Error, Result, bail};
use crate::gguf::Gguf;
use crate::gpu::{Buffer, Gpu, Groups, Pass};

const WGSL_SRC: &str = include_str!("gpu/redimnet.wgsl");
const MAX_STAGES: usize = 6;
const MAX_META_ENTRIES: usize = MAX_STAGES + 1;
const MAX_HEAD_DIM: usize = 256;
const MAX_GRID: u32 = 65_535;

const EPI_NONE: u32 = 0;
const EPI_ADD: u32 = 2;
const EPI_ADD_RELU: u32 = 3;
const EPI_RELU_AFFINE: u32 = 4;
const EPI_GELU_NEW: u32 = 5;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct StemParams {
  t: u32,
  f: u32,
  out_c: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AggParams {
  rows: u32,
  cf: u32,
  num_stages: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DownParams {
  t_out: u32,
  in_f: u32,
  in_c: u32,
  out_f: u32,
  kf: u32,
  kt: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DwParams {
  t: u32,
  f: u32,
  c: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GemmParams {
  m: u32,
  n: u32,
  k: u32,
  mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LnParams {
  rows: u32,
  dim: u32,
  eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CxParams {
  t: u32,
  dim: u32,
  k: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MhaParams {
  t: u32,
  dim: u32,
  n_head: u32,
  hd: u32,
  scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct To1dParams {
  t: u32,
  f: u32,
  c: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AstpParams {
  t: u32,
  dim: u32,
  eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AstpL1Params {
  m: u32,
  n: u32,
  dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct EmbParams {
  out_dim: u32,
  in_dim: u32,
}

const _: () = {
  assert!(size_of::<StemParams>() <= 32);
  assert!(size_of::<AggParams>() <= 32);
  assert!(size_of::<DownParams>() <= 32);
  assert!(size_of::<DwParams>() <= 32);
  assert!(size_of::<GemmParams>() <= 32);
  assert!(size_of::<LnParams>() <= 32);
  assert!(size_of::<CxParams>() <= 32);
  assert!(size_of::<MhaParams>() <= 32);
  assert!(size_of::<To1dParams>() <= 32);
  assert!(size_of::<AstpParams>() <= 32);
  assert!(size_of::<AstpL1Params>() <= 32);
  assert!(size_of::<EmbParams>() <= 32);
};

struct Kernel {
  pipeline: wgpu::ComputePipeline,
  bgl: wgpu::BindGroupLayout,
}

struct Pipelines {
  stem: Kernel,
  agg: Kernel,
  down_gather: Kernel,
  dwconv3x3: Kernel,
  gemm: Kernel,
  layernorm: Kernel,
  cx_dw_gelu: Kernel,
  mha: Kernel,
  to1d: Kernel,
  astp_moments: Kernel,
  astp_l1: Kernel,
  astp_reduce: Kernel,
  emb_gemv: Kernel,
}

impl Pipelines {
  fn compile(gpu: &Gpu) -> Self {
    let common = section(WGSL_SRC, "common");
    let make = |name: &str, with_common: bool, read_only: &[bool], immediates: usize| {
      let body = section(WGSL_SRC, name);
      let source = if with_common { format!("{common}\n{body}") } else { body.to_owned() };
      compile_kernel(gpu, name, &source, read_only, immediates as u32)
    };
    Self {
      stem: make("stem", false, &[true, true, true, false], size_of::<StemParams>()),
      agg: make("agg", false, &[true, true, true, false], size_of::<AggParams>()),
      down_gather: make("down_gather", false, &[true, false], size_of::<DownParams>()),
      dwconv3x3: make("dwconv3x3", false, &[true, true, false], size_of::<DwParams>()),
      gemm: make("gemm", true, &[true, true, true, true, true, false], size_of::<GemmParams>()),
      layernorm: make("layernorm", false, &[true, true, false], size_of::<LnParams>()),
      cx_dw_gelu: make("cx_dw_gelu", true, &[true, true, true, false], size_of::<CxParams>()),
      mha: make("mha", false, &[true, true, true, false], size_of::<MhaParams>()),
      to1d: make("to1d", false, &[true, false], size_of::<To1dParams>()),
      astp_moments: make("astp_moments", false, &[true, false, false], size_of::<AstpParams>()),
      astp_l1: make(
        "astp_l1",
        true,
        &[true, true, true, true, true, false],
        size_of::<AstpL1Params>(),
      ),
      astp_reduce: make(
        "astp_reduce",
        false,
        &[true, true, true, true, false],
        size_of::<AstpParams>(),
      ),
      emb_gemv: make("emb_gemv", false, &[true, true, true, false], size_of::<EmbParams>()),
    }
  }
}

fn section<'a>(src: &'a str, name: &str) -> &'a str {
  let marker = format!("// @section {name}");
  let start = src.find(&marker).unwrap_or_else(|| panic!("redimnet wgsl missing section {name}"));
  let rest = &src[start + marker.len()..];
  let end = rest.find("// @section ").unwrap_or(rest.len());
  rest[..end].trim()
}

fn compile_kernel(
  gpu: &Gpu,
  label: &str,
  source: &str,
  read_only: &[bool],
  immediates: u32,
) -> Kernel {
  let device = gpu.device();
  let entries: Vec<_> = read_only
    .iter()
    .enumerate()
    .map(|(binding, &ro)| wgpu::BindGroupLayoutEntry {
      binding: binding as u32,
      visibility: wgpu::ShaderStages::COMPUTE,
      ty: wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only: ro },
        has_dynamic_offset: false,
        min_binding_size: None,
      },
      count: None,
    })
    .collect();
  let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
    label: Some(label),
    entries: &entries,
  });
  let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
    label: Some(label),
    bind_group_layouts: &[Some(&bgl)],
    immediate_size: immediates,
  });
  let desc = wgpu::ShaderModuleDescriptor {
    label: Some(label),
    source: wgpu::ShaderSource::Wgsl(source.into()),
  };
  let module = device.create_shader_module(desc);
  let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
    label: Some(label),
    layout: Some(&layout),
    module: &module,
    entry_point: Some("main"),
    compilation_options: wgpu::PipelineCompilationOptions {
      constants: &[],
      zero_initialize_workgroup_memory: false,
    },
    cache: gpu.pipeline_cache(),
  });
  Kernel { pipeline, bgl }
}

fn upload_checked(gpu: &Gpu, data: &[f32], name: &str) -> Result<Buffer> {
  let bytes = (data.len() as u64)
    .checked_mul(size_of::<f32>() as u64)
    .ok_or_else(|| Error::Gpu(format!("redimnet GPU: {name} size overflow")))?;
  let max_bytes = gpu.max_storage_binding_bytes();
  if bytes > max_bytes {
    bail!("redimnet GPU: {name} ({bytes} B) exceeds max_storage_binding_size ({max_bytes} B)");
  }
  gpu.upload(data)
}

fn upload_f32(gpu: &Gpu, g: &Gguf, name: &str, expect_dims: &[usize]) -> Result<Buffer> {
  let data = load::read_f32(g, name, expect_dims)?;
  upload_checked(gpu, &data, name)
}

struct GpuLinear {
  in_dim: usize,
  out_dim: usize,
  wt: Buffer,
  b: Buffer,
}

impl GpuLinear {
  fn load(
    gpu: &Gpu,
    g: &Gguf,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
    affine: Option<(&[f32], &[f32])>,
  ) -> Result<Self> {
    let (wt_data, b_data) = load::read_linear_col_major(g, prefix, in_dim, out_dim, affine)?;
    let wt = upload_checked(gpu, &wt_data, &format!("{prefix}.w"))?;
    drop(wt_data);
    let b = upload_checked(gpu, &b_data, &format!("{prefix}.b"))?;
    Ok(Self { in_dim, out_dim, wt, b })
  }
}

struct GpuLayerNorm {
  w: Buffer,
  b: Buffer,
}

impl GpuLayerNorm {
  fn load(gpu: &Gpu, g: &Gguf, prefix: &str, dim: usize) -> Result<Self> {
    let w = upload_f32(gpu, g, &format!("{prefix}.w"), &[dim])?;
    let b = upload_f32(gpu, g, &format!("{prefix}.b"), &[dim])?;
    Ok(Self { w, b })
  }
}

struct GpuStem {
  w: Buffer,
  b: Buffer,
  ln: GpuLayerNorm,
}

impl GpuStem {
  fn load(gpu: &Gpu, g: &Gguf, base_c: usize) -> Result<Self> {
    let w = upload_f32(gpu, g, "stem.w", &[1, base_c, 9])?;
    let b = upload_f32(gpu, g, "stem.b", &[base_c])?;
    let ln = GpuLayerNorm::load(gpu, g, "stem.ln", base_c)?;
    Ok(Self { w, b, ln })
  }
}

struct GpuResBlock {
  hc: usize,
  dw1: Buffer,
  pw1: GpuLinear,
  bn1_scale: Buffer,
  bn1_shift: Buffer,
  dw2: Buffer,
  pw2: GpuLinear,
}

impl GpuResBlock {
  fn load(gpu: &Gpu, g: &Gguf, prefix: &str, hc: usize) -> Result<Self> {
    let dw1 = upload_f32(gpu, g, &format!("{prefix}.dw1"), &[hc, 9])?;
    let pw1 = GpuLinear::load(gpu, g, &format!("{prefix}.pw1"), hc, hc, None)?;
    let bn1_scale = upload_f32(gpu, g, &format!("{prefix}.bn1.scale"), &[hc])?;
    let bn1_shift = upload_f32(gpu, g, &format!("{prefix}.bn1.shift"), &[hc])?;
    let dw2 = upload_f32(gpu, g, &format!("{prefix}.dw2"), &[hc, 9])?;
    let bn2_scale = load::read_f32(g, &format!("{prefix}.bn2.scale"), &[hc])?;
    let bn2_shift = load::read_f32(g, &format!("{prefix}.bn2.shift"), &[hc])?;
    let pw2 =
      GpuLinear::load(gpu, g, &format!("{prefix}.pw2"), hc, hc, Some((&bn2_scale, &bn2_shift)))?;
    Ok(Self { hc, dw1, pw1, bn1_scale, bn1_shift, dw2, pw2 })
  }
}

struct GpuConvNeXt1d {
  k: usize,
  dw: Buffer,
  dwb: Buffer,
  pw: GpuLinear,
}

impl GpuConvNeXt1d {
  fn load(gpu: &Gpu, g: &Gguf, prefix: &str, dim: usize, k: usize) -> Result<Self> {
    if k == 0 || k.is_multiple_of(2) {
      bail!("redimnet GPU: convnext1d shape mismatch for k={k} dim={dim}");
    }
    let mut dw_data = load::read_f32(g, &format!("{prefix}.dw"), &[dim, k])?;
    let mut dwb_data = load::read_f32(g, &format!("{prefix}.dwb"), &[dim])?;
    let scale = load::read_f32(g, &format!("{prefix}.scale"), &[dim])?;
    let shift = load::read_f32(g, &format!("{prefix}.shift"), &[dim])?;
    load::fold_depthwise_affine(&mut dw_data, &mut dwb_data, &scale, &shift);
    drop((scale, shift));
    let dw = upload_checked(gpu, &dw_data, &format!("{prefix}.dw"))?;
    drop(dw_data);
    let dwb = upload_checked(gpu, &dwb_data, &format!("{prefix}.dwb"))?;
    drop(dwb_data);
    let pw = GpuLinear::load(gpu, g, &format!("{prefix}.pw"), dim, dim, None)?;
    Ok(Self { k, dw, dwb, pw })
  }
}

struct GpuAttnBlock {
  q: GpuLinear,
  k: GpuLinear,
  v: GpuLinear,
  o: GpuLinear,
  ln1: GpuLayerNorm,
  ff1: GpuLinear,
  ff2: GpuLinear,
  ln2: GpuLayerNorm,
}

impl GpuAttnBlock {
  fn load(gpu: &Gpu, g: &Gguf, prefix: &str, dim: usize) -> Result<Self> {
    Ok(Self {
      q: GpuLinear::load(gpu, g, &format!("{prefix}.q"), dim, dim, None)?,
      k: GpuLinear::load(gpu, g, &format!("{prefix}.k"), dim, dim, None)?,
      v: GpuLinear::load(gpu, g, &format!("{prefix}.v"), dim, dim, None)?,
      o: GpuLinear::load(gpu, g, &format!("{prefix}.o"), dim, dim, None)?,
      ln1: GpuLayerNorm::load(gpu, g, &format!("{prefix}.ln1"), dim)?,
      ff1: GpuLinear::load(gpu, g, &format!("{prefix}.ff1"), dim, dim, None)?,
      ff2: GpuLinear::load(gpu, g, &format!("{prefix}.ff2"), dim, dim, None)?,
      ln2: GpuLayerNorm::load(gpu, g, &format!("{prefix}.ln2"), dim)?,
    })
  }
}

struct GpuTimeContext {
  dim: usize,
  red: GpuLinear,
  ln: GpuLayerNorm,
  cx: [GpuConvNeXt1d; 4],
  att: GpuAttnBlock,
  exp: GpuLinear,
}

impl GpuTimeContext {
  fn load(gpu: &Gpu, g: &Gguf, prefix: &str, cf: usize, dim: usize) -> Result<Self> {
    Ok(Self {
      dim,
      red: GpuLinear::load(gpu, g, &format!("{prefix}.red"), cf, dim, None)?,
      ln: GpuLayerNorm::load(gpu, g, &format!("{prefix}.ln"), dim)?,
      cx: [
        GpuConvNeXt1d::load(gpu, g, &format!("{prefix}.cx0"), dim, CX_KERNELS[0])?,
        GpuConvNeXt1d::load(gpu, g, &format!("{prefix}.cx1"), dim, CX_KERNELS[1])?,
        GpuConvNeXt1d::load(gpu, g, &format!("{prefix}.cx2"), dim, CX_KERNELS[2])?,
        GpuConvNeXt1d::load(gpu, g, &format!("{prefix}.cx3"), dim, CX_KERNELS[3])?,
      ],
      att: GpuAttnBlock::load(gpu, g, &format!("{prefix}.att"), dim)?,
      exp: GpuLinear::load(gpu, g, &format!("{prefix}.exp"), dim, cf, None)?,
    })
  }
}

struct GpuStage {
  agg: Buffer,
  in_c: usize,
  in_f: usize,
  out_f: usize,
  hc: usize,
  kf: usize,
  kt: usize,
  down_wt: Buffer,
  down_b: Buffer,
  blocks: Vec<GpuResBlock>,
  proj: Option<GpuLinear>,
  tc: GpuTimeContext,
}

impl GpuStage {
  fn load(gpu: &Gpu, g: &Gguf, st: &StageSpec, si: usize, cf: usize) -> Result<Self> {
    let sp = format!("s{si}");
    let agg = upload_f32(gpu, g, &format!("{sp}.agg"), &[cf, si + 1])?;
    let down_name = format!("{sp}.down.w");
    let down_wt_data = load::read_down_col_major(g, &down_name, st.in_c, st.hc, st.kf * st.kt)?;
    let down_wt = upload_checked(gpu, &down_wt_data, &down_name)?;
    drop(down_wt_data);
    let down_b = upload_f32(gpu, g, &format!("{sp}.down.b"), &[st.hc])?;

    let mut blocks = Vec::with_capacity(st.n_blocks);
    for bi in 0..st.n_blocks {
      blocks.push(GpuResBlock::load(gpu, g, &format!("{sp}.b{bi}"), st.hc)?);
    }

    let proj = if st.has_proj {
      let sc = load::read_f32(g, &format!("{sp}.proj.scale"), &[st.out_c])?;
      let sh = load::read_f32(g, &format!("{sp}.proj.shift"), &[st.out_c])?;
      Some(GpuLinear::load(gpu, g, &format!("{sp}.proj"), st.hc, st.out_c, Some((&sc, &sh)))?)
    } else {
      None
    };

    let tc = GpuTimeContext::load(gpu, g, &format!("{sp}.tc"), cf, st.tc_h)?;
    Ok(Self {
      agg,
      in_c: st.in_c,
      in_f: st.in_f,
      out_f: st.out_f,
      hc: st.hc,
      kf: st.kf,
      kt: st.kt,
      down_wt,
      down_b,
      blocks,
      proj,
      tc,
    })
  }
}

struct Workspace {
  cap_t: usize,
  last_t: usize,
  groups: Groups,
  mel: Buffer,
  outs: Buffer,
  stage_cur: Buffer,
  work: Buffer,
  h: Buffer,
  patch: Buffer,
  tc_pw: Buffer,
  tc_q: Buffer,
  tc_k: Buffer,
  tc_v: Buffer,
  tc_ctx: Buffer,
  agg_meta: Buffer,
}

impl Workspace {
  fn new(gpu: &Gpu) -> Self {
    let tiny = || gpu.buffer(1);
    Self {
      cap_t: 0,
      last_t: 0,
      groups: Groups::new(),
      mel: tiny(),
      outs: tiny(),
      stage_cur: tiny(),
      work: tiny(),
      h: tiny(),
      patch: tiny(),
      tc_pw: tiny(),
      tc_q: tiny(),
      tc_k: tiny(),
      tc_v: tiny(),
      tc_ctx: tiny(),
      agg_meta: gpu.buffer(MAX_META_ENTRIES * 2),
    }
  }

  fn ensure(&mut self, gpu: &Gpu, enc: &GpuEncoder, t: usize) -> Result<()> {
    if t <= self.cap_t {
      return Ok(());
    }
    let max_bytes = gpu.max_storage_binding_bytes();
    let check = |len: usize, name: &str| -> Result<usize> {
      let bytes = (len.max(1) as u64)
        .checked_mul(size_of::<f32>() as u64)
        .ok_or_else(|| crate::error::Error::Gpu(format!("redimnet GPU: {name} size overflow")))?;
      if bytes > max_bytes {
        bail!("redimnet GPU: {name} ({bytes} B) exceeds max_storage_binding_size ({max_bytes} B)");
      }
      Ok(len.max(1))
    };

    let cf = enc.cf;
    let outs_len = t * cf + enc.stages.iter().map(|s| (t / s.kt) * cf).sum::<usize>();
    let max_res = enc.stages.iter().map(|s| (t / s.kt) * s.out_f * s.hc).max().unwrap_or(0);
    let max_tc = enc.stages.iter().map(|s| (t / s.kt) * s.tc.dim).max().unwrap_or(0);
    let tc_pw_len = max_tc.max(t * enc.pool_l1.out_dim);
    let work_len = (t * cf.max(enc.pool_dim)).max(max_res).max(max_tc);
    let patch_len = (t * cf).max(max_res);

    let mel_len = check(t * N_MELS, "mel")?;
    let outs_len = check(outs_len, "outs")?;
    let stage_cur_len = check(t * cf, "stage_cur")?;
    let work_len = check(work_len, "work")?;
    let patch_len = check(patch_len, "patch")?;
    let tc_pw_len = check(tc_pw_len, "tc_pw")?;
    let max_tc = check(max_tc, "tc")?;

    self.groups.clear();
    self.mel = gpu.buffer(mel_len);
    self.outs = gpu.buffer(outs_len);
    self.stage_cur = gpu.buffer(stage_cur_len);
    self.work = gpu.buffer(work_len);
    self.h = gpu.buffer(work_len);
    self.patch = gpu.buffer(patch_len);
    self.tc_pw = gpu.buffer(tc_pw_len);
    self.tc_q = gpu.buffer(max_tc);
    self.tc_k = gpu.buffer(max_tc);
    self.tc_v = gpu.buffer(max_tc);
    self.tc_ctx = gpu.buffer(max_tc);
    self.cap_t = t;
    self.last_t = 0;
    Ok(())
  }
}

pub(super) struct GpuEncoder {
  gpu: Arc<Gpu>,
  pipes: Pipelines,
  base_c: usize,
  base_f: usize,
  cf: usize,
  final_f: usize,
  pool_dim: usize,
  stem: GpuStem,
  stages: Vec<GpuStage>,
  fin_agg: Buffer,
  head: GpuLinear,
  pool_l1: GpuLinear,
  pool_l2: GpuLinear,
  emb_bn_scale: Buffer,
  emb_bn_shift: Buffer,
  emb_w: Buffer,
  emb_b: Buffer,
  ctx_mean: Buffer,
  ctx_std: Buffer,
  stats: Buffer,
  emb_out: Buffer,
  read: Buffer,
  ws: Mutex<Workspace>,
}

impl GpuEncoder {
  pub(super) fn validate_spec(spec: &ModelSpec) -> Result<()> {
    if spec.stages.len() > MAX_STAGES {
      bail!("redimnet GPU: {} stages exceeds max {MAX_STAGES}", spec.stages.len());
    }
    if spec.base_c == 0
      || spec.base_f != N_MELS
      || spec.base_c.checked_mul(spec.base_f) != Some(spec.cf)
    {
      bail!(
        "redimnet GPU: invalid base dimensions C={} F={} CF={}",
        spec.base_c,
        spec.base_f,
        spec.cf
      );
    }
    if spec.final_f == 0
      || spec.final_f.checked_mul(HEAD_OUT) != Some(spec.pool_dim)
      || spec.final_c.checked_mul(spec.final_f) != Some(spec.cf)
    {
      bail!("redimnet GPU: invalid pool_dim {} for final_f {}", spec.pool_dim, spec.final_f);
    }
    for (si, st) in spec.stages.iter().enumerate() {
      if st.kt == 0 || !TIME_STRIDE.is_multiple_of(st.kt) {
        bail!("redimnet GPU: stage {si} kt={} does not divide {TIME_STRIDE}", st.kt);
      }
      if st.kf == 0
        || st.out_f == 0
        || st.hc == 0
        || st.out_f.checked_mul(st.kf) != Some(st.in_f)
        || st.in_f.checked_mul(st.in_c) != Some(spec.cf)
        || st.in_c.checked_mul(st.kf) != Some(st.out_c)
      {
        bail!("redimnet GPU: stage {si} shape mismatch");
      }
      if !st.has_proj && st.hc != st.out_c {
        bail!("redimnet GPU: stage {si} missing proj for hc={} -> out_c={}", st.hc, st.out_c);
      }
      if st.tc_h == 0 || !st.tc_h.is_multiple_of(N_HEAD) {
        bail!("redimnet GPU: invalid time-context dim {}", st.tc_h);
      }
      let hd = st.tc_h / N_HEAD;
      if hd > MAX_HEAD_DIM {
        bail!("redimnet GPU: head dim {hd} exceeds supported max {MAX_HEAD_DIM}");
      }
      for &k in &CX_KERNELS {
        if k == 0 || k.is_multiple_of(2) {
          bail!("redimnet GPU: convnext1d shape mismatch for k={k} dim={}", st.tc_h);
        }
      }
    }
    Ok(())
  }

  /// Streams validated F32 weights directly from `g` into GPU buffers one tensor/stage at a time,
  /// avoiding CPU panel packing and full-model host retention.
  pub(super) fn load_gguf(gpu: Arc<Gpu>, g: &Gguf, spec: &ModelSpec) -> Result<Self> {
    Self::validate_spec(spec)?;
    let pipes = gpu.compile_scoped(|| Pipelines::compile(&gpu))?;
    let stem = GpuStem::load(&gpu, g, spec.base_c)?;
    let mut stages = Vec::with_capacity(spec.stages.len());
    for (si, st) in spec.stages.iter().enumerate() {
      stages.push(GpuStage::load(&gpu, g, st, si, spec.cf)?);
    }
    let fin_agg = upload_f32(&gpu, g, "fin.agg", &[spec.cf, spec.stages.len() + 1])?;
    let head = GpuLinear::load(&gpu, g, "head", spec.final_c, HEAD_OUT, None)?;
    let pool_l1 = GpuLinear::load(&gpu, g, "pool.l1", spec.pool_dim * 3, 128, None)?;
    let pool_l2 = GpuLinear::load(&gpu, g, "pool.l2", 128, spec.pool_dim, None)?;
    let emb_bn_scale = upload_f32(&gpu, g, "emb.bn.scale", &[spec.pool_dim * 2])?;
    let emb_bn_shift = upload_f32(&gpu, g, "emb.bn.shift", &[spec.pool_dim * 2])?;
    let emb_w = upload_f32(&gpu, g, "emb.w", &[spec.pool_dim * 2, EMB_DIM])?;
    let emb_b = upload_f32(&gpu, g, "emb.b", &[EMB_DIM])?;
    let ctx_mean = gpu.buffer(spec.pool_dim);
    let ctx_std = gpu.buffer(spec.pool_dim);
    let stats = gpu.buffer(spec.pool_dim * 2);
    let emb_out = gpu.buffer(EMB_DIM);
    let read = gpu.readback(EMB_DIM);
    let ws = Mutex::new(Workspace::new(&gpu));

    Ok(Self {
      gpu,
      pipes,
      base_c: spec.base_c,
      base_f: spec.base_f,
      cf: spec.cf,
      final_f: spec.final_f,
      pool_dim: spec.pool_dim,
      stem,
      stages,
      fin_agg,
      head,
      pool_l1,
      pool_l2,
      emb_bn_scale,
      emb_bn_shift,
      emb_w,
      emb_b,
      ctx_mean,
      ctx_std,
      stats,
      emb_out,
      read,
      ws,
    })
  }

  pub(super) fn encode(&self, mel: &[f32], frames: usize) -> Result<Vec<f32>> {
    if frames == 0 || !frames.is_multiple_of(TIME_STRIDE) {
      bail!("redimnet GPU: frames ({frames}) must be a positive multiple of {TIME_STRIDE}");
    }
    if mel.len() != frames * N_MELS {
      bail!("redimnet GPU: mel len {} != frames*N_MELS ({})", mel.len(), frames * N_MELS);
    }
    // The widest stage dispatches one GEMM tile per 32 time-frequency rows.
    let max_frames = (MAX_GRID as usize * 32) / self.base_f;
    if frames > max_frames {
      bail!("redimnet GPU: frames ({frames}) exceeds GPU dispatch limit {max_frames}");
    }

    let mut ws = self.ws.lock().unwrap_or_else(PoisonError::into_inner);
    ws.ensure(&self.gpu, self, frames)?;

    let mut row_offs = [0usize; MAX_META_ENTRIES];
    if ws.last_t != frames {
      let mut meta = [0u32; MAX_META_ENTRIES * 2];
      meta[MAX_META_ENTRIES] = 1; // stem stride
      let mut cur_row = frames;
      for (si, st) in self.stages.iter().enumerate() {
        row_offs[si + 1] = cur_row;
        meta[si + 1] = cur_row as u32;
        meta[MAX_META_ENTRIES + si + 1] = st.kt as u32;
        cur_row += frames / st.kt;
      }
      self.gpu.write(&ws.agg_meta, bytemuck::cast_slice(&meta));
      ws.last_t = frames;
    } else {
      let mut cur_row = frames;
      for (si, st) in self.stages.iter().enumerate() {
        row_offs[si + 1] = cur_row;
        cur_row += frames / st.kt;
      }
    }

    self.gpu.write(&ws.mel, mel);

    let mut groups = std::mem::replace(&mut ws.groups, Groups::new());
    let ws_ref = &*ws;
    let raw = self.gpu.run(&mut groups, &self.emb_out, &self.read, EMB_DIM, |pass| {
      // Stem: 3x3 same Conv2D + LayerNorm -> outs[0..frames]
      dispatch(
        pass,
        &self.pipes.stem,
        &[&ws_ref.mel, &self.stem.w, &self.stem.b, &ws_ref.stage_cur],
        &StemParams { t: frames as u32, f: self.base_f as u32, out_c: self.base_c as u32 },
        [(self.base_f * self.base_c).div_ceil(256) as u32, frames as u32, 1],
      );
      dispatch_ln(
        pass,
        &self.pipes.layernorm,
        &self.stem.ln,
        &ws_ref.stage_cur,
        frames * self.base_f,
        self.base_c,
      );
      pass.copy_rows(&ws_ref.stage_cur, &ws_ref.outs, &[(0, 0, frames)], self.cf);

      // Stages (submitted through Pass::layers to avoid i915 timeouts on long clips).
      let stage_indices: Vec<usize> = (0..self.stages.len()).collect();
      pass.layers(&stage_indices, |pass, &si| {
        let st = &self.stages[si];
        let t_out = frames / st.kt;
        let width = st.out_f * st.hc;

        // 1. Aggregate previous stage outputs -> work[t][cf]
        dispatch(
          pass,
          &self.pipes.agg,
          &[&ws_ref.outs, &st.agg, &ws_ref.agg_meta, &ws_ref.work],
          &AggParams { rows: frames as u32, cf: self.cf as u32, num_stages: (si + 1) as u32 },
          [self.cf.div_ceil(256) as u32, frames as u32, 1],
        );

        // 2. Patch gather -> patch, down GEMM -> h
        let k_total = st.kf * st.kt * st.in_c;
        dispatch(
          pass,
          &self.pipes.down_gather,
          &[&ws_ref.work, &ws_ref.patch],
          &DownParams {
            t_out: t_out as u32,
            in_f: st.in_f as u32,
            in_c: st.in_c as u32,
            out_f: st.out_f as u32,
            kf: st.kf as u32,
            kt: st.kt as u32,
          },
          [(st.out_f * k_total).div_ceil(256) as u32, t_out as u32, 1],
        );
        dispatch_gemm(
          pass,
          &self.pipes.gemm,
          &ws_ref.patch,
          &st.down_wt,
          &st.down_b,
          &st.down_b,
          &st.down_b,
          &ws_ref.h,
          t_out * st.out_f,
          st.hc,
          k_total,
          EPI_NONE,
        );

        // 3. Residual blocks (patch is reused as mid buffer).
        let dw_grid = [(width).div_ceil(256) as u32, t_out as u32, 1];
        for blk in &st.blocks {
          let rows = t_out * st.out_f;
          dispatch(
            pass,
            &self.pipes.dwconv3x3,
            &[&ws_ref.h, &blk.dw1, &ws_ref.work],
            &DwParams { t: t_out as u32, f: st.out_f as u32, c: blk.hc as u32 },
            dw_grid,
          );
          dispatch_gemm(
            pass,
            &self.pipes.gemm,
            &ws_ref.work,
            &blk.pw1.wt,
            &blk.pw1.b,
            &blk.bn1_scale,
            &blk.bn1_shift,
            &ws_ref.patch,
            rows,
            blk.hc,
            blk.hc,
            EPI_RELU_AFFINE,
          );
          dispatch(
            pass,
            &self.pipes.dwconv3x3,
            &[&ws_ref.patch, &blk.dw2, &ws_ref.work],
            &DwParams { t: t_out as u32, f: st.out_f as u32, c: blk.hc as u32 },
            dw_grid,
          );
          dispatch_gemm(
            pass,
            &self.pipes.gemm,
            &ws_ref.work,
            &blk.pw2.wt,
            &blk.pw2.b,
            &blk.pw2.b,
            &blk.pw2.b,
            &ws_ref.h,
            rows,
            blk.hc,
            blk.hc,
            EPI_ADD_RELU,
          );
        }

        // 4. Optional projection into stage_cur.
        if let Some(proj) = &st.proj {
          dispatch_gemm(
            pass,
            &self.pipes.gemm,
            &ws_ref.h,
            &proj.wt,
            &proj.b,
            &proj.b,
            &proj.b,
            &ws_ref.stage_cur,
            t_out * st.out_f,
            proj.out_dim,
            proj.in_dim,
            EPI_NONE,
          );
        } else {
          pass.copy_rows(&ws_ref.h, &ws_ref.stage_cur, &[(0, 0, t_out)], self.cf);
        }

        // 5. TimeContext block (updates stage_cur in-place via residual exp projection).
        run_tc(pass, &self.pipes, &st.tc, t_out, ws_ref);

        // 6. Store stage output in outs buffer for subsequent aggregations.
        pass.copy_rows(&ws_ref.stage_cur, &ws_ref.outs, &[(0, row_offs[si + 1], t_out)], self.cf);
        &ws_ref.outs
      });

      // Final aggregation -> stage_cur[t][cf]
      dispatch(
        pass,
        &self.pipes.agg,
        &[&ws_ref.outs, &self.fin_agg, &ws_ref.agg_meta, &ws_ref.stage_cur],
        &AggParams {
          rows: frames as u32,
          cf: self.cf as u32,
          num_stages: (self.stages.len() + 1) as u32,
        },
        [self.cf.div_ceil(256) as u32, frames as u32, 1],
      );

      // Head linear -> work[t * final_f][HEAD_OUT], to1d -> h[t][pool_dim]
      dispatch_gemm(
        pass,
        &self.pipes.gemm,
        &ws_ref.stage_cur,
        &self.head.wt,
        &self.head.b,
        &self.head.b,
        &self.head.b,
        &ws_ref.work,
        frames * self.final_f,
        self.head.out_dim,
        self.head.in_dim,
        EPI_NONE,
      );
      dispatch(
        pass,
        &self.pipes.to1d,
        &[&ws_ref.work, &ws_ref.h],
        &To1dParams { t: frames as u32, f: self.final_f as u32, c: HEAD_OUT as u32 },
        [self.pool_dim.div_ceil(256) as u32, frames as u32, 1],
      );

      // ASTP pooling + fused BN affine -> stats[2 * pool_dim]
      let astp_grid = [self.pool_dim.div_ceil(256) as u32, 1, 1];
      dispatch(
        pass,
        &self.pipes.astp_moments,
        &[&ws_ref.h, &self.ctx_mean, &self.ctx_std],
        &AstpParams { t: frames as u32, dim: self.pool_dim as u32, eps: POOL_EPS },
        astp_grid,
      );
      dispatch(
        pass,
        &self.pipes.astp_l1,
        &[
          &ws_ref.h,
          &self.ctx_mean,
          &self.ctx_std,
          &self.pool_l1.wt,
          &self.pool_l1.b,
          &ws_ref.tc_pw,
        ],
        &AstpL1Params {
          m: frames as u32,
          n: self.pool_l1.out_dim as u32,
          dim: self.pool_dim as u32,
        },
        [self.pool_l1.out_dim.div_ceil(32) as u32, frames.div_ceil(32) as u32, 1],
      );
      dispatch_gemm(
        pass,
        &self.pipes.gemm,
        &ws_ref.tc_pw,
        &self.pool_l2.wt,
        &self.pool_l2.b,
        &self.pool_l2.b,
        &self.pool_l2.b,
        &ws_ref.work,
        frames,
        self.pool_l2.out_dim,
        self.pool_l2.in_dim,
        EPI_NONE,
      );
      dispatch(
        pass,
        &self.pipes.astp_reduce,
        &[&ws_ref.h, &ws_ref.work, &self.emb_bn_scale, &self.emb_bn_shift, &self.stats],
        &AstpParams { t: frames as u32, dim: self.pool_dim as u32, eps: POOL_EPS },
        astp_grid,
      );

      // Final embedding linear -> emb_out[EMB_DIM]
      dispatch(
        pass,
        &self.pipes.emb_gemv,
        &[&self.stats, &self.emb_w, &self.emb_b, &self.emb_out],
        &EmbParams { out_dim: EMB_DIM as u32, in_dim: (self.pool_dim * 2) as u32 },
        [EMB_DIM as u32, 1, 1],
      );
    });
    ws.groups = groups;

    Ok(UnitVec::from_raw(raw?, "redimnet embedding")?.into_vec())
  }
}

fn dispatch<P: bytemuck::NoUninit>(
  pass: &mut Pass<'_>,
  kernel: &Kernel,
  buffers: &[&Buffer],
  params: &P,
  grid: [u32; 3],
) {
  pass.dispatch_custom(&kernel.pipeline, &kernel.bgl, buffers, bytemuck::bytes_of(params), grid);
}

#[allow(clippy::too_many_arguments)]
fn dispatch_gemm(
  pass: &mut Pass<'_>,
  kernel: &Kernel,
  a: &Buffer,
  wt: &Buffer,
  bias: &Buffer,
  aux_s: &Buffer,
  aux_b: &Buffer,
  dst: &Buffer,
  m: usize,
  n: usize,
  k: usize,
  mode: u32,
) {
  if m == 0 || n == 0 || k == 0 {
    return;
  }
  dispatch(
    pass,
    kernel,
    &[a, wt, bias, aux_s, aux_b, dst],
    &GemmParams { m: m as u32, n: n as u32, k: k as u32, mode },
    [n.div_ceil(32) as u32, m.div_ceil(32) as u32, 1],
  );
}

fn dispatch_ln(
  pass: &mut Pass<'_>,
  kernel: &Kernel,
  ln: &GpuLayerNorm,
  x: &Buffer,
  rows: usize,
  dim: usize,
) {
  if rows == 0 || dim == 0 {
    return;
  }
  let rx = rows.min(MAX_GRID as usize) as u32;
  let ry = rows.div_ceil(MAX_GRID as usize) as u32;
  dispatch(
    pass,
    kernel,
    &[&ln.w, &ln.b, x],
    &LnParams { rows: rows as u32, dim: dim as u32, eps: LN_EPS },
    [rx, ry, 1],
  );
}

fn run_tc(pass: &mut Pass<'_>, pipes: &Pipelines, tc: &GpuTimeContext, t: usize, ws: &Workspace) {
  let dim = tc.dim;
  let hd = dim / N_HEAD;
  let scale = (hd as f32).powf(-0.5);

  dispatch_gemm(
    pass,
    &pipes.gemm,
    &ws.stage_cur,
    &tc.red.wt,
    &tc.red.b,
    &tc.red.b,
    &tc.red.b,
    &ws.work,
    t,
    tc.red.out_dim,
    tc.red.in_dim,
    EPI_NONE,
  );
  dispatch_ln(pass, &pipes.layernorm, &tc.ln, &ws.work, t, dim);

  let cx_grid = [dim.div_ceil(256) as u32, t as u32, 1];
  for cx in &tc.cx {
    dispatch(
      pass,
      &pipes.cx_dw_gelu,
      &[&ws.work, &cx.dw, &cx.dwb, &ws.h],
      &CxParams { t: t as u32, dim: dim as u32, k: cx.k as u32 },
      cx_grid,
    );
    dispatch_gemm(
      pass,
      &pipes.gemm,
      &ws.h,
      &cx.pw.wt,
      &cx.pw.b,
      &cx.pw.b,
      &cx.pw.b,
      &ws.work,
      t,
      cx.pw.out_dim,
      cx.pw.in_dim,
      EPI_ADD,
    );
  }

  let att = &tc.att;
  dispatch_gemm(
    pass,
    &pipes.gemm,
    &ws.work,
    &att.q.wt,
    &att.q.b,
    &att.q.b,
    &att.q.b,
    &ws.tc_q,
    t,
    dim,
    dim,
    EPI_NONE,
  );
  dispatch_gemm(
    pass,
    &pipes.gemm,
    &ws.work,
    &att.k.wt,
    &att.k.b,
    &att.k.b,
    &att.k.b,
    &ws.tc_k,
    t,
    dim,
    dim,
    EPI_NONE,
  );
  dispatch_gemm(
    pass,
    &pipes.gemm,
    &ws.work,
    &att.v.wt,
    &att.v.b,
    &att.v.b,
    &att.v.b,
    &ws.tc_v,
    t,
    dim,
    dim,
    EPI_NONE,
  );
  dispatch(
    pass,
    &pipes.mha,
    &[&ws.tc_q, &ws.tc_k, &ws.tc_v, &ws.tc_ctx],
    &MhaParams { t: t as u32, dim: dim as u32, n_head: N_HEAD as u32, hd: hd as u32, scale },
    [t as u32, N_HEAD as u32, 1],
  );
  dispatch_gemm(
    pass,
    &pipes.gemm,
    &ws.tc_ctx,
    &att.o.wt,
    &att.o.b,
    &att.o.b,
    &att.o.b,
    &ws.work,
    t,
    dim,
    dim,
    EPI_ADD,
  );
  dispatch_ln(pass, &pipes.layernorm, &att.ln1, &ws.work, t, dim);

  dispatch_gemm(
    pass,
    &pipes.gemm,
    &ws.work,
    &att.ff1.wt,
    &att.ff1.b,
    &att.ff1.b,
    &att.ff1.b,
    &ws.h,
    t,
    att.ff1.out_dim,
    att.ff1.in_dim,
    EPI_GELU_NEW,
  );
  dispatch_gemm(
    pass,
    &pipes.gemm,
    &ws.h,
    &att.ff2.wt,
    &att.ff2.b,
    &att.ff2.b,
    &att.ff2.b,
    &ws.work,
    t,
    att.ff2.out_dim,
    att.ff2.in_dim,
    EPI_ADD,
  );
  dispatch_ln(pass, &pipes.layernorm, &att.ln2, &ws.work, t, dim);

  dispatch_gemm(
    pass,
    &pipes.gemm,
    &ws.work,
    &tc.exp.wt,
    &tc.exp.b,
    &tc.exp.b,
    &tc.exp.b,
    &ws.stage_cur,
    t,
    tc.exp.out_dim,
    tc.exp.in_dim,
    EPI_ADD,
  );
}
