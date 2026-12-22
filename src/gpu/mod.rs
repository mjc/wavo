// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! wgpu device, weight upload, and a recorder that encodes kernel dispatches into compute passes.
//! Each kernel has a portable version; a fast one (subgroups, cooperative matrices) replaces it
//! when the device supports it and a probe dispatch of that pipeline succeeds.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, mpsc};

mod formats;
mod pipelines;
mod shader;

use pipelines::{BatchCap, GemvCache, GemvOp};
use shader::{FastStage, Reduction, WtStaging};
use wgpu::BindGroup;
pub use wgpu::Buffer;

use crate::error::{Error, Result, bail};
use crate::gguf::{
  Tensor, Type, q4_0_packed, q4_1_packed, q4k_dm_bytes, q4k_packed, q5_1_packed, q5_packed,
  q5k_codes, q5k_scales, q6k_packed, q6k_scales,
};

/// Pipeline order: F32, F16, Q8_0, Q5_0, Q4_0, Q4_1, Q5_1, Q4_K, Q6_K, Q5_K.
const WEIGHT_TYPES: usize = 10;

type Pipeline = wgpu::ComputePipeline;

/// Bind groups cached per dispatch, each with the pipeline and buffers it was made for.
pub type Groups = Vec<(Pipeline, Vec<Buffer>, BindGroup)>;

/// Submissions a call may make (slots in `Gpu::marks`).
const MARKS: u64 = 512;

/// The GPU a [`Model`](crate::Model) runs on, and the graphics API it reaches it through, as the
/// driver reports them when the model loads; or the Neural Engine. See
/// [`Model::device`](crate::Model::device).
///
/// `Display` gives a line for logs and settings screens, such as
/// `NVIDIA GeForce RTX 4060 Laptop GPU (Vulkan, discrete)` or `Apple M2 Neural Engine (Core ML)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Device {
  /// The adapter's name, such as `Apple M2` or `NVIDIA GeForce RTX 4060 Laptop GPU`. The driver
  /// chooses it: no format is promised, and it may change with a driver update.
  pub name: String,
  /// The graphics API the model runs through.
  pub api: Api,
  /// Whether the adapter is a discrete, integrated or software GPU.
  pub kind: DeviceKind,
  /// The driver's name and version as the driver reports them, such as `NVIDIA 591.44` on Vulkan
  /// or `32.0.15.9144` on DX12. No format is promised; empty when the driver reports neither, as
  /// on Metal.
  pub driver: String,
  /// The kernels wavo runs on the adapter: from [`devices`](crate::devices), those its features
  /// allow; from [`Model::device`](crate::Model::device), the GEMM's after its probe at load,
  /// which falls back to [`Kernels::Portable`] when the driver computes it wrong (other fast
  /// kernels fall back one by one).
  pub kernels: Kernels,
}

/// The graphics API a [`Device`] is reached through.
///
/// wavo picks it as [`Model::device`](crate::Model::device) describes; wgpu's `WGPU_BACKEND`
/// environment variable (`vulkan`, `metal` or `dx12`) overrides the choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Api {
  /// Apple's Metal, on macOS.
  Metal,
  /// Vulkan, on Linux and Windows.
  Vulkan,
  /// Direct3D 12, on Windows without a Vulkan driver.
  Dx12,
  /// Apple's Core ML, which runs a model on the Neural Engine.
  CoreMl,
  /// None: wavo's own kernels on the CPU ([`Backend::Cpu`](crate::Backend::Cpu)).
  Cpu,
}

/// The kind of adapter a [`Device`] is, as the driver reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DeviceKind {
  /// A GPU with its own memory, such as a desktop or laptop graphics card.
  DiscreteGpu,
  /// A GPU that shares the system's memory, such as Apple Silicon's or an Intel iGPU.
  IntegratedGpu,
  /// A GPU emulated on the CPU, such as WARP on Windows or llvmpipe on Linux: it works, but much
  /// slower than a real GPU.
  SoftwareGpu,
  /// A virtual GPU (in a virtual machine) or one the driver doesn't classify.
  OtherGpu,
  /// The Neural Engine of an Apple Silicon Mac, reached through Core ML: see
  /// [`Backend::NeuralEngine`](crate::Backend::NeuralEngine).
  NeuralEngine,
  /// The CPU: see [`Backend::Cpu`](crate::Backend::Cpu).
  Cpu,
}

/// The kernels wavo runs on a [`Device`], chosen at load from the adapter's features: a fast tier
/// replaces portable kernels on the hardware it targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Kernels {
  /// Portable WGSL, which runs on any adapter.
  Portable,
  /// Subgroup kernels on 8×8 cooperative matrices of F32 and F16: Apple GPUs.
  Matrix8,
  /// The GEMM and flash attention on 16×16 F16 cooperative matrices: NVIDIA and RADV Wave64 GPUs.
  Matrix16,
  /// [`Matrix8`](Self::Matrix8) with the GEMM on the Metal 4 tensor API: Apple M5 / A19 and newer.
  Tensor,
  /// No wavo kernels: on the [`NeuralEngine`](DeviceKind::NeuralEngine), the encoder is a Core ML
  /// program (F16 with 8-bit weights) that the system compiles.
  CoreMl,
  /// wavo's kernels on the [`Cpu`](DeviceKind::Cpu): AVX2 and FMA on x86_64, NEON on ARM.
  Cpu,
}

/// The GPU adapters for [`crate::devices`], the one `adapter()` picks first, at least up to
/// index `upto` (see `adapters`).
pub fn devices(upto: usize) -> Result<Vec<Device>> {
  Ok(adapters(upto)?.iter().map(|a| Device::new(&a.get_info(), kernels(a))).collect())
}

/// The adapters in the order of [`devices`], at least up to index `upto`: the one `adapter()`
/// picks, the others of its instance (Vulkan and Metal, or DX12 only), then DX12's when `upto`
/// is past them. Enumerating on the picked adapter's instance saves a second Vulkan instance,
/// and DX12's only starts when needed: each takes tens of milliseconds on Windows.
fn adapters(upto: usize) -> Result<Vec<wgpu::Adapter>> {
  let (instance, first) = picked()?;
  let info = first.get_info();
  let mut all = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
  // One of them: two identical GPUs may report the same info.
  if let Some(i) = all.iter().position(|a| a.get_info() == info) {
    all.remove(i);
  }

  all.insert(0, first);
  if upto >= all.len() && info.backend != wgpu::Backend::Dx12 {
    let dx12 = self::instance(wgpu::Backends::DX12);
    all.extend(pollster::block_on(dx12.enumerate_adapters(wgpu::Backends::DX12)));
  }

  Ok(all)
}

/// The adapter at `index` of [`devices`], else the one `adapter()` picks.
fn adapter_at(index: Option<usize>) -> Result<wgpu::Adapter> {
  let i = match index {
    None | Some(0) => return adapter(),
    Some(i) => i,
  };
  let mut all = adapters(i)?;
  if i >= all.len() {
    let n = all.len();
    return Err(Error::Gpu(format!("no GPU at index {i}: wavo::devices() lists {n}")));
  }

  Ok(all.swap_remove(i))
}

/// The kernels `adapter`'s features allow, before their probes.
fn kernels(adapter: &wgpu::Adapter) -> Kernels {
  choose_kernels(&AdapterFacts::from(adapter)).kernels()
}

impl Device {
  /// The warning for a GPU emulated on the CPU, the one wavo's CLI prints; `None` for a real GPU.
  pub fn warning(&self) -> Option<String> {
    let fix =
      if cfg!(windows) { "install the GPU's driver" } else { "install the GPU's Vulkan driver" };
    let msg = "is a software GPU, emulated on the CPU: expect 10-50x slower transcription";
    (self.kind == DeviceKind::SoftwareGpu).then(|| format!("{} {msg}; {fix}", self.name))
  }

  /// The device of an adapter from `adapter()` or `devices()`.
  fn new(info: &wgpu::AdapterInfo, kernels: Kernels) -> Self {
    let api = match info.backend {
      wgpu::Backend::Metal => Api::Metal,
      wgpu::Backend::Vulkan => Api::Vulkan,
      wgpu::Backend::Dx12 => Api::Dx12,
      backend => unreachable!("adapter() doesn't request {backend:?}"),
    };
    let kind = match info.device_type {
      wgpu::DeviceType::DiscreteGpu => DeviceKind::DiscreteGpu,
      wgpu::DeviceType::IntegratedGpu => DeviceKind::IntegratedGpu,
      wgpu::DeviceType::Cpu => DeviceKind::SoftwareGpu,
      wgpu::DeviceType::VirtualGpu | wgpu::DeviceType::Other => DeviceKind::OtherGpu,
    };
    let driver = [info.driver.trim(), info.driver_info.trim()];
    let driver = driver.into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" ");
    Self { name: info.name.clone(), api, kind, driver, kernels }
  }
}

impl std::fmt::Display for Device {
  fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
    let api = match self.api {
      Api::Metal => "Metal",
      Api::Vulkan => "Vulkan",
      Api::Dx12 => "DX12",
      Api::CoreMl => "Core ML",
      Api::Cpu => return write!(f, "{} ({})", self.name, self.driver),
    };
    let kind = match self.kind {
      DeviceKind::DiscreteGpu => "discrete",
      DeviceKind::IntegratedGpu => "integrated",
      DeviceKind::SoftwareGpu => "software",
      DeviceKind::OtherGpu => "other",
      DeviceKind::NeuralEngine | DeviceKind::Cpu => return write!(f, "{} ({api})", self.name),
    };
    write!(f, "{} ({api}, {kind})", self.name)
  }
}

pub struct Gpu {
  /// What `Model::device` reports.
  info: Device,
  device: wgpu::Device,
  queue: wgpu::Queue,
  /// Usage of weight buffers. On unified memory they are also `MAP_WRITE`, so filling their
  /// mapping writes the buffer itself: no staging copy. Else `COPY_DST`, for those copies.
  weights: wgpu::BufferUsages,
  kernels: Portable,
  fast: Fast,
  /// Bound for a writable output a dispatch doesn't use, so no writable binding aliases another.
  spare: Buffer,
  /// Partial (value_bits, index) pairs for two-stage `Pass::argmax`.
  argmax_part: Buffer,
  /// One slot per submission of a call, set to the call's number when its work is done. A driver
  /// may cancel a long submission and report success (i915 does after 20 s), which would read
  /// back the previous call's output; a slot without the number makes the call an error instead.
  marks: Buffer,
  marks_read: Buffer,
  /// The last call's number.
  calls: AtomicU32,
  /// Bytes of weights staged since the last submission (see `Gpu::filled`).
  pending: AtomicU64,
  /// Held from a call's first submission to its readback: calls share `marks`.
  busy: Mutex<()>,
  /// The first device-lost or uncaptured wgpu error, reported by the next call.
  failure: Arc<Mutex<Option<String>>>,
  /// The tensor GEMM's input as f16, grown to the largest so far (bind groups keep older ones).
  halves: Mutex<Option<Buffer>>,
  /// Adapter's `[subgroup_min_size, subgroup_max_size]`.
  subgroups: [u32; 2],
  /// Dedicated VRAM reported by the OS for this adapter, when available (Linux DRM sysfs).
  vram_bytes: Option<u64>,
  /// Linear uploads, when a test asked for them before this device was created.
  #[cfg(all(test, feature = "hub"))]
  packed: Option<Arc<Mutex<Vec<WeightBytes>>>>,
}

/// One linear upload. `weight` and `scales` are the resident buffer sizes, including rows padded
/// to a multiple of 64.
#[cfg(all(test, feature = "hub"))]
pub(crate) struct WeightBytes {
  /// Rows stored, before that pad.
  pub rows: usize,
  /// Rows allocated.
  pub n: usize,
  /// Weights in a row.
  pub k: usize,
  /// GEMM index: 0 F32, 1 F16, 2 Q8_0, 3 Q5_0, 4 Q4_0, 5 Q4_1, 6 Q5_1, 7 Q4_K, 8 Q6_K, 9 Q5_K.
  pub ty: usize,
  /// Bytes of the weight buffer.
  pub weight: u64,
  /// Bytes of the scale buffer, 0 when the type has none.
  pub scales: u64,
}

#[cfg(all(test, feature = "hub"))]
thread_local! {
  static PACK_NEXT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The next device records each linear upload into [`Gpu::weight_bytes`].
#[cfg(all(test, feature = "hub"))]
pub(crate) fn record_weights() -> WeightGuard {
  PACK_NEXT.with(|c| c.set(true));
  WeightGuard
}

/// Clears [`record_weights`] if the device was never created.
#[cfg(all(test, feature = "hub"))]
pub(crate) struct WeightGuard;

#[cfg(all(test, feature = "hub"))]
impl Drop for WeightGuard {
  fn drop(&mut self) {
    PACK_NEXT.with(|c| c.set(false));
  }
}

#[cfg(all(test, feature = "hub"))]
fn armed_weights() -> Option<Arc<Mutex<Vec<WeightBytes>>>> {
  PACK_NEXT.with(|c| c.take().then(|| Arc::new(Mutex::new(Vec::new()))))
}

/// Valid `gemm.wgsl` / `gemm_cpu.wgsl` tile geometries (`cols × rows`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PortableTile {
  /// 128 × 64 (`gemm.wgsl`, `ROWS = 64`).
  Rows64,
  /// 128 × 32 (`gemm.wgsl`, `ROWS = 32`), used as the 16×16 tier's small-GEMM fallback.
  Rows32,
  /// 64 × 64 (`gemm_cpu.wgsl`, `gemm64`), used on CPU adapters.
  Cpu,
}

impl PortableTile {
  const fn dims(self) -> (u16, u16) {
    match self {
      Self::Rows64 => (128, 64),
      Self::Rows32 => (128, 32),
      Self::Cpu => (64, 64),
    }
  }
}

/// Which portable GEMM shader and tile geometry `Portable::new` compiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PortableGemmMode {
  /// `gemm.wgsl` (or `gemm_cpu.wgsl` for [`PortableTile::Cpu`]).
  F32(PortableTile),
  /// `gemm_f16.wgsl` (64 × 64 and 64 × 32 tiles) on non-cooperative GPUs with `SHADER_F16`.
  F16,
}

/// Portable GEMM pipelines: either `gemm.wgsl` (`F32`) or `gemm_f16.wgsl` (`F16`) on
/// non-cooperative GPUs with `SHADER_F16`.
enum PortableGemm {
  /// `gemm.wgsl` (`gemm` or `gemm64`), all 5 bindings.
  F32 { pipes: ByWeight<Pipeline>, tile: PortableTile },
  /// `gemm_f16.wgsl` (64-column tiles, 4 bindings for F32/F16 and 5 for `Q8_0`), specialized for
  /// 64- and 32-row tiles. `None` for weight types it doesn't read (the other quantized types).
  F16 { rows64: ByWeight<Option<Pipeline>>, rows32: ByWeight<Option<Pipeline>> },
}

impl PortableGemm {
  /// Picks the portable GEMM pipeline, active buffer bindings, and dispatch grid for `l` × `m`.
  fn dispatch<'a>(
    &'a self,
    l: &Linear,
    m: usize,
    buffers: &'a [&'a Buffer; 5],
  ) -> Option<(&'a Pipeline, &'a [&'a Buffer], [usize; 3])> {
    let ty = l.weight.kind();
    match self {
      Self::F16 { rows64, rows32 } => {
        let cols = l.n.div_ceil(64);
        let (m4, m8) = (m.div_ceil(32), m.div_ceil(64));
        // Prefer 32-row tiles when 64-row tiles leave too few workgroups or pad more rows.
        let use_32 = m8 * cols < 64 || (m <= 224 && m4 * 32 < m8 * 64);
        let (pipe, rows) = if use_32 { (rows32.get(ty), 32) } else { (rows64.get(ty), 64) };
        let pipe = pipe.as_ref()?;
        // `gemm_w_f32` and `gemm_w_f16` bind 4 slots; `gemm_q8` binds all 5 (including scales).
        let bind = match ty {
          GemmWeight::Q8_0 => &buffers[..],
          GemmWeight::F32 | GemmWeight::F16 => &buffers[..4],
          _ => unreachable!("only F32, F16 and Q8_0 compile in gemm_f16.wgsl"),
        };
        Some((pipe, bind, [cols, m.div_ceil(rows), 1]))
      }
      Self::F32 { pipes, tile } => {
        let (tile_cols, rows) = tile.dims();
        // Q4_K's pipeline is compiled at 64 columns.
        let cols = match (ty, tile) {
          (GemmWeight::Q4_K, PortableTile::Rows64 | PortableTile::Rows32) => 64,
          _ => tile_cols,
        };
        Some((
          pipes.get(ty),
          &buffers[..],
          [l.n.div_ceil(usize::from(cols)), m.div_ceil(usize::from(rows)), 1],
        ))
      }
    }
  }
}

/// The portable kernels, which every adapter runs; `Fast` replaces some of them.
struct Portable {
  gemm: PortableGemm,
  layer_norm: Pipeline,
  im2col: Pipeline,
  conv_glu: Pipeline,
  flash: Pipeline,
  relative: Pipeline,
  scores: Pipeline,
  softmax: Pipeline,
  values: Pipeline,
  depthwise: Pipeline,
  first_depthwise: Pipeline,
  flatten: Pipeline,
  rope: Pipeline,
  group_norm: Pipeline,
  swiglu: Pipeline,
  relu: Pipeline,
  argmax: Pipeline,
  argmax_part: Pipeline,
  argmax_merge: Pipeline,
  mark: Pipeline,
  copy_cols: Pipeline,
  /// Retained when `gemm.wgsl` was compiled eagerly; `None` on `PortableGemm::F16` so encoder-only
  /// models skip compiling `gemm.wgsl`.
  gemm_module: Option<wgpu::ShaderModule>,
  /// Exponent-preserving `gemm.wgsl` (`wt: array<vec4<f32>, 1024>`), compiled lazily on first use
  /// by a [`Linear`] whose weights are not guaranteed to fit binary16.
  gemm_wide: OnceLock<ByWeight<Pipeline>>,
  /// Compiled on first use: only encoder–decoder models need them.
  decoder: OnceLock<Decoder>,
  /// Compiled on first use: only GigaAM's Zapformer needs them.
  zap: OnceLock<Zap>,
  /// Compiled on first use: only Cohere Transcribe needs them.
  cohere: OnceLock<Cohere>,
  /// Compiled on first use: only Qwen3.5 hybrid translation models need them.
  qwen35: OnceLock<Qwen35>,
  /// Compiled on first use: only Gemma 3 translation models need them.
  gemma3: OnceLock<Gemma3>,
  /// Compiled on first use: batched Qwen3/MOSS decoder kernels.
  qwen3_batch: OnceLock<Qwen3Batch>,
  /// Compiled on first use: only Gemma 4 translation models need them.
  gemma4: OnceLock<Gemma4>,
}

/// `zap.wgsl`.
struct Zap {
  im2col2d: Pipeline,
  dw2d: Pipeline,
  rms_norm: Pipeline,
  rms_norm_row: Pipeline,
  mix_norm: Pipeline,
  gate: Pipeline,
  col_mean: Pipeline,
  conv: Pipeline,
  scale2: Pipeline,
  zero: Pipeline,
  rope: Pipeline,
}

/// `cohere.wgsl`.
struct Cohere {
  head_norm: Pipeline,
  qkv_norm_pack: Pipeline,
  swiglu_rows: Pipeline,
}

/// `gemma4.wgsl`.
struct Gemma4 {
  gelu_mul: Pipeline,
  ple: Pipeline,
  softcap: Pipeline,
  rms_add_scale: Pipeline,
  pack: Pipeline,
  attend: Pipeline,
}

/// `qwen35.wgsl`.
struct Qwen35 {
  conv_silu: Pipeline,
  gdn_prep: Pipeline,
  gdn_recur: Pipeline,
  norm_gated: Pipeline,
  attn_prep: Pipeline,
  attend_gated: Pipeline,
  combine_gated: Pipeline,
  copy_u32: Pipeline,
  conv_silu_b: Pipeline,
  gdn_recur_b: Pipeline,
  attn_prep_b: Pipeline,
  attend_gated_b: Pipeline,
  combine_gated_b: Pipeline,
  argmax_b_part: Pipeline,
  argmax_b_merge: Pipeline,
  inc_pos: Pipeline,
}

/// `gemma3.wgsl`.
struct Gemma3 {
  geglu: Pipeline,
  rms_add: Pipeline,
  scale: Pipeline,
  kv_pack: Pipeline,
  attend: Pipeline,
  combine: Pipeline,
}

/// `qwen3_batch.wgsl`.
struct Qwen3Batch {
  qkv_norm_pack_b: Pipeline,
  attend_b: Pipeline,
  combine_b: Pipeline,
  pack_q8_at: Pipeline,
  qkv_norm_pack_b_q8: Pipeline,
  attend_b_q8: Pipeline,
}

impl Portable {
  fn compile_f16_gemm(device: &wgpu::Device) -> Option<PortableGemm> {
    try_compile(device, || {
      let m = module(device, include_str!("gemm_f16.wgsl"));
      PortableGemm::F16 {
        rows64: ByWeight::new(|w| {
          w.f16_entry().map(|e| pipeline(device, &m, e, &[("ROWS", 64.0)]))
        }),
        rows32: ByWeight::new(|w| {
          w.f16_entry().map(|e| pipeline(device, &m, e, &[("ROWS", 32.0)]))
        }),
      }
    })
  }

  fn compile_f32_gemm(
    device: &wgpu::Device,
    tile: PortableTile,
  ) -> (wgpu::ShaderModule, PortableGemm) {
    let gemm_module = match tile {
      PortableTile::Cpu => {
        module(device, &shader::gemm_source(WtStaging::F16, Reduction::Portable, true))
      }
      PortableTile::Rows64 | PortableTile::Rows32 => {
        module(device, &shader::gemm_source(WtStaging::F16, Reduction::Portable, false))
      }
    };
    let pipes = match tile {
      PortableTile::Cpu => {
        ByWeight::new(|w| pipeline(device, &gemm_module, "gemm64", &[("WTYPE", w.wtype())]))
      }
      PortableTile::Rows64 | PortableTile::Rows32 => {
        let (tile_cols, rows) = tile.dims();
        ByWeight::new(|w| {
          // Q4_K stages half as many columns. One f16 quad per k-step is `cols * 8` entries.
          let cols = if w == GemmWeight::Q4_K { 64 } else { tile_cols };
          let constants = [
            ("WTYPE", w.wtype()),
            ("ROWS", f64::from(rows)),
            ("COLS", f64::from(cols)),
            ("WT", f64::from(cols * 8)),
          ];
          pipeline(device, &gemm_module, "gemm", &constants)
        })
      }
    };
    (gemm_module, PortableGemm::F32 { pipes, tile })
  }

  /// Dispatches the exponent-preserving GEMM (`wt` in F32) for weights that may exceed binary16.
  fn dispatch_wide<'a>(
    &'a self,
    device: &wgpu::Device,
    l: &Linear,
    m: usize,
    buffers: &'a [&'a Buffer; 5],
  ) -> (&'a Pipeline, &'a [&'a Buffer], [usize; 3]) {
    let ty = l.weight.kind();
    let tile = match &self.gemm {
      // `gemm_cpu.wgsl` already stages weights in F32 (`wt64: array<f32, 2112>`).
      PortableGemm::F32 { pipes, tile: PortableTile::Cpu } => {
        let (cols, rows) = PortableTile::Cpu.dims();
        return (
          pipes.get(ty),
          &buffers[..],
          [l.n.div_ceil(usize::from(cols)), m.div_ceil(usize::from(rows)), 1],
        );
      }
      PortableGemm::F32 { tile, .. } => *tile,
      PortableGemm::F16 { .. } => PortableTile::Rows64,
    };
    let (cols, rows) = tile.dims();
    let pipes = self.gemm_wide.get_or_init(|| {
      let m = module(device, &shader::gemm_source(WtStaging::F32, Reduction::Portable, false));
      ByWeight::new(|w| {
        pipeline(device, &m, "gemm", &[("WTYPE", w.wtype()), ("ROWS", f64::from(rows))])
      })
    });
    (
      pipes.get(ty),
      &buffers[..],
      [l.n.div_ceil(usize::from(cols)), m.div_ceil(usize::from(rows)), 1],
    )
  }

  fn new(device: &wgpu::Device, gemm_mode: PortableGemmMode) -> Self {
    let ops = module(device, &shader::ops_source(Reduction::Portable));
    let attention = module(device, include_str!("attention.wgsl"));
    let spatial = module(device, include_str!("spatial.wgsl"));
    let (gemm_module, gemm) = match gemm_mode {
      PortableGemmMode::F16 => match Self::compile_f16_gemm(device) {
        Some(gemm) => (None, gemm),
        None => {
          let (m, gemm) = Self::compile_f32_gemm(device, PortableTile::Rows64);
          (Some(m), gemm)
        }
      },
      PortableGemmMode::F32(tile) => {
        let (m, gemm) = Self::compile_f32_gemm(device, tile);
        (Some(m), gemm)
      }
    };
    Self {
      gemm,
      layer_norm: pipeline(device, &ops, "layer_norm", &[]),
      im2col: pipeline(device, &ops, "im2col", &[]),
      conv_glu: pipeline(device, &ops, "conv_glu", &[]),
      flash: pipeline(device, &attention, "flash", &[]),
      relative: pipeline(device, &attention, "relative", &[]),
      scores: pipeline(device, &attention, "scores", &[]),
      softmax: pipeline(device, &ops, "softmax", &[]),
      values: pipeline(device, &attention, "values", &[]),
      depthwise: pipeline(device, &spatial, "depthwise", &[]),
      first_depthwise: pipeline(device, &spatial, "first_depthwise", &[]),
      flatten: pipeline(device, &spatial, "flatten", &[]),
      rope: pipeline(device, &ops, "rotary", &[]),
      group_norm: pipeline(device, &ops, "group_norm", &[]),
      swiglu: pipeline(device, &ops, "swiglu", &[]),
      relu: pipeline(device, &ops, "relu", &[]),
      argmax: pipeline(device, &ops, "argmax", &[]),
      argmax_part: pipeline(device, &ops, "argmax_part", &[]),
      argmax_merge: pipeline(device, &ops, "argmax_merge", &[]),
      mark: pipeline(device, &ops, "mark", &[]),
      copy_cols: pipeline(device, &ops, "copy_cols", &[]),
      gemm_module,
      gemm_wide: OnceLock::new(),
      decoder: OnceLock::new(),
      zap: OnceLock::new(),
      cohere: OnceLock::new(),
      qwen35: OnceLock::new(),
      gemma3: OnceLock::new(),
      qwen3_batch: OnceLock::new(),
      gemma4: OnceLock::new(),
    }
  }
}

/// Compiled fast GEMM pipelines: 4F-row (`short`) and 8F-row (`tall`) tiles per weight type.
#[derive(Clone)]
struct FastGemm {
  size: MatrixSize,
  short: ByWeight<Pipeline>,
  tall: ByWeight<Pipeline>,
}

/// Compiled fast kernels (before their subgroup layout probes).
///
/// With F = 16 only the GEMM, flash attention, and relative attention (`relative_f16.wgsl` on
/// packed f16 tiles) compile: on an RTX 4060 the fast `LayerNorm` and `conv_glu` were slower.
#[derive(Clone)]
struct FastPipelines {
  gemm: FastGemm,
  layer_norm: Option<Pipeline>,
  conv_glu: Option<Pipeline>,
  attention: Option<Pipeline>,
  relative: Option<Pipeline>,
}

/// Cooperative-matrix tile edge length for fast kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MatrixSize {
  /// 8×8 cooperative matrices (Apple GPUs).
  M8,
  /// 16×16 cooperative matrices (NVIDIA and AMD RADV GPUs).
  M16,
}

impl MatrixSize {
  const fn dim(self) -> u16 {
    match self {
      Self::M8 => 8,
      Self::M16 => 16,
    }
  }

  const fn attention_tier(self) -> AttentionTier {
    match self {
      Self::M8 => AttentionTier::Matrix8,
      Self::M16 => AttentionTier::Matrix16,
    }
  }
}

/// Weight storage types compiled into `gemm_fast.wgsl`, matching `WTYPE` overrides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[allow(non_camel_case_types)]
enum GemmWeight {
  F32 = 0,
  F16 = 1,
  Q8_0 = 2,
  Q5_0 = 3,
  Q4_0 = 4,
  Q4_1 = 5,
  Q5_1 = 6,
  Q4_K = 7,
  Q6_K = 8,
  Q5_K = 9,
}

impl GemmWeight {
  const ALL: [Self; WEIGHT_TYPES] = [
    Self::F32,
    Self::F16,
    Self::Q8_0,
    Self::Q5_0,
    Self::Q4_0,
    Self::Q4_1,
    Self::Q5_1,
    Self::Q4_K,
    Self::Q6_K,
    Self::Q5_K,
  ];

  const fn wtype(self) -> f64 {
    self as u8 as f64
  }

  /// Entry point name in `gemm_f16.wgsl`; `None` for types it doesn't read.
  const fn f16_entry(self) -> Option<&'static str> {
    match self {
      Self::F32 => Some("gemm_w_f32"),
      Self::F16 => Some("gemm_w_f16"),
      Self::Q8_0 => Some("gemm_q8"),
      _ => None,
    }
  }

  /// Entry point name in `gemm_tensor.metal`.
  const fn tensor_entry(self) -> &'static str {
    match self {
      Self::F32 => "gemm_f32",
      Self::F16 => "gemm_f16",
      Self::Q8_0 => "gemm_q8",
      Self::Q5_0 => "gemm_q5",
      Self::Q4_0 => "gemm_q4",
      Self::Q4_1 => "gemm_q4_1",
      Self::Q5_1 => "gemm_q5_1",
      Self::Q4_K => "gemm_q4_k",
      Self::Q6_K => "gemm_q6_k",
      Self::Q5_K => "gemm_q5_k",
    }
  }
}

/// One entry per [`GemmWeight`], indexed by enum instead of raw ints.
#[derive(Clone)]
struct ByWeight<T>([T; WEIGHT_TYPES]);

impl<T> ByWeight<T> {
  fn new(f: impl FnMut(GemmWeight) -> T) -> Self {
    Self(GemmWeight::ALL.map(f))
  }

  const fn get(&self, w: GemmWeight) -> &T {
    &self.0[w as usize]
  }

  #[cfg(test)]
  const fn get_mut(&mut self, w: GemmWeight) -> &mut T {
    &mut self.0[w as usize]
  }

  fn each_ref(&self) -> [&T; WEIGHT_TYPES] {
    self.0.each_ref()
  }
}

/// PCI hardware vendor reported by `wgpu::AdapterInfo::vendor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Vendor {
  Amd,
  Nvidia,
  Intel,
  Llvmpipe,
  Other(u32),
}

impl From<u32> for Vendor {
  fn from(id: u32) -> Self {
    match id {
      0x1002 => Self::Amd,
      0x10de => Self::Nvidia,
      0x8086 => Self::Intel,
      0x10005 => Self::Llvmpipe,
      other => Self::Other(other),
    }
  }
}

impl Vendor {
  const fn id(self) -> u32 {
    match self {
      Self::Amd => 0x1002,
      Self::Nvidia => 0x10de,
      Self::Intel => 0x8086,
      Self::Llvmpipe => 0x10005,
      Self::Other(id) => id,
    }
  }
}

/// GPU driver implementation parsed from `wgpu::AdapterInfo` (separate from `wgpu::Backend` and
/// `Vendor`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Driver {
  Metal,
  Dx12,
  Radv,
  Nvidia,
  Nvk,
  AmdProprietary,
  Amd,
  Intel,
  Llvmpipe,
  MoltenVk,
  Other,
}

impl Driver {
  /// Maps Vulkan's `VkPhysicalDeviceDriverPropertiesKHR::driverName` (`wgpu::AdapterInfo::driver`)
  /// to a known driver.
  fn from_vulkan_name(name: &str) -> Option<Self> {
    match name {
      "radv" => Some(Self::Radv),
      "NVIDIA" => Some(Self::Nvidia),
      "NVK" => Some(Self::Nvk),
      "AMD proprietary driver" => Some(Self::AmdProprietary),
      "AMD open-source driver" => Some(Self::Amd),
      "Intel open-source Mesa driver" | "Intel Corporation" => Some(Self::Intel),
      "llvmpipe" => Some(Self::Llvmpipe),
      "MoltenVK" => Some(Self::MoltenVk),
      _ => None,
    }
  }
}

impl From<&wgpu::AdapterInfo> for Driver {
  fn from(info: &wgpu::AdapterInfo) -> Self {
    match info.backend {
      wgpu::Backend::Metal => Self::Metal,
      wgpu::Backend::Dx12 => Self::Dx12,
      wgpu::Backend::Vulkan => {
        Self::from_vulkan_name(&info.driver).unwrap_or_else(|| match Vendor::from(info.vendor) {
          Vendor::Llvmpipe => Self::Llvmpipe,
          Vendor::Nvidia => Self::Nvidia,
          Vendor::Amd => Self::AmdProprietary,
          Vendor::Intel => Self::Intel,
          Vendor::Other(_) => Self::Other,
        })
      }
      _ => Self::Other,
    }
  }
}

/// Whether the 16×16 Wave64 cooperative GEMM pairs two row tiles per workgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowTiling {
  Single,
  Paired,
}

/// 16×16 cooperative-matrix subgroup width and GEMM row tiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Matrix16 {
  /// 32-lane subgroups (NVIDIA Vulkan).
  Wave32,
  /// 64-lane subgroups (AMD RADV Vulkan).
  Wave64(RowTiling),
}

impl Matrix16 {
  const fn flash_f16_prelude(self) -> &'static str {
    match self {
      Self::Wave32 => {
        concat!("enable f16;\n", "enable wgpu_cooperative_matrix;\n", "const WG: u32 = 128u;\n")
      }
      Self::Wave64(_) => {
        concat!("enable f16;\n", "enable wgpu_cooperative_matrix;\n", "const WG: u32 = 256u;\n")
      }
    }
  }
}

/// Supported cooperative-matrix tile size and subgroup layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FastTier {
  /// 8×8 cooperative matrices on 32-lane subgroups (Apple GPUs).
  Matrix8,
  /// 16×16 cooperative matrices on 32- or 64-lane subgroups.
  Matrix16(Matrix16),
}

impl FastTier {
  const fn matrix_size(self) -> MatrixSize {
    match self {
      Self::Matrix8 => MatrixSize::M8,
      Self::Matrix16(_) => MatrixSize::M16,
    }
  }

  const fn wave(self) -> u16 {
    match self {
      Self::Matrix8 | Self::Matrix16(Matrix16::Wave32) => 32,
      Self::Matrix16(Matrix16::Wave64(_)) => 64,
    }
  }

  const fn gemm_prelude(self) -> &'static str {
    match self {
      Self::Matrix8 => concat!(
        "enable f16;\n",
        "enable wgpu_cooperative_matrix;\n",
        "const F: u32 = 8u;\n",
        "alias AM = coop_mat8x8<f16, A>;\n",
        "alias BM = coop_mat8x8<f16, B>;\n",
        "alias CM = coop_mat8x8<f32, C>;\n",
      ),
      Self::Matrix16(_) => concat!(
        "enable f16;\n",
        "enable wgpu_cooperative_matrix;\n",
        "const F: u32 = 16u;\n",
        "alias AM = coop_mat16x16<f16, A>;\n",
        "alias BM = coop_mat16x16<f16, B>;\n",
        "alias CM = coop_mat16x16<f32, C>;\n",
      ),
    }
  }

  const fn gemm_overrides(self) -> &'static [(&'static str, f64)] {
    match self {
      Self::Matrix8 | Self::Matrix16(Matrix16::Wave32) => &[],
      Self::Matrix16(Matrix16::Wave64(RowTiling::Single)) => &[("WG", 256.0), ("KS", 32.0)],
      Self::Matrix16(Matrix16::Wave64(RowTiling::Paired)) => {
        &[("WG", 256.0), ("KS", 32.0), ("PAIR_ROWS", 1.0)]
      }
    }
  }
}

/// Runs `build` inside wgpu's per-thread internal and validation error scopes; returns `None` if
/// any error fired.
fn try_compile<T>(device: &wgpu::Device, build: impl FnOnce() -> T) -> Option<T> {
  // Error scopes are per thread and pop in LIFO order.
  let scopes = [wgpu::ErrorFilter::Internal, wgpu::ErrorFilter::Validation]
    .map(|f| device.push_error_scope(f));
  let out = build();
  let errors = scopes.into_iter().rev().filter_map(|s| pollster::block_on(s.pop())).count();
  (errors == 0).then_some(out)
}

/// Compiles the fast kernels for `tier`; `None` if the core cooperative kernels fail.
fn compile_fast(device: &wgpu::Device, tier: FastTier) -> Option<FastPipelines> {
  let mut fast = try_compile(device, || {
    let size = tier.matrix_size();
    let f = size.dim();
    let packed_module =
      module(device, &shader::gemm_fast_source(tier.gemm_prelude(), FastStage::Packed));
    // Naga 30 lacks width-changing `bitcast<vec2<f16>>(u32)`, so F16 weights use a second typed
    // view (`wf16`) at @binding(3) instead of round-tripping through `unpack2x16float`. WGSL
    // forbids one entry point from statically referencing both bindings at the same slot, so
    // compile a separate module selecting `fast_stage_f16.wgsl` rather than duplicating `fn gemm`.
    let f16_module = module(device, &shader::gemm_fast_source(tier.gemm_prelude(), FastStage::F16));
    let compile_row = |rows: u16| {
      ByWeight::new(|ty| {
        let shader = match ty {
          GemmWeight::F16 => &f16_module,
          _ => &packed_module,
        };
        let mut constants = vec![("WTYPE", ty.wtype()), ("ROWS", f64::from(rows))];
        constants.extend_from_slice(tier.gemm_overrides());
        pipeline(device, shader, "gemm", &constants)
      })
    };
    let gemm = FastGemm { size, short: compile_row(4 * f), tall: compile_row(8 * f) };
    let (layer_norm, conv_glu, attention, relative) = match tier {
      FastTier::Matrix8 => {
        let ops = module(device, include_str!("ops_fast.wgsl"));
        let relative = module(device, include_str!("attention_fast.wgsl"));
        let flash = module(device, include_str!("flash.wgsl"));
        (
          Some(pipeline(device, &ops, "layer_norm", &[])),
          Some(pipeline(device, &ops, "conv_glu", &[])),
          Some(pipeline(device, &flash, "flash", &[])),
          Some(pipeline(device, &relative, "attention", &[])),
        )
      }
      FastTier::Matrix16(m16) => {
        let source = format!("{}{}", m16.flash_f16_prelude(), include_str!("flash_f16.wgsl"));
        let flash = module(device, &source);
        (None, None, Some(pipeline(device, &flash, "flash", &[])), None)
      }
    };
    FastPipelines { gemm, layer_norm, conv_glu, attention, relative }
  })?;
  if matches!(tier, FastTier::Matrix16(_)) {
    // Isolated error scope so a `relative_f16` failure never disables `gemm_fast` / `flash_f16`.
    fast.relative = compile_pipeline(device, include_str!("relative_f16.wgsl"), "relative");
  }
  Some(fast)
}

/// Compiles a single WGSL entry point inside error scopes; `None` if validation or compilation
/// fails.
fn compile_pipeline(device: &wgpu::Device, source: &str, entry: &str) -> Option<Pipeline> {
  try_compile(device, || {
    let shader = module(device, source);
    pipeline(device, &shader, entry, &[])
  })
}

/// Kernels for one decoder token: `gemv` and `embed` per weight type, `attend`, `combine`, `pack`
/// and, with the fast tier, a LayerNorm of one row. With the fast tier their reductions are
/// subgroup.wgsl's.
struct Decoder {
  layer_norm: Option<Pipeline>,
  gemvs: GemvCache,
  attend: Pipeline,
  combine: Pipeline,
  flash_causal: Option<Pipeline>,
  pack: Pipeline,
}

/// Which fast attention kernel family a probed pipeline belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AttentionTier {
  /// Non-cooperative subgroup fast attention (`flash_sg.wgsl` / `relative_f16.wgsl`).
  Subgroup,
  /// 8×8 cooperative matrices (Apple: `flash.wgsl` / `attention_fast.wgsl`).
  Matrix8,
  /// 16×16 cooperative matrices (NVIDIA / RADV Wave64: `flash_f16.wgsl` / `relative_f16.wgsl`).
  Matrix16,
}

impl AttentionTier {
  /// Whether this tier supports `head_dim` for standard (`relative == false`) or relative
  /// attention.
  const fn supports(self, head_dim: usize, relative: bool) -> bool {
    match (self, relative) {
      // Apple's kernel takes wider heads in blocks of 64 v columns.
      (Self::Matrix8, false) => {
        head_dim >= 32
          && (head_dim.is_multiple_of(32) || (head_dim <= 64 && head_dim.is_multiple_of(4)))
      }
      (Self::Matrix8, true) => head_dim >= 8 && head_dim <= 128 && head_dim.is_multiple_of(8),
      (Self::Matrix16 | Self::Subgroup, false) => {
        head_dim >= 4 && head_dim <= 64 && head_dim.is_multiple_of(4)
      }
      (Self::Matrix16 | Self::Subgroup, true) => {
        head_dim >= 4 && head_dim <= 128 && head_dim.is_multiple_of(4)
      }
    }
  }

  /// Queries processed per workgroup by this tier's fast kernel.
  const fn queries(self, relative: bool) -> usize {
    match (self, relative) {
      (Self::Subgroup, _) | (Self::Matrix16, true) => 32,
      (Self::Matrix8 | Self::Matrix16, false) => 64,
      (Self::Matrix8, true) => 16,
    }
  }

  /// Whether this tier packs K/V tiles in f16 (wider tolerance in unit tests).
  #[cfg(test)]
  const fn packs_f16(self) -> bool {
    match self {
      Self::Matrix8 => false,
      Self::Matrix16 | Self::Subgroup => true,
    }
  }
}

/// Dispatch shape for one subgroup-layout probe inside [`Gpu::run_probes`].
struct ProbeSpec<'a> {
  pipeline: Option<&'a Pipeline>,
  bindings: usize,
  output: usize,
  params: usize,
}

impl<'a> ProbeSpec<'a> {
  const fn gemm(pipeline: &'a Pipeline) -> Self {
    Self { pipeline: Some(pipeline), bindings: 5, output: 2, params: 6 }
  }

  const fn layer_norm(pipeline: Option<&'a Pipeline>) -> Self {
    Self { pipeline, bindings: 6, output: 3, params: 4 }
  }

  const fn conv_glu(pipeline: Option<&'a Pipeline>) -> Self {
    Self { pipeline, bindings: 6, output: 5, params: 6 }
  }

  const fn flash(pipeline: Option<&'a Pipeline>) -> Self {
    Self { pipeline, bindings: 3, output: 2, params: 7 }
  }

  const fn relative(pipeline: Option<&'a Pipeline>) -> Self {
    Self { pipeline, bindings: 4, output: 3, params: 8 }
  }
}

#[derive(Default)]
struct Fast {
  /// Kept fast GEMM pipelines paired with their cooperative-matrix tile size.
  gemm: Option<FastGemm>,
  layer_norm: Option<Pipeline>,
  conv_glu: Option<Pipeline>,
  /// Flash attention paired with its tier: `flash.wgsl` (`Matrix8`, `head_dim` 32..=64 or multiple
  /// of 32), `flash_f16.wgsl` (`Matrix16`, `head_dim` ≤ 64), or `flash_sg.wgsl` (`Subgroup`,
  /// `head_dim` ≤ 64), all in steps of 4.
  attention: Option<(AttentionTier, Pipeline)>,
  /// Flash attention with relative positions paired with its tier: `attention_fast.wgsl`
  /// (`Matrix8`, `head_dim` 8..=128 in steps of 8) or `relative_f16.wgsl` (`Matrix16`/`Subgroup`,
  /// `head_dim` ≤ 128 in steps of 4).
  relative: Option<(AttentionTier, Pipeline)>,
  /// The GEMM on the Metal 4 tensor API, in place of the 8×8 one at any size.
  tensor: Option<TensorGemm>,
  /// `gemm_simd.metal` per weight type, in place of the 8×8 one on Apple GPUs without the tensor
  /// API.
  simd: Option<ByWeight<Pipeline>>,
}

/// `gemm_tensor.metal`: `cast` and per weight type the GEMM.
struct TensorGemm {
  cast: Pipeline,
  gemm: ByWeight<Pipeline>,
}

/// Uploaded weights of a [`Linear`] layer, pairing packed data with its required block scales.
enum LinearWeight {
  F32(Buffer),
  F16(Buffer),
  Q8_0 {
    data: Buffer,
    scales: Buffer,
  },
  /// A packed quantized type: its GEMM pipeline, weight data and block scales.
  Quant {
    kind: GemmWeight,
    data: Buffer,
    scales: Buffer,
  },
}

impl LinearWeight {
  const fn kind(&self) -> GemmWeight {
    match self {
      Self::F32(_) => GemmWeight::F32,
      Self::F16(_) => GemmWeight::F16,
      Self::Q8_0 { .. } => GemmWeight::Q8_0,
      Self::Quant { kind, .. } => *kind,
    }
  }

  const fn buffer(&self) -> &Buffer {
    match self {
      Self::F32(b) | Self::F16(b) | Self::Q8_0 { data: b, .. } | Self::Quant { data: b, .. } => b,
    }
  }

  const fn scales(&self) -> Option<&Buffer> {
    match self {
      Self::Q8_0 { scales, .. } | Self::Quant { scales, .. } => Some(scales),
      Self::F32(_) | Self::F16(_) => None,
    }
  }
}

/// A linear layer `y = x·Wᵀ + b` with `W` row-major `[n][k]`, kept in its GGUF type. Q8_0 is
/// int8 data (4 per u32) plus one f16 scale per 32 weights. Q5_0 and Q5_1 are 5-bit codes in
/// weight order, 24 bytes per 32. Q4_0 and Q4_1 are nibbles in weight order, 16 bytes per 32.
/// Q4_K is nibbles in weight order, 128 bytes per 256, plus eight f32 pairs per block
/// (`d·scale`, `dmin·min`, 64 bytes). Q6_K is i8 codes in weight order, already minus
/// 32, 256 bytes per 256, plus an f16 superblock scale and sixteen i8 scales (20 bytes). Q5_K is
/// codes 0..31 in weight order, 256 bytes per 256, plus the 20-byte record of a superblock scale
/// and minimum with eight decoded scales and minimums.
/// The file's 5-bit codes are expanded at upload.
/// Q8_0, Q5_0 and Q4_0 share one f16 scale per block. Q4_1 and Q5_1 store an f16 minimum beside it.
pub struct Linear {
  /// Rows of `W`, padded to a multiple of 64 for the tile reads.
  n: usize,
  /// Output columns: the rows of `W` when a multiple of 32, else `n`.
  cols: usize,
  /// GEMM inner size: the stored row rounded up to a multiple of 32.
  k: usize,
  /// Stored Q4 or Q5 row width when it is shorter than `k`. 0 when the stored row is already
  /// `k` wide.
  src_k: usize,
  /// Outputs written a second time after the `cols` others, with their own bias.
  dual: usize,
  /// Whether every weight in `W` is guaranteed finite within binary16 range (`|w| <= 65504`).
  fits_f16: bool,
  weight: LinearWeight,
  bias: Buffer,
}

impl Linear {
  /// Output columns: the rows of `W` (padded to a multiple of 64 unless a multiple of 32), and
  /// the dual outputs.
  pub fn width(&self) -> usize {
    self.cols + self.dual
  }
}

/// One or more consecutive same-type [`Linear`] projections stacked into a single output width.
/// Single-type models store one `Linear` (zero extra dispatch or scratch); mixed-type `Q4_K_M`
/// models keep each tensor in its original GGUF quantization without re-quantizing or inflating.
pub(crate) struct StackedLinear {
  /// `(part, dst_col_offset, dst_cols)` for each contiguous same-type run.
  parts: Vec<(Linear, usize, usize)>,
  total: usize,
  /// Largest `part.width()` when `parts.len() > 1`, else `0`.
  scratch_width: usize,
}

impl StackedLinear {
  /// Output width of the stacked projection (equals `parts[0].0.width()` when unsplit).
  pub(crate) fn width(&self) -> usize {
    if self.parts.len() == 1 { self.parts[0].0.width() } else { self.total }
  }

  /// Required scratch width per row when split (`0` when unsplit).
  pub(crate) fn scratch_width(&self) -> usize {
    self.scratch_width
  }
}

/// Per-channel weights and biases: a LayerNorm's gain and bias, a per-channel affine `x·w + b`, or
/// a depthwise conv's taps and bias.
pub struct Channels {
  w: Buffer,
  b: Buffer,
}

/// The norm after the Conformer conv module's depthwise conv.
#[derive(Clone, Copy, PartialEq)]
pub enum ConvNorm {
  LayerNorm,
  /// `x·g + b`: BatchNorm folded at load.
  Affine,
}

#[derive(Clone, Copy)]
pub enum Epilogue {
  Bias,
  Silu,
  Relu,
  /// `c += alpha · (a·Wᵀ + b)`
  Residual(f32),
  Gelu,
  /// `c += GELU(a·Wᵀ + b)`
  GeluResidual,
  Tanh,
  /// GigaAM Zapformer's SwishR: `silu(0.6832·v − 0.3160) − 0.01290·v + 0.1332`.
  SwishR,
  /// GigaAM Zapformer's SwishL (its ConvNeXt block): `silu(0.6395·v − 2.0870) − 0.02101·v +
  /// 0.2303`.
  SwishL,
}

impl Epilogue {
  /// The kernels' mode and alpha.
  fn params(self) -> [u32; 2] {
    match self {
      Epilogue::Bias => [0, 0],
      Epilogue::Silu => [1, 0],
      Epilogue::Relu => [2, 0],
      Epilogue::Residual(alpha) => [3, alpha.to_bits()],
      Epilogue::Gelu => [4, 0],
      Epilogue::GeluResidual => [5, 0],
      Epilogue::Tanh => [6, 0],
      Epilogue::SwishR => [7, 0],
      Epilogue::SwishL => [8, 0],
    }
  }
}

impl Gpu {
  /// The device on the adapter at `index` of [`devices`] (by default the one `adapter()` picks),
  /// with the fast kernels that pass their probes, or only the portable ones.
  pub fn new(fast: bool, index: Option<usize>) -> Result<Self> {
    let value = std::env::var_os("WAVO_KERNELS").filter(|_| fast);
    let forced = Forced::parse(value.as_ref().map(|v| v.to_string_lossy()).as_deref())?;
    let adapter = adapter_at(index)?;
    let adapter_info = adapter.get_info();
    let facts = AdapterFacts::from_adapter(&adapter, &adapter_info);
    if let Some(forced) = forced {
      forced.check(&facts, &adapter_info.name)?;
    }
    let plan = KernelPlan::choose(fast, forced, &facts);
    let gpu = Self::from_plan(adapter, adapter_info, &facts, plan)?;
    if let Some(forced) = forced.filter(|f| !f.kept(&gpu.fast)) {
      return Err(Error::Gpu(format!("WAVO_KERNELS: {forced:?} failed a probe")));
    }
    Ok(gpu)
  }

  fn from_plan(
    adapter: wgpu::Adapter,
    adapter_info: wgpu::AdapterInfo,
    facts: &AdapterFacts,
    plan: KernelPlan,
  ) -> Result<Self> {
    let info = Device::new(&adapter_info, Kernels::Portable);
    let mappable = facts.mappable();
    let mut features = plan.required_features();
    if mappable {
      features |= wgpu::Features::MAPPABLE_PRIMARY_BUFFERS;
    }
    let simd = matches!(plan, KernelPlan::Matrix8 { tensor: false })
      && facts.features.contains(wgpu::Features::PASSTHROUGH_SHADERS);
    if simd {
      features |= wgpu::Features::PASSTHROUGH_SHADERS;
    }
    let supported = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
      required_features: features,
      required_limits: wgpu::Limits {
        max_immediate_size: 32,
        max_buffer_size: supported.max_buffer_size,
        max_storage_buffer_binding_size: supported.max_storage_buffer_binding_size,
        max_compute_workgroup_storage_size: supported.max_compute_workgroup_storage_size,
        ..Default::default()
      },
      // SAFETY: cooperative matrices are only used by the bundled kernels, after a probe.
      experimental_features: if plan.fast_tier().is_some() {
        unsafe { wgpu::ExperimentalFeatures::enabled() }
      } else {
        wgpu::ExperimentalFeatures::disabled()
      },
      // Vulkan suballocates from smaller blocks (8–64 MiB, not 128–256): ~200 MiB less for
      // GigaAM on an Intel iGPU at the same speed. Metal ignores it.
      memory_hints: wgpu::MemoryHints::MemoryUsage,
      ..Default::default()
    }))?;
    let failure = Arc::new(Mutex::new(None));
    let f = failure.clone();
    device.on_uncaptured_error(Arc::new(move |e| fail(&f, e.to_string())));
    let f = failure.clone();
    device.set_device_lost_callback(move |_, message| fail(&f, format!("device lost: {message}")));

    // The fast kernels compile on a second thread meanwhile.
    let (kernels, compiled) = std::thread::scope(|s| {
      let compiled = s.spawn(|| match plan {
        KernelPlan::Portable(_) | KernelPlan::NonCoop { subgroup_attention: false, .. } => {
          CompiledFast::None
        }
        KernelPlan::NonCoop { subgroup_attention: true, .. } => CompiledFast::Subgroup {
          relative: compile_pipeline(&device, include_str!("relative_f16.wgsl"), "relative"),
          flash: compile_pipeline(&device, include_str!("flash_sg.wgsl"), "flash"),
        },
        KernelPlan::Matrix8 { tensor } => CompiledFast::Coop {
          tier: FastTier::Matrix8,
          fast: compile_fast(&device, FastTier::Matrix8).map(Box::new),
          tensor: tensor.then(|| compile_tensor(&device)).flatten(),
          simd: simd
            .then(|| compile_msl(&device, include_str!("gemm_simd.metal"), false))
            .flatten()
            .map(|(_, gemm)| gemm),
        },
        KernelPlan::Matrix16(m16) => CompiledFast::Coop {
          tier: FastTier::Matrix16(m16),
          fast: compile_fast(&device, FastTier::Matrix16(m16)).map(Box::new),
          tensor: None,
          simd: None,
        },
      });
      (Portable::new(&device, plan.portable_gemm_mode()), compiled.join().unwrap())
    });
    let weights = wgpu::BufferUsages::STORAGE
      | if mappable { wgpu::BufferUsages::MAP_WRITE } else { wgpu::BufferUsages::COPY_DST };
    let buffer = |size, usage| {
      device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage,
        mapped_at_creation: false,
      })
    };
    let spare = buffer(4, wgpu::BufferUsages::STORAGE);
    let marks = buffer(MARKS * 4, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let marks_read = buffer(MARKS * 4, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let argmax_part = buffer(64 * 2 * 4, wgpu::BufferUsages::STORAGE);
    let vram_bytes = detect_vram_bytes(&adapter.get_info());
    let mut gpu = Self {
      info,
      device,
      queue,
      weights,
      kernels,
      fast: Fast::default(),
      spare,
      argmax_part,
      marks,
      marks_read,
      calls: AtomicU32::new(0),
      pending: AtomicU64::new(0),
      busy: Mutex::new(()),
      failure,
      halves: Mutex::new(None),
      subgroups: facts.subgroups,
      vram_bytes,
      #[cfg(all(test, feature = "hub"))]
      packed: armed_weights(),
    };
    match compiled {
      CompiledFast::None | CompiledFast::Subgroup { .. } => {
        let (relative, flash) = match compiled {
          CompiledFast::Subgroup { relative, flash } => (relative, flash),
          _ => (None, None),
        };
        let has_f16 = matches!(gpu.kernels.gemm, PortableGemm::F16 { .. });
        if has_f16 || relative.is_some() || flash.is_some() {
          let (f16_ok, rel, fl) = gpu.probe_non_coop(relative, flash);
          if has_f16 && !f16_ok {
            let (m, g) = Portable::compile_f32_gemm(&gpu.device, PortableTile::Rows64);
            gpu.kernels.gemm_module = Some(m);
            gpu.kernels.gemm = g;
          }
          gpu.fast.relative = rel.map(|k| (AttentionTier::Subgroup, k));
          gpu.fast.attention = fl.map(|k| (AttentionTier::Subgroup, k));
        }
      }
      CompiledFast::Coop { tier, fast, tensor, simd } => {
        if let Some(fast) = fast {
          gpu.fast = gpu.probe(tier, *fast);
        }
        gpu.fast.tensor = tensor;
        if gpu.fast.tensor.is_some() && !gpu.probe_msl() {
          gpu.fast.tensor = None;
        }
        gpu.fast.simd = simd;
        if gpu.fast.simd.is_some() && !gpu.probe_msl() {
          gpu.fast.simd = None;
        }
      }
    }

    // The tensor GEMM runs even when the 8×8 one failed its probe.
    gpu.info.kernels = match gpu.fast.gemm.as_ref().map(|g| g.size) {
      _ if gpu.fast.tensor.is_some() => Kernels::Tensor,
      Some(MatrixSize::M8) => Kernels::Matrix8,
      Some(MatrixSize::M16) => Kernels::Matrix16,
      None => Kernels::Portable,
    };
    Ok(gpu)
  }

  /// The adapter this runs on.
  pub fn info(&self) -> &Device {
    &self.info
  }

  /// Dedicated VRAM in bytes when reported by the OS for this adapter.
  pub(crate) fn vram_bytes(&self) -> Option<u64> {
    self.vram_bytes
  }

  /// Dispatches each present probe in one submission with zeroed params and reads back
  /// `[subgroup_size, num_subgroups]` per entry. Returns `None` on a device or readback error.
  fn run_probes_raw(&self, probes: &[ProbeSpec<'_>]) -> Option<Vec<[f32; 2]>> {
    let read = self.readback(2 * probes.len());
    let mut groups = Vec::new();
    let mut p = Pass::new(self, &mut groups, 0);
    let outs: Vec<Buffer> = probes
      .iter()
      .map(|spec| {
        let mut buffers: Vec<Buffer> = (0..spec.bindings).map(|_| self.buffer(16)).collect();
        if let Some(k) = spec.pipeline {
          p.run(k, &buffers.iter().collect::<Vec<_>>(), &[0; 8][..spec.params], [1, 1, 1]);
        }
        buffers.swap_remove(spec.output)
      })
      .collect();
    let Pass { mut encoder, pass, .. } = p;
    drop(pass);
    for (i, out) in outs.iter().enumerate() {
      encoder.copy_buffer_to_buffer(out, 0, &read, 8 * i as u64, 8);
    }
    self.queue.submit([encoder.finish()]);
    let (tx, rx) = mpsc::channel();
    read.slice(..).map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    let mapped = self.device.poll(wgpu::PollType::wait_indefinitely()).is_ok()
      && rx.recv().unwrap().is_ok()
      && self.failure.lock().unwrap_or_else(PoisonError::into_inner).take().is_none();
    let range = mapped.then(|| read.slice(..).get_mapped_range().ok()).flatten()?;
    Some(bytemuck::cast_slice::<u8, [f32; 2]>(&range).to_vec())
  }

  /// Whether a 128-thread subgroup attention probe reported a row-aligned layout of >= 8 lanes.
  fn subgroup_aligned(got: [f32; 2]) -> bool {
    const VALID_LAYOUTS: [[f32; 2]; 5] =
      [[8.0, 16.0], [16.0, 8.0], [32.0, 4.0], [64.0, 2.0], [128.0, 1.0]];
    VALID_LAYOUTS.contains(&got)
  }

  /// Keeps `gemm_f16.wgsl`, `relative_f16.wgsl`, and `flash_sg.wgsl` on a non-cooperative adapter
  /// in one submission: the attention probes check for a row-aligned >= 8-lane subgroup layout,
  /// and the `gemm_f16` probe checks that binary16 activation overflow (`>= 65520`) yields `±inf`
  /// and triggers the exact fallback (`65520 → 65536`, and `inf * 0 + 1 * 2 = 2`).
  fn probe_non_coop(
    &self,
    relative: Option<Pipeline>,
    flash: Option<Pipeline>,
  ) -> (bool, Option<Pipeline>, Option<Pipeline>) {
    let f16_pipe = match &self.kernels.gemm {
      PortableGemm::F16 { rows32, .. } => rows32.get(GemmWeight::F16).as_ref(),
      PortableGemm::F32 { .. } => None,
    };
    let read = self.readback(6);
    let mut groups = Vec::new();
    let mut p = Pass::new(self, &mut groups, 0);
    let mut run_zero = |spec: ProbeSpec<'_>| -> Buffer {
      let mut buffers: Vec<Buffer> = (0..spec.bindings).map(|_| self.buffer(16)).collect();
      if let Some(k) = spec.pipeline {
        p.run(k, &buffers.iter().collect::<Vec<_>>(), &[0; 8][..spec.params], [1, 1, 1]);
      }
      buffers.swap_remove(spec.output)
    };
    let rel_out = run_zero(ProbeSpec::relative(relative.as_ref()));
    let fl_out = run_zero(ProbeSpec::flash(flash.as_ref()));
    let f16_out = if let Some(pipe) = f16_pipe {
      // 1 × 64 × 32 probe: a = [65520, 1, 0..], W col 0 = [1, 0..], W col 1 = [0, 2, 0..].
      let mut a_data = [0.0f32; 32];
      a_data[0] = 65520.0;
      a_data[1] = 1.0;
      let mut w_data = vec![0.0f32; 64 * 16];
      // F16 pairs packed into f32 bits: 1.0 = 0x3c00, 2.0 = 0x4000.
      w_data[0] = f32::from_bits(0x3c00);
      w_data[16] = f32::from_bits(0x4000 << 16);
      let (Ok(a), Ok(w)) = (self.upload(&a_data), self.upload(&w_data)) else {
        return (false, None, None);
      };
      let bias = self.buffer(64);
      let c = self.buffer(64);
      p.run(pipe, &[&a, &bias, &c, &w], &[1, 64, 32, 0, 0, 0], [1, 1, 1]);
      Some(c)
    } else {
      None
    };
    let Pass { mut encoder, pass, .. } = p;
    drop(pass);
    encoder.copy_buffer_to_buffer(&rel_out, 0, &read, 0, 8);
    encoder.copy_buffer_to_buffer(&fl_out, 0, &read, 8, 8);
    if let Some(c) = &f16_out {
      encoder.copy_buffer_to_buffer(c, 0, &read, 16, 8);
    }
    self.queue.submit([encoder.finish()]);
    let (tx, rx) = mpsc::channel();
    read.slice(..).map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    let mapped = self.device.poll(wgpu::PollType::wait_indefinitely()).is_ok()
      && rx.recv().unwrap().is_ok()
      && self.failure.lock().unwrap_or_else(PoisonError::into_inner).take().is_none();
    let Some(range) = mapped.then(|| read.slice(..).get_mapped_range().ok()).flatten() else {
      return (false, None, None);
    };
    let [rel, fl, f16] = *bytemuck::cast_slice::<u8, [f32; 2]>(&range) else {
      return (false, None, None);
    };
    (
      f16_pipe.is_some() && f16 == [65536.0, 2.0],
      relative.filter(|_| Self::subgroup_aligned(rel)),
      flash.filter(|_| Self::subgroup_aligned(fl)),
    )
  }

  /// Whether the Metal GEMM in use (tensor or simdgroup) computes a small product right, over
  /// tiles of rows the last of them partial: c[r][j] = j % 32 + r % 32, with a[r][x] = x + r % 32
  /// and W[j][x] = 1 where x = j % 32, else 0.
  fn probe_msl(&self) -> bool {
    let (m, k, n) = (130, 32, 64);
    let a: Vec<f32> = (0..m * k).map(|i| (i % k + i / k % 32) as f32).collect();
    // W as F16 pairs: 1.0 is 0x3c00.
    let one = |j: usize, x: usize| if x == j % 32 { 0x3c00 } else { 0 };
    let w: Vec<f32> = (0..n * k / 2)
      .map(|i| (i / 16, i % 16 * 2))
      .map(|(j, x)| f32::from_bits(one(j, x) | one(j, x + 1) << 16))
      .collect();
    let (Ok(a), Ok(weight), Ok(bias)) = (self.upload(&a), self.upload(&w), self.upload(&[0.0; 64]))
    else {
      return false;
    };
    let l = Linear {
      n,
      cols: n,
      k,
      src_k: 0,
      dual: 0,
      fits_f16: true,
      weight: LinearWeight::F16(weight),
      bias,
    };
    let (c, read) = (self.buffer(m * n), self.readback(m * n));
    let got =
      self.run(&mut Vec::new(), &c, &read, m * n, |p| p.gemm(&a, &l, &c, m, Epilogue::Bias));
    let want = (0..m * n).map(|i| (i % n % 32 + i / n % 32) as f32);
    got.is_ok_and(|got| got.into_iter().eq(want))
  }

  /// A buffer of at least `len` f16s for the tensor GEMM's input.
  fn halves(&self, len: usize) -> Buffer {
    let mut halves = self.halves.lock().unwrap_or_else(PoisonError::into_inner);
    if halves.as_ref().is_none_or(|h| h.size() < 2 * len as u64) {
      *halves = Some(self.buffer(len.div_ceil(2)));
    }
    halves.clone().unwrap()
  }

  /// Keeps each fast kernel whose probe reports its subgroup layout. With all params zero a
  /// kernel sees an empty problem and writes its layout, `subgroups` of `tier.wave()` lanes, to
  /// its output. The probes run in one submission; a device error turns them all off.
  fn probe(&self, tier: FastTier, compiled: FastPipelines) -> Fast {
    let wave = f32::from(tier.wave());
    let FastPipelines { gemm, layer_norm, conv_glu, attention, relative } = compiled;
    let mut specs: Vec<ProbeSpec<'_>> =
      gemm.short.each_ref().iter().map(|p| ProbeSpec::gemm(p)).collect();
    specs.extend(gemm.tall.each_ref().iter().map(|p| ProbeSpec::gemm(p)));
    specs.extend([
      ProbeSpec::layer_norm(layer_norm.as_ref()),
      ProbeSpec::conv_glu(conv_glu.as_ref()),
      ProbeSpec::flash(attention.as_ref()),
      ProbeSpec::relative(relative.as_ref()),
    ]);
    let Some(got) = self.run_probes_raw(&specs) else {
      return Fast::default();
    };
    drop(specs);
    let types = GemmWeight::ALL.len();
    let (short, rest) = got.split_at(types);
    let (tall, rest) = rest.split_at(types);
    let [ln, cg, attn, rel] = [rest[0], rest[1], rest[2], rest[3]];
    let ok = |got, subgroups| got == [wave, subgroups];
    let gemm = short.iter().chain(tall).all(|&g| ok(g, 4.0)).then_some(gemm);
    let rel_ok = match tier {
      FastTier::Matrix8 => ok(rel, 1.0),
      FastTier::Matrix16(_) => Self::subgroup_aligned(rel),
    };
    let attn_tier = tier.matrix_size().attention_tier();
    Fast {
      gemm,
      layer_norm: layer_norm.filter(|_| ok(ln, 4.0)),
      conv_glu: conv_glu.filter(|_| ok(cg, 4.0)),
      attention: attention.filter(|_| ok(attn, 4.0)).map(|k| (attn_tier, k)),
      relative: relative.filter(|_| rel_ok).map(|k| (attn_tier, k)),
      tensor: None,
      simd: None,
    }
  }

  /// An uninitialized storage buffer of `len` f32s.
  pub fn buffer(&self, len: usize) -> Buffer {
    self.device.create_buffer(&wgpu::BufferDescriptor {
      label: None,
      size: (len.max(1) * 4) as u64,
      usage: wgpu::BufferUsages::STORAGE
        | wgpu::BufferUsages::COPY_SRC
        | wgpu::BufferUsages::COPY_DST,
      mapped_at_creation: false,
    })
  }

  /// A buffer the CPU reads results back from.
  pub fn readback(&self, len: usize) -> Buffer {
    self.device.create_buffer(&wgpu::BufferDescriptor {
      label: None,
      size: (len.max(1) * 4) as u64,
      usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
      mapped_at_creation: false,
    })
  }

  /// A weight buffer of `size` bytes whose first `len` the caller writes through `Fill::slice`,
  /// then hands to `filled`; the rest stays zero.
  fn fill(&self, size: usize, len: usize) -> Result<Fill> {
    let staged = !self.weights.contains(wgpu::BufferUsages::MAP_WRITE);
    let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
      label: None,
      size: size.max(4).next_multiple_of(4) as u64,
      usage: self.weights,
      mapped_at_creation: !staged,
    });
    if !staged {
      let view = View::Mapped(buffer.get_mapped_range_mut(..)?);
      return Ok(Fill { buffer, view });
    }
    // A copy is 4-byte aligned: the bytes past `len` up to that are zeros.
    let aligned = len.max(1).next_multiple_of(4);
    let size = wgpu::BufferSize::new(aligned as u64).unwrap();
    let mut view = (self.queue.write_buffer_with(&buffer, 0, size))
      .ok_or_else(|| Error::Gpu(format!("staging {aligned} bytes for a weight buffer failed")))?;
    view.slice(len..).copy_from_slice(&[0; 3][..aligned - len]);
    Ok(Fill { buffer, view: View::Staged(view) })
  }

  /// The buffer of a `fill` once written. Without unified memory wgpu copies the staging buffer
  /// into it with the next submission, so every 16 MB of them are submitted right away: the
  /// copies run while the rest of the model loads, and at most the last 16 MB in the first call.
  fn filled(&self, f: Fill) -> Buffer {
    let Fill { buffer, view } = f;
    match view {
      View::Mapped(view) => {
        drop(view);
        buffer.unmap();
      }
      View::Staged(view) => {
        let len = view.len() as u64;
        drop(view);
        if self.pending.fetch_add(len, Ordering::Relaxed) + len >= 16 << 20 {
          self.pending.store(0, Ordering::Relaxed);
          self.queue.submit([]);
        }
      }
    }
    buffer
  }

  pub fn upload(&self, data: &[f32]) -> Result<Buffer> {
    let bytes: &[u8] = bytemuck::cast_slice(data);
    let mut f = self.fill(bytes.len(), bytes.len())?;
    f.slice(0..bytes.len()).copy_from_slice(bytes);
    Ok(self.filled(f))
  }

  pub fn write(&self, buffer: &Buffer, data: &[f32]) {
    self.queue.write_buffer(buffer, 0, bytemuck::cast_slice(data));
  }

  /// Uploads weights `[.., n_i]` of one type and inner size, stacked along n, with the bias of
  /// the stacked rows, or zeros when `bias` is empty. The GEMM computes 64 outputs at a time, so
  /// the rows are padded with zeros to a multiple of 64. Outputs past the rows are not written
  /// when the rows are a multiple of 32 (d 288), else they are `epilogue(0)` up to the padding. A
  /// bias with `dual` more values has the first `dual` outputs written again after the others
  /// with those biases (one q with two position biases).
  pub fn linear(&self, weights: &[Tensor], bias: &[f32]) -> Result<Linear> {
    self.upload_linear(weights, bias, false)
  }

  /// Uploads biasless `[k, rows_i]` weights, grouping consecutive tensors of the same GGUF type
  /// so mixed-type `Q4_K_M` projections stay packed in their original types.
  pub(crate) fn linear_grouped(&self, weights: &[Tensor]) -> Result<StackedLinear> {
    if weights.is_empty() {
      bail!("linear_grouped needs at least one tensor");
    }
    let k = weights[0].len() / weights[0].dims.last().unwrap();
    let mut parts = Vec::new();
    let mut col = 0usize;
    let mut i = 0usize;
    while i < weights.len() {
      let ty = weights[i].ty;
      let mut j = i + 1;
      while j < weights.len() && weights[j].ty == ty {
        j += 1;
      }
      let run = &weights[i..j];
      let run_rows: usize = run.iter().map(|t| *t.dims.last().unwrap()).sum();
      if run.iter().any(|t| t.len() / t.dims.last().unwrap() != k) {
        bail!("stacked weights differ in shape");
      }
      let lin = self.upload_linear(run, &[], false)?;
      parts.push((lin, col, run_rows));
      col += run_rows;
      i = j;
    }
    let scratch_width =
      if parts.len() == 1 { 0 } else { parts.iter().map(|(l, _, _)| l.width()).max().unwrap_or(0) };
    Ok(StackedLinear { parts, total: col, scratch_width })
  }

  /// Uploads two biasless `[k, rows]` weights row-interleaved as `[a_0, b_0, a_1, b_1, ...]` so a
  /// fused SwiGLU matvec reads each paired `up`/`gate` row contiguously.
  pub fn linear_interleaved(&self, a: &Tensor, b: &Tensor) -> Result<Linear> {
    let k = a.len() / a.dims.last().unwrap();
    let half_rows = *a.dims.last().unwrap();
    let k_b = b.len() / b.dims.last().unwrap();
    if a.ty != b.ty || k != k_b || *b.dims.last().unwrap() != half_rows {
      bail!("interleaved weights differ in type or shape");
    }
    if !k.is_multiple_of(32) {
      bail!("linear layer {k}→{}: needs k % 32 == 0", 2 * half_rows);
    }
    let rows = 2 * half_rows;
    let n = rows.next_multiple_of(64);
    let cols = if rows.is_multiple_of(32) { rows } else { n };
    let mut fits_f16 = true;
    let weight = match a.ty {
      Type::BF16 => bail!("interleaved weights: BF16 is not supported"),
      Type::F32 | Type::F16 => {
        let width = if a.ty == Type::F32 { 4 } else { 2 };
        let row_bytes = k * width;
        let chunk = row_bytes * (262_144 / row_bytes).max(1);
        let mut f = self.fill(n * row_bytes, rows * row_bytes)?;
        for (side, w) in [(0, a), (1, b)] {
          w.read(chunk, |off, piece| {
            if a.ty == Type::F32 {
              let max_bits = piece
                .as_chunks::<4>()
                .0
                .iter()
                .fold(0u32, |m, &x| m.max(u32::from_le_bytes(x) & 0x7fff_ffff));
              fits_f16 &= max_bits <= F32_MAX_F16_BITS;
            }
            let base_row = off / row_bytes;
            for (j, row_data) in piece.chunks_exact(row_bytes).enumerate() {
              let dst = (2 * (base_row + j) + side) * row_bytes;
              f.slice(dst..dst + row_bytes).copy_from_slice(row_data);
            }
          })?;
        }
        let buf = self.filled(f);
        if a.ty == Type::F32 { LinearWeight::F32(buf) } else { LinearWeight::F16(buf) }
      }
      Type::Q8_0 => {
        let bpr = k / 32;
        let row_bytes = bpr * 34;
        let chunk = row_bytes * (262_144 / row_bytes).max(1);
        let (mut dv, mut sv) = (self.fill(n * k, rows * k)?, self.fill(n * k / 16, rows * k / 16)?);
        for (side, w) in [(0, a), (1, b)] {
          w.read(chunk, |off, piece| {
            let base_row = off / row_bytes;
            for (j, row_data) in piece.chunks_exact(row_bytes).enumerate() {
              let dst_block = (2 * (base_row + j) + side) * bpr;
              let blocks = row_data.as_chunks::<34>().0;
              let d = dv.slice(dst_block * 32..(dst_block + bpr) * 32).into_chunks::<32>().0;
              d.write_iter(blocks.iter().map(|q| <[u8; 32]>::try_from(&q[2..]).unwrap()));
              let s = sv.slice(dst_block * 2..(dst_block + bpr) * 2).into_chunks::<2>().0;
              let mut max_scale = 0u16;
              s.write_iter(blocks.iter().map(|q| {
                let factor = [q[0], q[1]];
                max_scale = max_scale.max(q8_scale_abs(factor));
                factor
              }));
              fits_f16 &= max_scale <= Q8_MAX_F16_SCALE;
            }
          })?;
        }
        LinearWeight::Q8_0 { data: self.filled(dv), scales: self.filled(sv) }
      }
      ty @ (Type::Q4_0
      | Type::Q4_1
      | Type::Q5_0
      | Type::Q5_1
      | Type::Q4_K
      | Type::Q5_K
      | Type::Q6_K) => {
        let spec = formats::packed_spec(ty).expect("packed format spec");
        let (elems, in_b, d_b, s_b, kind) =
          (spec.elems, spec.file_bytes, spec.data_bytes, spec.scale_bytes, spec.gemm);
        if !k.is_multiple_of(elems) {
          bail!("linear layer {k}→{rows}: {ty:?} needs a multiple of {elems} weights");
        }
        let bpr = k / elems;
        let row_bytes = bpr * in_b;
        let chunk = row_bytes * (262_144 / row_bytes).max(1);
        let (mut dv, mut sv) = (
          self.fill(n * bpr * d_b, rows * bpr * d_b)?,
          self.fill(n * bpr * s_b, rows * bpr * s_b)?,
        );
        for (side, w) in [(0, a), (1, b)] {
          w.read(chunk, |off, piece| {
            let base_row = off / row_bytes;
            for (j, row_data) in piece.chunks_exact(row_bytes).enumerate() {
              let dst_block = (2 * (base_row + j) + side) * bpr;
              let mut d_dst = dv.slice(dst_block * d_b..(dst_block + bpr) * d_b);
              let mut s_dst = sv.slice(dst_block * s_b..(dst_block + bpr) * s_b);
              for (bi, blk) in row_data.chunks_exact(in_b).enumerate() {
                let mut d_out = d_dst.slice(bi * d_b..(bi + 1) * d_b);
                let mut s_out = s_dst.slice(bi * s_b..(bi + 1) * s_b);
                match ty {
                  Type::Q4_0 => {
                    let q: &[u8; 18] = blk.try_into().unwrap();
                    d_out.copy_from_slice(&q4_0_packed(q));
                    s_out.copy_from_slice(&q[..2]);
                  }
                  Type::Q4_1 => {
                    let q: &[u8; 20] = blk.try_into().unwrap();
                    d_out.copy_from_slice(&q4_1_packed(q));
                    s_out.copy_from_slice(&q[..4]);
                  }
                  Type::Q5_0 => {
                    let q: &[u8; 22] = blk.try_into().unwrap();
                    d_out.copy_from_slice(&q5_packed(q));
                    s_out.copy_from_slice(&q[..2]);
                  }
                  Type::Q5_1 => {
                    let q: &[u8; 24] = blk.try_into().unwrap();
                    d_out.copy_from_slice(&q5_1_packed(q));
                    s_out.copy_from_slice(&q[..4]);
                  }
                  Type::Q4_K => {
                    let q: &[u8; 144] = blk.try_into().unwrap();
                    d_out.copy_from_slice(&q4k_packed(q));
                    s_out.copy_from_slice(&q4k_dm_bytes(q));
                  }
                  Type::Q5_K => {
                    let q: &[u8; 176] = blk.try_into().unwrap();
                    d_out.copy_from_slice(&q5k_codes(q));
                    s_out.copy_from_slice(&q5k_scales(q));
                  }
                  Type::Q6_K => {
                    let q: &[u8; 210] = blk.try_into().unwrap();
                    d_out.copy_from_slice(&q6k_packed(q));
                    s_out.copy_from_slice(&q6k_scales(q));
                  }
                  _ => unreachable!(),
                }
              }
            }
          })?;
        }
        LinearWeight::Quant { kind, data: self.filled(dv), scales: self.filled(sv) }
      }
    };
    Ok(Linear {
      n,
      cols,
      k,
      src_k: 0,
      dual: 0,
      fits_f16,
      weight,
      bias: self.upload(&vec![0.0; n])?,
    })
  }

  /// A conv1d weight `[kernel, ch, out]` as a linear layer over the columns of `Pass::im2col`,
  /// whose rows are padded with zeros to a multiple of 32, the GEMM's k step. F32, F16, and Q8_0
  /// rows gain those zero columns in F32 (an 80-mel conv: 240 → 256), which is exact as the GEMM
  /// rounds W to f16 either way. Q4 and Q5 stay packed: the GEMM reads the file's blocks and
  /// treats the extra columns as zero. A Q4 or Q5 row whose flat length is not a whole number of
  /// blocks is rejected.
  pub fn conv(&self, weight: Tensor, bias: &[f32]) -> Result<Linear> {
    self.upload_linear(&[weight], bias, true)
  }

  fn upload_linear(&self, weights: &[Tensor], bias: &[f32], pad: bool) -> Result<Linear> {
    let w0 = &weights[0];
    let k = w0.len() / w0.dims.last().unwrap();
    let rows = weights.iter().map(|w| w.dims.last().unwrap()).sum::<usize>();
    if weights.iter().any(|w| w.ty != w0.ty || w.len() / w.dims.last().unwrap() != k) {
      bail!("stacked weights differ in type or shape");
    }
    if !pad && !k.is_multiple_of(32) {
      bail!("linear layer {k}→{rows}: needs k % 32 == 0");
    }
    // Buffers start zeroed, so the padding rows are only left unwritten.
    let n = rows.next_multiple_of(64);
    let cols = if rows.is_multiple_of(32) { rows } else { n };
    let kp = k.next_multiple_of(32);
    // Q4 and Q5 conv rows stay in file order. `src_k` is that width; the GEMM's `k` stays `kp`.
    let packed =
      w0.ty == Type::Q4_0 || w0.ty == Type::Q4_1 || w0.ty == Type::Q5_0 || w0.ty == Type::Q5_1;
    let src_k = if kp != k && packed { k } else { 0 };
    if src_k != 0 && !(rows * k).is_multiple_of(32) {
      bail!("quantized conv {k}×{rows} is not a whole number of blocks");
    }
    // One spare block so a scalar lane can read the 4-wide word that holds the last codes.
    let tail = usize::from(src_k != 0);
    // The file is streamed in pieces of 8192 Q8_0 blocks straight into the mapped buffers.
    const PIECE: usize = 34 << 13;
    let mut fits_f16 = true;
    let weight = match w0.ty {
      _ if kp != k && src_k == 0 => {
        let mut padded = vec![0f32; rows * kp];
        let w = weights.iter().map(|w| w.to_f32()).collect::<Result<Vec<_>>>()?;
        for (row, w) in padded.chunks_mut(kp).zip(w.iter().flat_map(|w| w.chunks(k))) {
          fits_f16 &= w.iter().all(|&x| f32_fits_f16(x));
          row[..k].copy_from_slice(w);
        }
        let mut f = self.fill(n * kp * 4, rows * kp * 4)?;
        f.slice(0..rows * kp * 4).copy_from_slice(bytemuck::cast_slice(&padded));
        LinearWeight::F32(self.filled(f))
      }
      Type::F32 | Type::F16 => {
        let width = if w0.ty == Type::F32 { 4 } else { 2 };
        let mut f = self.fill(n * k * width, rows * k * width)?;
        let mut at = 0;
        for w in weights {
          w.read(PIECE, |i, piece| {
            if w0.ty == Type::F32 {
              let max_bits = piece
                .as_chunks::<4>()
                .0
                .iter()
                .fold(0u32, |m, &b| m.max(u32::from_le_bytes(b) & 0x7fff_ffff));
              fits_f16 &= max_bits <= F32_MAX_F16_BITS;
            }
            f.slice(at + i..at + i + piece.len()).copy_from_slice(piece);
          })?;
          at += w.len() * width;
        }
        let buf = self.filled(f);
        if w0.ty == Type::F32 { LinearWeight::F32(buf) } else { LinearWeight::F16(buf) }
      }
      Type::Q8_0 => {
        let (mut dv, mut sv) = (self.fill(n * k, rows * k)?, self.fill(n * k / 16, rows * k / 16)?);
        let mut block = 0;
        for w in weights {
          w.read(PIECE, |i, piece| {
            // Each block's scale and data go straight into the mappings.
            let blocks = piece.as_chunks::<34>().0;
            let (a, b) = (block + i / 34, block + i / 34 + blocks.len());
            let d = dv.slice(a * 32..b * 32).into_chunks::<32>().0;
            d.write_iter(blocks.iter().map(|q| <[u8; 32]>::try_from(&q[2..]).unwrap()));
            let s = sv.slice(a * 2..b * 2).into_chunks::<2>().0;
            let mut max_scale = 0u16;
            s.write_iter(blocks.iter().map(|q| {
              let factor = [q[0], q[1]];
              max_scale = max_scale.max(q8_scale_abs(factor));
              factor
            }));
            fits_f16 &= max_scale <= Q8_MAX_F16_SCALE;
          })?;
          block += w.len() / 32;
        }
        LinearWeight::Q8_0 { data: self.filled(dv), scales: self.filled(sv) }
      }
      Type::Q5_0 => {
        // 24 bytes of codes per block, and the f16 scale. Pieces of 8192 blocks.
        let (mut dv, mut sv) = (
          self.fill(n * k / 32 * 24 + tail * 24, rows * k / 32 * 24)?,
          self.fill(n * k / 16 + tail * 2, rows * k / 16)?,
        );
        let mut block = 0;
        for w in weights {
          w.read(22 << 13, |i, piece| {
            let blocks = piece.as_chunks::<22>().0;
            let (a, b) = (block + i / 22, block + i / 22 + blocks.len());
            let d = dv.slice(a * 24..b * 24).into_chunks::<24>().0;
            d.write_iter(blocks.iter().map(q5_packed));
            let s = sv.slice(a * 2..b * 2).into_chunks::<2>().0;
            s.write_iter(blocks.iter().map(|q| [q[0], q[1]]));
          })?;
          block += w.len() / 32;
        }
        LinearWeight::Quant {
          kind: GemmWeight::Q5_0,
          data: self.filled(dv),
          scales: self.filled(sv),
        }
      }
      Type::Q4_0 => {
        // 16 bytes of nibbles per block, and the f16 scale. Pieces of 8192 blocks.
        let (mut dv, mut sv) = (
          self.fill(n * k / 32 * 16 + tail * 16, rows * k / 32 * 16)?,
          self.fill(n * k / 16 + tail * 2, rows * k / 16)?,
        );
        let mut block = 0;
        for w in weights {
          w.read(18 << 13, |i, piece| {
            let blocks = piece.as_chunks::<18>().0;
            let (a, b) = (block + i / 18, block + i / 18 + blocks.len());
            let d = dv.slice(a * 16..b * 16).into_chunks::<16>().0;
            d.write_iter(blocks.iter().map(q4_0_packed));
            let s = sv.slice(a * 2..b * 2).into_chunks::<2>().0;
            s.write_iter(blocks.iter().map(|q| [q[0], q[1]]));
          })?;
          block += w.len() / 32;
        }
        LinearWeight::Quant {
          kind: GemmWeight::Q4_0,
          data: self.filled(dv),
          scales: self.filled(sv),
        }
      }
      Type::Q4_1 => {
        // 16 bytes of nibbles per block, and the f16 scale beside the f16 minimum.
        let (mut dv, mut sv) = (
          self.fill(n * k / 32 * 16 + tail * 16, rows * k / 32 * 16)?,
          self.fill(n * k / 8 + tail * 4, rows * k / 8)?,
        );
        let mut block = 0;
        for w in weights {
          w.read(20 << 13, |i, piece| {
            let blocks = piece.as_chunks::<20>().0;
            let (a, b) = (block + i / 20, block + i / 20 + blocks.len());
            let d = dv.slice(a * 16..b * 16).into_chunks::<16>().0;
            d.write_iter(blocks.iter().map(q4_1_packed));
            let s = sv.slice(a * 4..b * 4).into_chunks::<4>().0;
            s.write_iter(blocks.iter().map(|q| [q[0], q[1], q[2], q[3]]));
          })?;
          block += w.len() / 32;
        }
        LinearWeight::Quant {
          kind: GemmWeight::Q4_1,
          data: self.filled(dv),
          scales: self.filled(sv),
        }
      }
      Type::Q5_1 => {
        // 24 bytes of codes per block, and the f16 scale beside the f16 minimum.
        let (mut dv, mut sv) = (
          self.fill(n * k / 32 * 24 + tail * 24, rows * k / 32 * 24)?,
          self.fill(n * k / 8 + tail * 4, rows * k / 8)?,
        );
        let mut block = 0;
        for w in weights {
          w.read(24 << 13, |i, piece| {
            let blocks = piece.as_chunks::<24>().0;
            let (a, b) = (block + i / 24, block + i / 24 + blocks.len());
            let d = dv.slice(a * 24..b * 24).into_chunks::<24>().0;
            d.write_iter(blocks.iter().map(q5_1_packed));
            let s = sv.slice(a * 4..b * 4).into_chunks::<4>().0;
            s.write_iter(blocks.iter().map(|q| [q[0], q[1], q[2], q[3]]));
          })?;
          block += w.len() / 32;
        }
        LinearWeight::Quant {
          kind: GemmWeight::Q5_1,
          data: self.filled(dv),
          scales: self.filled(sv),
        }
      }
      Type::Q4_K => {
        if weights.iter().any(|w| !w.len().is_multiple_of(256)) {
          bail!("linear layer {k}→{rows}: Q4_K needs a multiple of 256 weights");
        }
        // 128 bytes of nibbles and 64 bytes of f32 group products per block of 256. Pieces of
        // 8192 blocks.
        let blocks = |rows: usize| rows * k / 256;
        let (mut dv, mut sv) = (
          self.fill(blocks(n) * 128, blocks(rows) * 128)?,
          self.fill(blocks(n) * 64, blocks(rows) * 64)?,
        );
        let mut block = 0;
        for w in weights {
          w.read(144 << 13, |i, piece| {
            let blocks = piece.as_chunks::<144>().0;
            let (a, b) = (block + i / 144, block + i / 144 + blocks.len());
            let d = dv.slice(a * 128..b * 128).into_chunks::<128>().0;
            d.write_iter(blocks.iter().map(q4k_packed));
            let s = sv.slice(a * 64..b * 64).into_chunks::<64>().0;
            s.write_iter(blocks.iter().map(q4k_dm_bytes));
          })?;
          block += w.len() / 256;
        }
        LinearWeight::Quant {
          kind: GemmWeight::Q4_K,
          data: self.filled(dv),
          scales: self.filled(sv),
        }
      }
      Type::Q6_K => {
        if weights.iter().any(|w| !w.len().is_multiple_of(256)) {
          bail!("linear layer {k}→{rows}: Q6_K needs a multiple of 256 weights");
        }
        // 256 bytes of i8 codes and 20 bytes of scales per block of 256. Pieces of 8192 blocks.
        let blocks = |rows: usize| rows * k / 256;
        let (mut dv, mut sv) = (
          self.fill(blocks(n) * 256, blocks(rows) * 256)?,
          self.fill(blocks(n) * 20, blocks(rows) * 20)?,
        );
        let mut block = 0;
        for w in weights {
          w.read(210 << 13, |i, piece| {
            let blocks = piece.as_chunks::<210>().0;
            let (a, b) = (block + i / 210, block + i / 210 + blocks.len());
            let d = dv.slice(a * 256..b * 256).into_chunks::<256>().0;
            d.write_iter(blocks.iter().map(q6k_packed));
            let s = sv.slice(a * 20..b * 20).into_chunks::<20>().0;
            s.write_iter(blocks.iter().map(q6k_scales));
          })?;
          block += w.len() / 256;
        }
        LinearWeight::Quant {
          kind: GemmWeight::Q6_K,
          data: self.filled(dv),
          scales: self.filled(sv),
        }
      }
      Type::Q5_K => {
        if weights.iter().any(|w| !w.len().is_multiple_of(256)) {
          bail!("linear layer {k}→{rows}: Q5_K needs a multiple of 256 weights");
        }
        // 256 bytes of codes and 20 bytes of scales per block of 256. Pieces of 8192 blocks.
        let blocks = |rows: usize| rows * k / 256;
        let (mut dv, mut sv) = (
          self.fill(blocks(n) * 256, blocks(rows) * 256)?,
          self.fill(blocks(n) * 20, blocks(rows) * 20)?,
        );
        let mut block = 0;
        for w in weights {
          w.read(176 << 13, |i, piece| {
            let blocks = piece.as_chunks::<176>().0;
            let (a, b) = (block + i / 176, block + i / 176 + blocks.len());
            let d = dv.slice(a * 256..b * 256).into_chunks::<256>().0;
            d.write_iter(blocks.iter().map(q5k_codes));
            let s = sv.slice(a * 20..b * 20).into_chunks::<20>().0;
            s.write_iter(blocks.iter().map(q5k_scales));
          })?;
          block += w.len() / 256;
        }
        LinearWeight::Quant {
          kind: GemmWeight::Q5_K,
          data: self.filled(dv),
          scales: self.filled(sv),
        }
      }
      Type::BF16 => {
        // Stored as the high 16 bits of f32: widen to F32 once at load.
        let mut f = self.fill(n * k * 4, rows * k * 4)?;
        let mut at = 0;
        for w in weights {
          let v = w.to_f32()?;
          let bytes: &[u8] = bytemuck::cast_slice(&v);
          f.slice(at * 4..(at + v.len()) * 4).copy_from_slice(bytes);
          at += v.len();
        }
        LinearWeight::F32(self.filled(f))
      }
    };
    let dual = bias.len().saturating_sub(rows);
    if !bias.is_empty() && bias.len() < rows || dual > rows {
      bail!("linear layer {k}→{rows}: bias has {} values", bias.len());
    }
    let (own, second) = bias.split_at(bias.len() - dual);
    let mut padded = vec![0.0; n.max(cols + dual)];
    padded[..own.len()].copy_from_slice(own);
    padded[cols..cols + dual].copy_from_slice(second);
    let bias = self.upload(&padded)?;
    #[cfg(all(test, feature = "hub"))]
    self.note_weights(rows, n, k, weight.kind() as usize, weight.buffer(), weight.scales());
    Ok(Linear { n, cols, k: kp, src_k, dual, fits_f16, weight, bias })
  }

  #[cfg(all(test, feature = "hub"))]
  fn note_weights(
    &self,
    rows: usize,
    n: usize,
    k: usize,
    ty: usize,
    weight: &Buffer,
    scales: Option<&Buffer>,
  ) {
    let Some(slot) = &self.packed else { return };
    slot.lock().unwrap_or_else(PoisonError::into_inner).push(WeightBytes {
      rows,
      n,
      k,
      ty,
      weight: weight.size(),
      scales: scales.map(Buffer::size).unwrap_or(0),
    });
  }

  /// The linear uploads recorded for this device, then forgotten.
  #[cfg(all(test, feature = "hub"))]
  pub(crate) fn weight_bytes(&self) -> Vec<WeightBytes> {
    let Some(slot) = &self.packed else { return Vec::new() };
    std::mem::take(&mut slot.lock().unwrap_or_else(PoisonError::into_inner))
  }

  pub fn channels(&self, w: &[f32], b: &[f32]) -> Result<Channels> {
    Ok(Channels { w: self.upload(w)?, b: self.upload(b)? })
  }

  fn decoder(&self) -> &Decoder {
    self.kernels.decoder.get_or_init(|| {
      let device = &self.device;
      let fast = self.fast.gemm.is_some();
      let sg_sub = device.features().contains(wgpu::Features::SUBGROUP);
      let sg = (fast || sg_sub) && self.subgroups[0] >= 32;
      let red = if sg { Reduction::Subgroup } else { Reduction::Portable };
      let gemm_mod = match (sg, &self.kernels.gemm_module) {
        (false, Some(m)) => m.clone(),
        _ => module(device, &shader::gemm_source(WtStaging::F16, red, false)),
      };
      let decode = module(device, &shader::decode_source(red));
      let flash_causal = (sg_sub
        && self.subgroups[0] >= 8
        && self.subgroups[0].is_multiple_of(8)
        && self.subgroups[1] <= 128
        && (self.fast.attention.is_some() || self.fast.relative.is_some()))
      .then(|| compile_pipeline(device, include_str!("flash_causal.wgsl"), "flash_causal"))
      .flatten();
      let ops = sg.then(|| module(device, &shader::ops_source(Reduction::Subgroup)));
      Decoder {
        layer_norm: ops.map(|ops| pipeline(device, &ops, "layer_norm", &[])),
        gemvs: GemvCache::new(gemm_mod),
        attend: pipeline(device, &decode, "attend", &[]),
        combine: pipeline(device, &decode, "combine", &[]),
        flash_causal,
        pack: pipeline(device, &decode, "pack", &[]),
      }
    })
  }

  /// Number of weight-specialized decoder pipelines compiled so far (out of 140 possible).
  #[cfg(test)]
  pub(crate) fn decoder_pipeline_count(&self) -> usize {
    self.kernels.decoder.get().map_or(0, |d| d.gemvs.compiled_count())
  }

  fn zap(&self) -> &Zap {
    self.kernels.zap.get_or_init(|| {
      let device = &self.device;
      let red = if device.features().contains(wgpu::Features::SUBGROUP) {
        Reduction::Subgroup
      } else {
        Reduction::Portable
      };
      let m = module(device, &shader::zap_source(red));
      let k = |entry: &str| pipeline(device, &m, entry, &[]);
      Zap {
        im2col2d: k("im2col2d"),
        dw2d: k("dw2d"),
        rms_norm: k("rms_norm"),
        rms_norm_row: k("rms_norm_row"),
        mix_norm: k("mix_norm"),
        gate: k("gate"),
        col_mean: k("col_mean"),
        conv: k("zap_conv"),
        scale2: k("scale2"),
        zero: k("zero"),
        rope: k("rope_pairs"),
      }
    })
  }

  fn cohere(&self) -> &Cohere {
    self.kernels.cohere.get_or_init(|| {
      let red = if self.device.features().contains(wgpu::Features::SUBGROUP) {
        Reduction::Subgroup
      } else {
        Reduction::Portable
      };
      let m = module(&self.device, &shader::cohere_source(red));
      let k = |entry: &str| pipeline(&self.device, &m, entry, &[]);
      Cohere {
        head_norm: k("head_norm"),
        qkv_norm_pack: k("qkv_norm_pack"),
        swiglu_rows: k("swiglu_rows"),
      }
    })
  }

  fn qwen35(&self) -> &Qwen35 {
    self.kernels.qwen35.get_or_init(|| {
      let red = if self.device.features().contains(wgpu::Features::SUBGROUP) {
        Reduction::Subgroup
      } else {
        Reduction::Portable
      };
      let m = module(&self.device, &shader::qwen35_source(red));
      let k = |entry: &str| pipeline(&self.device, &m, entry, &[]);
      Qwen35 {
        conv_silu: k("conv_silu"),
        gdn_prep: k("gdn_prep"),
        gdn_recur: k("gdn_recur"),
        norm_gated: k("norm_gated"),
        attn_prep: k("attn_prep"),
        attend_gated: k("attend_gated"),
        combine_gated: k("combine_gated"),
        copy_u32: k("copy_u32"),
        conv_silu_b: k("conv_silu_b"),
        gdn_recur_b: k("gdn_recur_b"),
        attn_prep_b: k("attn_prep_b"),
        attend_gated_b: k("attend_gated_b"),
        combine_gated_b: k("combine_gated_b"),
        argmax_b_part: k("argmax_b_part"),
        argmax_b_merge: k("argmax_b_merge"),
        inc_pos: k("inc_pos"),
      }
    })
  }

  fn gemma4(&self) -> &Gemma4 {
    self.kernels.gemma4.get_or_init(|| {
      let red = if self.device.features().contains(wgpu::Features::SUBGROUP) {
        Reduction::Subgroup
      } else {
        Reduction::Portable
      };
      let m = module(&self.device, &shader::gemma4_source(red));
      let k = |entry: &str| pipeline(&self.device, &m, entry, &[]);
      Gemma4 {
        gelu_mul: k("g4_gelu_mul"),
        ple: k("g4_ple"),
        softcap: k("g4_softcap"),
        rms_add_scale: k("g4_rms_add_scale"),
        pack: k("g4_pack"),
        attend: k("g4_attend_rows"),
      }
    })
  }

  fn gemma3(&self) -> &Gemma3 {
    self.kernels.gemma3.get_or_init(|| {
      let m = module(&self.device, include_str!("gemma3.wgsl"));
      let k = |entry: &str| pipeline(&self.device, &m, entry, &[]);
      Gemma3 {
        geglu: k("geglu"),
        rms_add: k("rms_add"),
        scale: k("scale"),
        kv_pack: k("kv_pack"),
        attend: k("attend"),
        combine: k("combine"),
      }
    })
  }

  fn qwen3_batch(&self) -> &Qwen3Batch {
    self.kernels.qwen3_batch.get_or_init(|| {
      let red = if self.device.features().contains(wgpu::Features::SUBGROUP) {
        Reduction::Subgroup
      } else {
        Reduction::Portable
      };
      let m = module(&self.device, &shader::qwen3_batch_source(red));
      let k = |entry: &str| pipeline(&self.device, &m, entry, &[]);
      Qwen3Batch {
        qkv_norm_pack_b: k("qkv_norm_pack_b"),
        attend_b: k("attend_b"),
        combine_b: k("combine_b"),
        pack_q8_at: k("pack_q8_at"),
        qkv_norm_pack_b_q8: k("qkv_norm_pack_b_q8"),
        attend_b_q8: k("attend_b_q8"),
      }
    })
  }

  /// Fast GEMM pipeline and dispatch grid for `m` rows of `l`, or `None` for the portable GEMM.
  fn fast_gemm(&self, l: &Linear, m: usize) -> Option<(&Pipeline, [usize; 3])> {
    let g = self.fast.gemm.as_ref()?;
    let short = 4 * usize::from(g.size.dim());
    let (cols, m8, m4) = (l.n.div_ceil(2 * short), m.div_ceil(2 * short), m.div_ceil(short));
    let (min_wgs, row_wgs, row_num, row_den) = match (g.size, self.info.kind) {
      (MatrixSize::M16, DeviceKind::IntegratedGpu) => (8, 16, 4, 3),
      // Tiles 128 wide (F = 16) in fewer than 16 workgroups ran slower than the portable 64×64
      // ones on an RTX 4060: GigaAM's 768-wide layers at 113 rows, 12 workgroups, by 1.5×.
      (MatrixSize::M16, _) => (16, 64, 20, 11),
      (MatrixSize::M8, _) => (0, 64, 20, 11),
    };
    if cols * m4 < min_wgs {
      return None;
    }
    let ty = l.weight.kind();
    // 8F-row tiles unless they leave few workgroups or pad more rows than 4F-row ones.
    let (k, row_tiles) = if m8 * cols >= row_wgs && m8 * row_num <= m4 * row_den {
      (g.tall.get(ty), m8)
    } else {
      (g.short.get(ty), m4)
    };
    Some((k, [cols, row_tiles, 1]))
  }

  /// Whether `attention_batched` can run multiple chunks in one dispatch for `head_dim`.
  pub fn supports_batched_attention(&self, head_dim: usize) -> bool {
    matches!(self.flash(head_dim, false), Some((AttentionTier::Subgroup, _)))
  }

  fn flash(&self, head_dim: usize, relative: bool) -> Option<(AttentionTier, &Pipeline)> {
    let (tier, pipe) =
      if relative { self.fast.relative.as_ref()? } else { self.fast.attention.as_ref()? };
    tier.supports(head_dim, relative).then_some((*tier, pipe))
  }

  /// Whether the portable path has a flash kernel for heads of `head_dim`.
  fn portable_flash(head_dim: usize, relative: bool) -> bool {
    head_dim <= if relative { 128 } else { 64 } && head_dim.is_multiple_of(4)
  }

  /// Floats of attention scratch for `t` frames: the portable path without flash attention keeps
  /// all scores.
  pub fn scores_len(&self, t: usize, heads: usize, head_dim: usize, relative: bool) -> usize {
    match self.flash(head_dim, relative).is_some() || Self::portable_flash(head_dim, relative) {
      true => 1,
      false => heads * t * t,
    }
  }

  fn begin(&self) -> (wgpu::CommandEncoder, wgpu::ComputePass<'static>) {
    let mut encoder = self.device.create_command_encoder(&Default::default());
    let pass = encoder.begin_compute_pass(&Default::default()).forget_lifetime();
    (encoder, pass)
  }

  /// Records the dispatches of `record` (one submission, or more with `Pass::layers`), runs them,
  /// and reads back `len` f32s of `out` through the `read` buffer. `groups` caches bind groups by
  /// dispatch index, so a caller must record the same dispatch sequence over the same buffers each
  /// time, and clear it when buffers change.
  pub fn run(
    &self,
    groups: &mut Groups,
    out: &Buffer,
    read: &Buffer,
    len: usize,
    record: impl FnOnce(&mut Pass),
  ) -> Result<Vec<f32>> {
    let busy = self.busy();
    let r = self.record_call(groups, out, read, len, record);
    self.complete(busy, r, read, || ())
  }

  /// `run` in two halves, so the CPU can record the next call while the GPU runs this one: records
  /// a call, which must not use `Pass::layers`, for `finish`.
  pub fn record(
    &self,
    groups: &mut Groups,
    out: &Buffer,
    read: &Buffer,
    len: usize,
    record: impl FnOnce(&mut Pass),
  ) -> Recorded {
    self.record_call(groups, out, read, len, |p| {
      record(p);
      assert!(p.queued.is_none(), "Gpu::record of a call with Pass::layers");
    })
  }

  /// Submits a call from `record`, runs `meanwhile` while the GPU works, then waits for it and
  /// returns its output, read through `read` (the buffer given to `record`).
  pub fn finish(&self, r: Recorded, read: &Buffer, meanwhile: impl FnOnce()) -> Result<Vec<f32>> {
    self.complete(self.busy(), r, read, meanwhile)
  }

  fn busy(&self) -> MutexGuard<'_, ()> {
    self.busy.lock().unwrap_or_else(PoisonError::into_inner)
  }

  fn record_call(
    &self,
    groups: &mut Groups,
    out: &Buffer,
    read: &Buffer,
    len: usize,
    record: impl FnOnce(&mut Pass),
  ) -> Recorded {
    let call = self.calls.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    let mut p = Pass::new(self, groups, call);
    record(&mut p);
    p.mark(out);
    let Pass { mut encoder, pass, marked, .. } = p;
    drop(pass);
    assert!(marked as u64 <= MARKS, "submission exceeded {MARKS} completion marks");
    let (size, marks) = ((len * 4) as u64, marked as u64 * 4);
    encoder.copy_buffer_to_buffer(out, 0, read, 0, size);
    encoder.copy_buffer_to_buffer(&self.marks, 0, &self.marks_read, 0, marks);
    Recorded { commands: encoder.finish(), call, size, marks }
  }

  fn complete(
    &self,
    _busy: MutexGuard<'_, ()>,
    r: Recorded,
    read: &Buffer,
    meanwhile: impl FnOnce(),
  ) -> Result<Vec<f32>> {
    let Recorded { commands, call, size, marks } = r;
    self.queue.submit([commands]);
    meanwhile();

    let slices = [read.slice(..size), self.marks_read.slice(..marks)];
    let (tx, rx) = mpsc::channel();
    for slice in &slices {
      let tx = tx.clone();
      slice.map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    }
    self.device.poll(wgpu::PollType::wait_indefinitely())?;
    for _ in &slices {
      rx.recv().unwrap()?;
    }
    let data = bytemuck::cast_slice(&slices[0].get_mapped_range()?).to_vec();
    let done =
      bytemuck::cast_slice::<_, u32>(&slices[1].get_mapped_range()?).iter().all(|&m| m == call);
    read.unmap();
    self.marks_read.unmap();
    if let Some(failure) = self.failure.lock().unwrap_or_else(PoisonError::into_inner).take() {
      return Err(Error::Gpu(failure));
    }
    if !done {
      return Err(Error::Gpu("the driver did not finish the work (cancelled as too long?)".into()));
    }
    Ok(data)
  }
}

/// A call recorded by `Gpu::record`, to run with `Gpu::finish`.
pub struct Recorded {
  commands: wgpu::CommandBuffer,
  call: u32,
  /// Bytes to read back: the output and the marks.
  size: u64,
  marks: u64,
}

/// A weight buffer being written (see `Gpu::fill`).
struct Fill {
  buffer: Buffer,
  view: View,
}

/// The buffer's own mapping on unified memory, else a staging buffer for wgpu to copy from. That
/// one isn't zeroed before it is written, unlike the staging buffer of one mapped at creation.
enum View {
  Mapped(wgpu::BufferViewMut),
  Staged(wgpu::QueueWriteBufferView),
}

impl Fill {
  fn slice(&mut self, range: std::ops::Range<usize>) -> wgpu::WriteOnly<'_, [u8]> {
    match &mut self.view {
      View::Mapped(v) => v.slice(range),
      View::Staged(v) => v.slice(range),
    }
  }
}

/// Bit pattern of `65504.0f32` (binary16's largest finite value); unsigned magnitude comparison
/// also rejects `±Inf` and `NaN`.
const F32_MAX_F16_BITS: u32 = 0x477f_e000;

/// Magnitude bit pattern of `511.75f16` (`65504 / 128`), the largest Q8_0 block scale whose
/// dequantized weights (`q * scale`, `q` in `-128..=127`) are guaranteed to fit binary16.
const Q8_MAX_F16_SCALE: u16 = 0x5fff;

/// Whether `x` is finite and within binary16's exact finite range (`|x| <= 65504`).
#[inline]
const fn f32_fits_f16(x: f32) -> bool {
  (x.to_bits() & 0x7fff_ffff) <= F32_MAX_F16_BITS
}

/// Unsigned magnitude bits of a little-endian binary16 Q8_0 block scale.
#[inline]
const fn q8_scale_abs(scale_le: [u8; 2]) -> u16 {
  u16::from_le_bytes(scale_le) & 0x7fff
}

fn fail(failure: &Mutex<Option<String>>, message: String) {
  failure.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert(message);
}

/// Keys per workgroup of `Pass::attend`.
const ATTEND_KEYS: usize = 256;

/// The widest head `Pass::g4_attend` supports (Gemma 4 uses 256 and 512).
pub(crate) const G4_MAX_HEAD: usize = 512;

pub(crate) const Q35_ARGMAX_PARTS: usize = 32;

/// Floats of `Pass::attend`'s scratch for up to `n` keys.
pub fn attend_len(n: usize, heads: usize, head_dim: usize) -> usize {
  n.div_ceil(ATTEND_KEYS) * heads * (head_dim + 2)
}

/// Rows of projected positions for relative attention over `t` frames: positions t + 15 down to
/// 1 − t. The first 16 are only read by the fast kernel's partial tiles, as are 64 more rows past
/// the end, which a buffer must have (finite) too.
pub fn pos_rows(t: usize) -> usize {
  2 * t + 15
}

/// Output length of a stride-2 conv with kernel 3 and padding 1 (or kernel 5 and padding 2).
pub const fn half(n: usize) -> usize {
  (n - 1) / 2 + 1
}

const COOP: wgpu::Features = wgpu::Features::SUBGROUP
  .union(wgpu::Features::SUBGROUP_BARRIER)
  .union(wgpu::Features::SHADER_F16)
  .union(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX);

/// A Vulkan or Metal adapter, else DX12 (Windows without a Vulkan driver), which has no fast tier.
/// `WGPU_BACKEND` (e.g. `dx12`) and wgpu's other `WGPU_*` variables override the choice, within
/// these three: `Api` names no other.
fn adapter() -> Result<wgpu::Adapter> {
  Ok(picked()?.1)
}

/// `adapter()`'s adapter and the instance it came from.
fn picked() -> Result<(wgpu::Instance, wgpu::Adapter)> {
  let request = |backends| {
    let instance = instance(backends);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
      power_preference: wgpu::PowerPreference::HighPerformance,
      ..Default::default()
    }))?;
    Ok::<_, wgpu::RequestAdapterError>((instance, adapter))
  };
  let primary = request(wgpu::Backends::VULKAN | wgpu::Backends::METAL);
  Ok(primary.or_else(|e| request(wgpu::Backends::DX12).map_err(|_| e))?)
}

/// An instance of `backends`, within those wgpu's `WGPU_*` variables allow.
fn instance(backends: wgpu::Backends) -> wgpu::Instance {
  let mut desc = wgpu::InstanceDescriptor::new_without_display_handle().with_env();
  desc.backends &= backends;
  wgpu::Instance::new(desc)
}

/// GPU silicon whose fast-kernel tuning differs from its driver's default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Silicon {
  /// Apple M5 / A19 and newer, with Metal 4 neural accelerators.
  AppleM5OrNewer,
  /// AMD Phoenix (Radeon 760M/780M, PCI device `0x15bf`), where paired GEMM row tiles win.
  AmdPhoenix,
  Generic,
}

impl From<&wgpu::AdapterInfo> for Silicon {
  fn from(info: &wgpu::AdapterInfo) -> Self {
    const AMD_PHOENIX: u32 = 0x15bf;
    match (Vendor::from(info.vendor), info.device) {
      (Vendor::Amd, AMD_PHOENIX) => Self::AmdPhoenix,
      _ if tensor_chip(&info.name) => Self::AppleM5OrNewer,
      _ => Self::Generic,
    }
  }
}

/// What kernel tier selection depends on, from an adapter's info and features.
struct AdapterFacts {
  backend: wgpu::Backend,
  driver: Driver,
  vendor: Vendor,
  silicon: Silicon,
  device_type: wgpu::DeviceType,
  features: wgpu::Features,
  subgroups: [u32; 2],
  matrices: Vec<wgpu::CooperativeMatrixProperties>,
}

impl From<&wgpu::Adapter> for AdapterFacts {
  fn from(adapter: &wgpu::Adapter) -> Self {
    Self::from_adapter(adapter, &adapter.get_info())
  }
}

impl AdapterFacts {
  fn from_adapter(adapter: &wgpu::Adapter, info: &wgpu::AdapterInfo) -> Self {
    Self {
      backend: info.backend,
      driver: Driver::from(info),
      vendor: Vendor::from(info.vendor),
      silicon: Silicon::from(info),
      device_type: info.device_type,
      features: adapter.features(),
      subgroups: [info.subgroup_min_size, info.subgroup_max_size],
      matrices: adapter.cooperative_matrix_properties(),
    }
  }

  /// Whether a non-cooperative adapter can run `relative_f16.wgsl` and `flash_sg.wgsl`.
  fn supports_subgroup_attention(&self) -> bool {
    self.device_type != wgpu::DeviceType::Cpu
      && self.backend != wgpu::Backend::Dx12
      && self.features.contains(wgpu::Features::SUBGROUP)
      && self.subgroups[0] >= 8
  }

  fn mappable(&self) -> bool {
    self.device_type == wgpu::DeviceType::IntegratedGpu
      && self.features.contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
  }
}

/// Mutually exclusive kernel execution plan chosen for an adapter before device creation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KernelPlan {
  /// Portable F32 GEMM only (CPU adapter, `fast == false`, or `WAVO_KERNELS=portable*`).
  Portable(PortableTile),
  /// Non-cooperative GPU: optional `gemm_f16.wgsl` and/or subgroup f16 attention.
  NonCoop { f16_gemm: bool, subgroup_attention: bool },
  /// 8×8 cooperative matrices (Apple), optionally with the Metal 4 tensor GEMM.
  Matrix8 { tensor: bool },
  /// 16×16 cooperative matrices (NVIDIA / RADV Wave64), with 128×32 portable fallback GEMM.
  Matrix16(Matrix16),
}

impl KernelPlan {
  fn choose(fast: bool, forced: Option<Forced>, facts: &AdapterFacts) -> Self {
    if let Some(Forced::Portable(tile)) = forced {
      return Self::Portable(tile);
    }
    if facts.device_type == wgpu::DeviceType::Cpu {
      return Self::Portable(PortableTile::Cpu);
    }
    if !fast {
      return Self::Portable(PortableTile::Rows64);
    }
    match choose_kernels(facts) {
      KernelChoice::Tensor => Self::Matrix8 { tensor: forced != Some(Forced::Matrix8) },
      KernelChoice::Matrix8(_) => Self::Matrix8 { tensor: false },
      KernelChoice::Matrix16(m16) => Self::Matrix16(m16),
      KernelChoice::Portable(_) => Self::NonCoop {
        f16_gemm: facts.features.contains(wgpu::Features::SHADER_F16),
        subgroup_attention: facts.supports_subgroup_attention(),
      },
    }
  }

  const fn fast_tier(self) -> Option<FastTier> {
    match self {
      Self::Matrix8 { .. } => Some(FastTier::Matrix8),
      Self::Matrix16(m16) => Some(FastTier::Matrix16(m16)),
      Self::Portable(_) | Self::NonCoop { .. } => None,
    }
  }

  const fn portable_gemm_mode(self) -> PortableGemmMode {
    match self {
      Self::Portable(tile) => PortableGemmMode::F32(tile),
      Self::NonCoop { f16_gemm: true, .. } => PortableGemmMode::F16,
      Self::NonCoop { f16_gemm: false, .. } | Self::Matrix8 { .. } => {
        PortableGemmMode::F32(PortableTile::Rows64)
      }
      Self::Matrix16(_) => PortableGemmMode::F32(PortableTile::Rows32),
    }
  }

  fn required_features(self) -> wgpu::Features {
    let mut features = wgpu::Features::IMMEDIATES;
    match self {
      Self::Portable(_) => {}
      Self::NonCoop { f16_gemm, subgroup_attention } => {
        if f16_gemm {
          features |= wgpu::Features::SHADER_F16;
        }
        if subgroup_attention {
          features |= wgpu::Features::SUBGROUP;
        }
      }
      Self::Matrix8 { tensor } => {
        features |= COOP;
        if tensor {
          features |= wgpu::Features::PASSTHROUGH_SHADERS;
        }
      }
      Self::Matrix16(_) => {
        features |= COOP;
      }
    }
    features
  }
}

/// Fast-path pipelines compiled for a [`KernelPlan`], before their probes.
enum CompiledFast {
  None,
  Subgroup {
    relative: Option<Pipeline>,
    flash: Option<Pipeline>,
  },
  Coop {
    tier: FastTier,
    fast: Option<Box<FastPipelines>>,
    tensor: Option<TensorGemm>,
    simd: Option<ByWeight<Pipeline>>,
  },
}

/// Why an 8×8 adapter does not also run the Metal 4 tensor GEMM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TensorSkip {
  NoPassthroughShaders,
  ChipTooOld,
}

/// Why an adapter stays on the portable kernels instead of a cooperative-matrix tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PortableReason {
  Cpu,
  MissingFeatures(wgpu::Features),
  SubgroupWidth,
  Matrix8NeedsWave32,
  RadvNeedsWave64,
  NvidiaNeedsWave32,
  UnsupportedMatrix16Driver(Vendor),
  NoMatrixShapes,
}

impl PortableReason {
  fn describe(self) -> String {
    use wgpu::Features;
    match self {
      Self::Cpu => "portable, CPU tiles".into(),
      Self::MissingFeatures(missing) => {
        let names = [
          (Features::SUBGROUP, "subgroups"),
          (Features::SUBGROUP_BARRIER, "subgroup barriers"),
          (Features::SHADER_F16, "shader-f16"),
          (Features::EXPERIMENTAL_COOPERATIVE_MATRIX, "cooperative matrices"),
        ];
        let list: Vec<_> =
          names.into_iter().filter(|(flag, _)| missing.contains(*flag)).map(|(_, s)| s).collect();
        format!("portable: no {}", list.join(", "))
      }
      Self::SubgroupWidth => "portable: the fast kernels need 32- or 64-lane subgroups".into(),
      Self::Matrix8NeedsWave32 => "portable: the 8x8 fast kernels need 32-lane subgroups".into(),
      Self::RadvNeedsWave64 => "portable: RADV 16x16 matrices need 64-lane subgroups".into(),
      Self::NvidiaNeedsWave32 => "portable: NVIDIA 16x16 matrices need 32-lane subgroups".into(),
      Self::UnsupportedMatrix16Driver(vendor) => {
        format!(
          "portable: 16x16 matrices run on NVIDIA and RADV only so far, vendor 0x{:04x}",
          vendor.id()
        )
      }
      Self::NoMatrixShapes => "portable: no 8x8 or 16x16 matrices into f32".into(),
    }
  }
}

/// Pure outcome of kernel tier selection for an adapter, before probes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KernelChoice {
  Tensor,
  Matrix8(TensorSkip),
  Matrix16(Matrix16),
  Portable(PortableReason),
}

impl KernelChoice {
  const fn kernels(self) -> Kernels {
    match self {
      Self::Tensor => Kernels::Tensor,
      Self::Matrix8(_) => Kernels::Matrix8,
      Self::Matrix16(_) => Kernels::Matrix16,
      Self::Portable(_) => Kernels::Portable,
    }
  }

  const fn fast_tier(self) -> Option<FastTier> {
    match self {
      Self::Tensor | Self::Matrix8(_) => Some(FastTier::Matrix8),
      Self::Matrix16(m16) => Some(FastTier::Matrix16(m16)),
      Self::Portable(_) => None,
    }
  }

  fn describe(self) -> String {
    match self {
      Self::Tensor => "8x8 matrices, Metal 4 tensor GEMM".into(),
      Self::Matrix8(TensorSkip::NoPassthroughShaders) => {
        "8x8 matrices: no passthrough shaders for the tensor GEMM".into()
      }
      Self::Matrix8(TensorSkip::ChipTooOld) => {
        "8x8 matrices: the tensor GEMM is for Apple M5 / A19 and newer".into()
      }
      Self::Matrix16(_) => "16x16 matrices".into(),
      Self::Portable(reason) => reason.describe(),
    }
  }
}

/// Chooses the kernel tier for `f`, recording why a faster tier is not selected.
///
/// `Matrix8` uses 8×8 matrices of F32 and of F16 into F32 on 32-lane subgroups (Apple GPUs; all
/// fast kernels), upgraded to `Tensor` on Apple M5 / A19 and newer with passthrough shaders.
/// `Matrix16` uses 16×16 F16 into F32 on RADV Wave64 or NVIDIA Wave32 (the GEMM and flash
/// attention). AMD's Windows driver (25.10, Radeon 610M) reports the same 16×16 shape but crashes
/// the process while compiling any shader that uses it, which no probe can catch; other drivers
/// stay gated.
fn choose_kernels(f: &AdapterFacts) -> KernelChoice {
  use wgpu::CooperativeScalarType::{F16, F32};
  use wgpu::Features;
  if f.device_type == wgpu::DeviceType::Cpu {
    return KernelChoice::Portable(PortableReason::Cpu);
  }
  let missing = COOP.difference(f.features);
  if !missing.is_empty() {
    return KernelChoice::Portable(PortableReason::MissingFeatures(missing));
  }
  let [min, max] = f.subgroups;
  let has_wave32 = (min..=max).contains(&32);
  let has_wave64 = (min..=max).contains(&64);
  if !has_wave32 && !has_wave64 {
    return KernelChoice::Portable(PortableReason::SubgroupWidth);
  }
  let has = |n, ab| {
    let shape = (n, n, n, ab, F32);
    f.matrices.iter().any(|p| (p.m_size, p.n_size, p.k_size, p.ab_type, p.cr_type) == shape)
  };
  if has(8, F32) && has(8, F16) {
    if !has_wave32 {
      return KernelChoice::Portable(PortableReason::Matrix8NeedsWave32);
    }
    return match (f.features.contains(Features::PASSTHROUGH_SHADERS), f.silicon) {
      (true, Silicon::AppleM5OrNewer) => KernelChoice::Tensor,
      (false, _) => KernelChoice::Matrix8(TensorSkip::NoPassthroughShaders),
      (true, Silicon::AmdPhoenix | Silicon::Generic) => {
        KernelChoice::Matrix8(TensorSkip::ChipTooOld)
      }
    };
  }
  if has(16, F16) {
    return match (f.backend, f.driver) {
      (wgpu::Backend::Vulkan, Driver::Radv) if has_wave64 => {
        let tiling = match f.silicon {
          Silicon::AmdPhoenix => RowTiling::Paired,
          Silicon::AppleM5OrNewer | Silicon::Generic => RowTiling::Single,
        };
        KernelChoice::Matrix16(Matrix16::Wave64(tiling))
      }
      (wgpu::Backend::Vulkan, Driver::Radv) => {
        KernelChoice::Portable(PortableReason::RadvNeedsWave64)
      }
      (wgpu::Backend::Vulkan, Driver::Nvidia) if has_wave32 => {
        KernelChoice::Matrix16(Matrix16::Wave32)
      }
      (wgpu::Backend::Vulkan, Driver::Nvidia) => {
        KernelChoice::Portable(PortableReason::NvidiaNeedsWave32)
      }
      _ => KernelChoice::Portable(PortableReason::UnsupportedMatrix16Driver(f.vendor)),
    };
  }
  KernelChoice::Portable(PortableReason::NoMatrixShapes)
}

/// The kernel tier `wavo debug` prints for `adapter`, and why it is not a faster tier.
pub fn debug_kernels(adapter: &wgpu::Adapter) -> String {
  choose_kernels(&AdapterFacts::from(adapter)).describe()
}

/// Whether an adapter name's first `M<n>` or `A<n>` word ("Apple M5 Pro") is M5 / A19 or newer.
fn tensor_chip(name: &str) -> bool {
  let chip = name.split_whitespace().find_map(|w| {
    let (family, n) = w.split_at_checked(1)?;
    Some((family, n.parse::<u32>().ok()?)).filter(|(f, _)| *f == "M" || *f == "A")
  });
  matches!(chip, Some(("M", 5..)) | Some(("A", 19..)))
}

/// The tier `WAVO_KERNELS` forces, a test switch for running the fixtures on each tier a machine
/// can execute. Getting less than the tier is an error: a green run would test the wrong one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Forced {
  /// Only the portable kernels, with this GEMM tile (`PortableGemm::F32`).
  Portable(PortableTile),
  /// The 8×8 kernels without the tensor GEMM.
  Matrix8,
  /// The 8×8 kernels with the tensor GEMM.
  Tensor,
}

impl Forced {
  /// The tier `value` names; `None` when unset or empty.
  fn parse(value: Option<&str>) -> Result<Option<Self>> {
    Ok(Some(match value.unwrap_or_default() {
      "" => return Ok(None),
      "portable" => Self::Portable(PortableTile::Rows64),
      "portable-32" => Self::Portable(PortableTile::Rows32),
      "portable-cpu" => Self::Portable(PortableTile::Cpu),
      "matrix8" => Self::Matrix8,
      "tensor" => Self::Tensor,
      value => {
        let want = "portable, portable-32, portable-cpu, matrix8 or tensor";
        return Err(Error::Gpu(format!("WAVO_KERNELS: unknown value {value:?}, want {want}")));
      }
    }))
  }

  /// Fails unless the adapter's features allow the tier. 128-wide tiles crashed WARP on an ARM64
  /// VM, which no error can report, so a CPU adapter takes only the 64-wide one.
  fn check(self, facts: &AdapterFacts, name: &str) -> Result<()> {
    let allowed = match self {
      Self::Portable(PortableTile::Rows64 | PortableTile::Rows32) => {
        facts.device_type != wgpu::DeviceType::Cpu
      }
      Self::Portable(PortableTile::Cpu) => true,
      Self::Matrix8 => choose_kernels(facts).fast_tier() == Some(FastTier::Matrix8),
      Self::Tensor => choose_kernels(facts).kernels() == Kernels::Tensor,
    };

    if allowed {
      Ok(())
    } else {
      Err(Error::Gpu(format!("WAVO_KERNELS: {self:?} can't run on {name}")))
    }
  }

  /// Whether the probes left all of the tier in `fast`.
  fn kept(self, fast: &Fast) -> bool {
    match self {
      Self::Portable(_) => true,
      Self::Matrix8 | Self::Tensor => {
        fast.gemm.is_some()
          && fast.layer_norm.is_some()
          && fast.conv_glu.is_some()
          && fast.attention.is_some()
          && fast.relative.is_some()
          && fast.tensor.is_some() == (self == Self::Tensor)
      }
    }
  }
}

/// Compiles `gemm_tensor.metal` from source; `None` if it fails.
fn compile_tensor(device: &wgpu::Device) -> Option<TensorGemm> {
  let (cast, gemm) = compile_msl(device, include_str!("gemm_tensor.metal"), true)?;
  Some(TensorGemm { cast: cast?, gemm })
}

/// Compiles `source`'s GEMMs per weight type (and `cast`, if `cast`); `None` if it fails.
fn compile_msl(
  device: &wgpu::Device,
  source: &str,
  cast: bool,
) -> Option<(Option<Pipeline>, ByWeight<Pipeline>)> {
  try_compile(device, || {
    let gemm_names = [
      "gemm_f32",
      "gemm_f16",
      "gemm_q8",
      "gemm_q5",
      "gemm_q4",
      "gemm_q4_1",
      "gemm_q5_1",
      "gemm_q4_k",
      "gemm_q6_k",
      "gemm_q5_k",
    ];
    let names = if cast { [&["cast"][..], &gemm_names[..]].concat() } else { gemm_names.to_vec() };
    let entry_points: Vec<_> = names
      .iter()
      .map(|&n| wgpu::PassthroughShaderEntryPoint {
        name: n.into(),
        workgroup_size: (if n == "cast" { 256 } else { 128 }, 1, 1),
      })
      .collect();
    let desc = wgpu::ShaderModuleDescriptorPassthrough {
      entry_points: entry_points.into(),
      msl: Some(source.into()),
      ..Default::default()
    };
    // SAFETY: the kernels index only inside the buffers `Pass::gemm` sizes for them, which sit in
    // the Metal slots their layouts below give them.
    let module = unsafe { device.create_shader_module_passthrough(desc) };
    // Passthrough modules have no reflection: storage buffers in order, the one at `out` writable.
    let pipeline = |entry: &str, bindings: u32, out: u32, immediates: u32| {
      let entries: Vec<_> = (0..bindings)
        .map(|binding| wgpu::BindGroupLayoutEntry {
          binding,
          visibility: wgpu::ShaderStages::COMPUTE,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: binding != out },
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        })
        .collect();
      let desc = wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries };
      let group = device.create_bind_group_layout(&desc);
      let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&group)],
        immediate_size: immediates,
      });
      device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
      })
    };
    let first = cast.then(|| pipeline("cast", 2, 1, 4));
    // The GEMM takes m, n, k, mode, alpha, dual, offset, and src_k.
    let gemm = ByWeight::new(|w| pipeline(w.tensor_entry(), 5, 2, 32));
    (first, gemm)
  })
}

fn module(device: &wgpu::Device, source: &str) -> wgpu::ShaderModule {
  let desc =
    wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(source.into()) };
  // SAFETY: the bundled kernels only index inside the buffers their callers size for them.
  unsafe { device.create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked()) }
}

fn pipeline(
  device: &wgpu::Device,
  module: &wgpu::ShaderModule,
  entry: &str,
  constants: &[(&str, f64)],
) -> Pipeline {
  device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
    label: Some(entry),
    layout: None,
    module,
    entry_point: Some(entry),
    compilation_options: wgpu::PipelineCompilationOptions {
      constants,
      zero_initialize_workgroup_memory: false,
    },
    cache: None,
  })
}

/// Reads total dedicated VRAM for `info` from Linux DRM sysfs when a card's PCI vendor and
/// device IDs match (for example AMD GPUs exposing `mem_info_vram_total`). Returns `None` on
/// other platforms or drivers so callers fall back to a conservative budget.
fn detect_vram_bytes(info: &wgpu::AdapterInfo) -> Option<u64> {
  #[cfg(target_os = "linux")]
  {
    if info.device_type != wgpu::DeviceType::DiscreteGpu || info.vendor == 0 || info.device == 0 {
      return None;
    }
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    for entry in entries.flatten() {
      let name = entry.file_name();
      let name = name.to_string_lossy();
      if !name.starts_with("card") || name.contains('-') {
        continue;
      }
      let dev = entry.path().join("device");
      let parse_hex = |file: &str| -> Option<u32> {
        let s = std::fs::read_to_string(dev.join(file)).ok()?;
        u32::from_str_radix(s.trim().strip_prefix("0x")?, 16).ok()
      };
      if parse_hex("vendor") == Some(info.vendor) && parse_hex("device") == Some(info.device) {
        let total = std::fs::read_to_string(dev.join("mem_info_vram_total")).ok()?;
        if let Ok(bytes) = total.trim().parse::<u64>()
          && bytes > 0
        {
          return Some(bytes);
        }
      }
    }
    None
  }
  #[cfg(not(target_os = "linux"))]
  {
    let _ = info;
    None
  }
}

/// Records kernel dispatches into a compute pass.
pub struct Pass<'a> {
  gpu: &'a Gpu,
  encoder: wgpu::CommandEncoder,
  pass: Option<wgpu::ComputePass<'static>>,
  groups: &'a mut Groups,
  next: usize,
  /// The call's number and the submissions marked so far (see `Gpu::marks`).
  call: u32,
  marked: u32,
  /// The last submission `flush` made.
  queued: Option<wgpu::SubmissionIndex>,
}

impl<'a> Pass<'a> {
  fn new(gpu: &'a Gpu, groups: &'a mut Groups, call: u32) -> Self {
    let (encoder, pass) = gpu.begin();
    Self { gpu, encoder, pass: Some(pass), groups, next: 0, call, marked: 0, queued: None }
  }

  /// Records an encoder's layers, `layer(pass, item)` for each item, each returning the buffer it
  /// wrote last; discrete GPUs flush every 8 layers (Apple M8 stays one submission), and other
  /// adapters flush every layer to stay well under driver timeouts.
  pub fn layers<'b, T>(&mut self, items: &[T], mut layer: impl FnMut(&mut Self, &T) -> &'b Buffer) {
    let every = if self.gpu.info.kind == DeviceKind::DiscreteGpu { 8 } else { 1 };
    let last = items.len().saturating_sub(1);
    for (i, item) in items.iter().enumerate() {
      let out = layer(self, item);
      if (i + 1) % every == 0 || i == last {
        self.flush(out);
      }
    }
  }

  /// Submits the work recorded so far, marked done once `after` is written, and waits for the
  /// submission before it. A driver may cancel a long request (i915 20 s after it was queued,
  /// while a slow GPU runs a minute of Parakeet for longer), so each request is short and at
  /// most two are queued. Errors show in `Gpu::run`'s last poll. With Apple's fast kernels (F = 8)
  /// a call stays one submission: splitting costs ~1% there, and a 20 s call ran fine.
  fn flush(&mut self, after: &Buffer) {
    if self.gpu.fast.gemm.as_ref().is_some_and(|g| g.size == MatrixSize::M8) {
      return;
    }
    self.mark(after);
    let (encoder, pass) = self.gpu.begin();
    self.pass = Some(pass);
    let done = std::mem::replace(&mut self.encoder, encoder);
    let index = self.gpu.queue.submit([done.finish()]);
    if let Some(previous) = self.queued.replace(index) {
      let wait = wgpu::PollType::Wait { submission_index: Some(previous), timeout: None };
      let _ = self.gpu.device.poll(wait);
    }
  }

  /// Marks the work recorded since the last mark done, once `after` is written.
  /// Its bind group stays out of `groups`, so callers may reuse a cache across recordings that
  /// share only a prefix of dispatches.
  fn mark(&mut self, after: &Buffer) {
    let gpu = self.gpu;
    let group = self.bind_group(&gpu.kernels.mark, &[after, &gpu.marks]);
    self.dispatch(&gpu.kernels.mark, &group, &[self.marked, self.call], [1, 1, 1]);
    self.marked += 1;
  }

  /// Copies `(src_row, dst_row, count)` row ranges of `row_elems` floats from `src` to `dst`
  /// between compute passes, preserving queue order without reading back to the CPU.
  pub fn copy_rows(
    &mut self,
    src: &Buffer,
    dst: &Buffer,
    copies: &[(usize, usize, usize)],
    row_elems: usize,
  ) {
    if copies.iter().all(|&(_, _, n)| n == 0) {
      return;
    }
    let stride = (row_elems * 4) as u64;
    self.pass.take();
    for &(from, to, count) in copies {
      if count == 0 {
        continue;
      }
      self.encoder.copy_buffer_to_buffer(
        src,
        from as u64 * stride,
        dst,
        to as u64 * stride,
        count as u64 * stride,
      );
    }
    self.pass = Some(self.encoder.begin_compute_pass(&Default::default()).forget_lifetime());
  }

  /// Dispatches `kernel` with `buffers` bound in order and `params` as immediates.
  fn run(&mut self, kernel: &Pipeline, buffers: &[&Buffer], params: &[u32], size: [usize; 3]) {
    // A group fits only the pipeline and buffers it was made for (the GEMM picks its tile per
    // call, the tensor GEMM's f16 input may grow).
    let cached =
      |(k, b, _): &(Pipeline, Vec<Buffer>, _)| k == kernel && b.iter().eq(buffers.iter().copied());
    if !self.groups.get(self.next).is_some_and(cached) {
      let owned = buffers.iter().map(|&b| b.clone()).collect();
      let group = (kernel.clone(), owned, self.bind_group(kernel, buffers));
      match self.groups.get_mut(self.next) {
        Some(g) => *g = group,
        None => self.groups.push(group),
      }
    }
    let group = self.groups[self.next].2.clone();
    self.dispatch(kernel, &group, params, size);
    self.next += 1;
  }

  fn bind_group(&self, kernel: &Pipeline, buffers: &[&Buffer]) -> BindGroup {
    let entries: Vec<_> = buffers
      .iter()
      .enumerate()
      .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
      .collect();
    let layout = kernel.get_bind_group_layout(0);
    let desc = wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &entries };
    self.gpu.device.create_bind_group(&desc)
  }

  fn dispatch(
    &mut self,
    kernel: &Pipeline,
    group: &BindGroup,
    params: &[u32],
    [x, y, z]: [usize; 3],
  ) {
    let pass = self.pass.as_mut().unwrap();
    pass.set_pipeline(kernel);
    pass.set_bind_group(0, group, &[]);
    pass.set_immediates(0, bytemuck::cast_slice(params));
    pass.dispatch_workgroups(x as u32, y as u32, z as u32);
  }

  /// `c = epilogue(a·Wᵀ + b)` for `m` rows of `a`.
  pub fn gemm(&mut self, a: &Buffer, l: &Linear, c: &Buffer, m: usize, epilogue: Epilogue) {
    let gpu = self.gpu;
    let [mode, alpha] = epilogue.params();
    let params =
      [m as u32, l.cols as u32, l.k as u32, mode, alpha, l.dual as u32, 0, l.src_k as u32];
    // Quantized types read scales; F32 and F16 bind the bias in their place.
    let weight = l.weight.buffer();
    let scales = l.weight.scales().unwrap_or(&l.bias);
    if let Some(t) = &gpu.fast.tensor {
      // The tensor GEMM reads a as f16 from device memory (k is a multiple of 32 by `linear`).
      let (h, n4) = (gpu.halves(m * l.k), m * l.k / 4);
      self.run(&t.cast, &[a, &h], &[n4 as u32], [n4.div_ceil(256).min(65535), 1, 1]);
      let size = [l.n / 64, m.div_ceil(128), 1];
      let k = t.gemm.get(l.weight.kind());
      return self.run(k, &[&h, &l.bias, c, weight, scales], &params, size);
    }
    let buffers = [a, &l.bias, c, weight, scales];
    if let Some(k) = &gpu.fast.simd {
      return self.run(k.get(l.weight.kind()), &buffers, &params, [m.div_ceil(32), l.n / 64, 1]);
    }
    if let Some((k, grid)) = gpu.fast_gemm(l, m) {
      self.run(k, &buffers, &params, grid);
    } else if !l.fits_f16 {
      let (pipe, bind, grid) = gpu.kernels.dispatch_wide(&gpu.device, l, m, &buffers);
      self.run(pipe, bind, &params, grid);
    } else if let Some((pipe, bind, grid)) = gpu.kernels.gemm.dispatch(l, m, &buffers) {
      // `gemm_f16.wgsl` has a 24-byte `Params` struct (no `offset` or `src_k`).
      let p = if matches!(gpu.kernels.gemm, PortableGemm::F16 { .. }) {
        &params[..6]
      } else {
        &params[..]
      };
      self.run(pipe, bind, p, grid);
    } else {
      let (pipe, bind, grid) = gpu.kernels.dispatch_wide(&gpu.device, l, m, &buffers);
      self.run(pipe, bind, &params, grid);
    }
  }

  /// LayerNorm (eps 1e-5) over `rows` rows of `cols` into `y`; with `rope` (a table, `yr`,
  /// head_dim) also the same with rotary embedding into `yr`. The table holds per position
  /// head_dim / 2 cosines followed by as many sines.
  pub fn layer_norm(
    &mut self,
    x: &Buffer,
    n: &Channels,
    y: &Buffer,
    rows: usize,
    cols: usize,
    rope: Option<(&Buffer, &Buffer, usize)>,
  ) {
    self.layer_norm_eps(x, n, y, (rows, cols), rope, 1e-5);
  }

  /// [`layer_norm`](Self::layer_norm) with an explicit epsilon (for example `1e-6`).
  pub fn layer_norm_eps(
    &mut self,
    x: &Buffer,
    n: &Channels,
    y: &Buffer,
    (rows, cols): (usize, usize),
    rope: Option<(&Buffer, &Buffer, usize)>,
    eps: f32,
  ) {
    let gpu = self.gpu;
    let (table, yr, head_dim) = rope.unwrap_or((x, &gpu.spare, 0));
    let params = [rows as u32, cols as u32, head_dim as u32, eps.to_bits()];
    let buffers = [x, &n.w, &n.b, y, table, yr];
    match &gpu.fast.layer_norm {
      Some(k) => self.run(k, &buffers, &params, [rows.div_ceil(4), 1, 1]),
      None => self.run(&gpu.kernels.layer_norm, &buffers, &params, [rows, 1, 1]),
    }
  }

  /// LayerNorm of one row of `cols` from `x` into `y`: the decoder's, with subgroup sums on the
  /// fast tier.
  pub fn layer_norm_row(&mut self, x: &Buffer, n: &Channels, y: &Buffer, cols: usize) {
    match &self.gpu.decoder().layer_norm {
      Some(k) => self.run(
        k,
        &[x, &n.w, &n.b, y, x, &self.gpu.spare],
        &[1, cols as u32, 0, 1e-5f32.to_bits()],
        [1, 1, 1],
      ),
      None => self.layer_norm(x, n, y, 1, cols, None),
    }
  }

  /// `c[offset..]` = `epilogue(a·Wᵀ + b)` for one row `a`, W not rounded to f16.
  pub fn gemv(&mut self, a: &Buffer, l: &Linear, c: &Buffer, epilogue: Epilogue, offset: usize) {
    let [mode, alpha] = epilogue.params();
    let params = [1, l.cols as u32, l.k as u32, mode, alpha, 0, offset as u32, l.src_k as u32];
    let buffers = [a, &l.bias, c, l.weight.buffer(), l.weight.scales().unwrap_or(&l.bias)];
    let dec = self.gpu.decoder();
    if l.cols <= 8192 && l.k >= 512 {
      let k = dec.gemvs.get(&self.gpu.device, GemvOp::Wide, l.weight.kind());
      self.run(k, &buffers, &params, [l.cols, 1, 1]);
    } else {
      let k = dec.gemvs.get(&self.gpu.device, GemvOp::Plain, l.weight.kind());
      self.run(k, &buffers, &params, [l.cols / 8, 1, 1]);
    }
  }

  /// Copies `cols` floats per row from `src` (stride `src_stride`) into `dst` (stride
  /// `dst_stride`, column offset `dst_off`) for `rows` rows.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn copy_cols(
    &mut self,
    src: &Buffer,
    src_stride: usize,
    dst: &Buffer,
    dst_stride: usize,
    dst_off: usize,
    cols: usize,
    rows: usize,
  ) {
    if cols == 0 || rows == 0 {
      return;
    }
    let params =
      [rows as u32, 0, cols as u32, 0, src_stride as u32, dst_stride as u32, dst_off as u32];
    self.run(&self.gpu.kernels.copy_cols, &[src, dst], &params, [cols.div_ceil(256), rows, 1]);
  }

  /// `Pass::gemm` for a [`StackedLinear`], copying parts through `scratch` only when mixed types
  /// split the projection.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn gemm_stacked(
    &mut self,
    a: &Buffer,
    l: &StackedLinear,
    dst: &Buffer,
    dst_stride: usize,
    scratch: &Buffer,
    m: usize,
    epilogue: Epilogue,
  ) {
    if l.parts.len() == 1 {
      self.gemm(a, &l.parts[0].0, dst, m, epilogue);
      return;
    }
    for (part, col_off, cols) in &l.parts {
      self.gemm(a, part, scratch, m, epilogue);
      self.copy_cols(scratch, part.width(), dst, dst_stride, *col_off, *cols, m);
    }
  }

  /// `Pass::gemv_rms` for a [`StackedLinear`] (writes straight to `dst[col_off..]`, zero scratch).
  pub(crate) fn gemv_rms_stacked(
    &mut self,
    x: &Buffer,
    n: &Channels,
    l: &StackedLinear,
    dst: &Buffer,
    eps: f32,
  ) {
    for (part, col_off, _) in &l.parts {
      self.gemv_rms(x, n, part, dst, eps, false, *col_off);
    }
  }

  /// `Pass::gemv_batch` for a [`StackedLinear`], copying parts through `scratch` only when split.
  #[cfg(test)]
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn gemv_batch_stacked(
    &mut self,
    a: &Buffer,
    l: &StackedLinear,
    dst: &Buffer,
    dst_stride: usize,
    scratch: &Buffer,
    m: usize,
    epilogue: Epilogue,
  ) {
    if l.parts.len() == 1 {
      self.gemv_batch(a, &l.parts[0].0, dst, m, epilogue);
      return;
    }
    for (part, col_off, cols) in &l.parts {
      self.gemv_batch(a, part, scratch, m, epilogue);
      self.copy_cols(scratch, part.width(), dst, dst_stride, *col_off, *cols, m);
    }
  }

  /// `Pass::gemv_batch_rms` for a [`StackedLinear`], copying parts through `scratch` only when
  /// split.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn gemv_batch_rms_stacked(
    &mut self,
    x: &Buffer,
    n: &Channels,
    l: &StackedLinear,
    dst: &Buffer,
    dst_stride: usize,
    scratch: &Buffer,
    m: usize,
    eps: f32,
  ) {
    if l.parts.len() == 1 {
      self.gemv_batch_rms(x, n, &l.parts[0].0, dst, m, eps, false);
      return;
    }
    for (part, col_off, cols) in &l.parts {
      self.gemv_batch_rms(x, n, part, scratch, m, eps, false);
      self.copy_cols(scratch, part.width(), dst, dst_stride, *col_off, *cols, m);
    }
  }

  /// Dispatches one of the 8-row `gemv_b8*` kernels across `m` rows in chunks of up to 8,
  /// selecting the tightest `M_MAX` specialization (`2`, `4`, or `8`) for each chunk and splitting
  /// wide grids across `wg.y` above 65,535 workgroups.
  #[allow(clippy::too_many_arguments)]
  fn dispatch_gemv_batch(
    &mut self,
    buffers: &[&Buffer; 5],
    l: &Linear,
    m: usize,
    out_n: usize,
    wgs: usize,
    mode: u32,
    alpha: u32,
    op: impl Fn(BatchCap) -> GemvOp,
  ) {
    let dec = self.gpu.decoder();
    let gx = wgs.min(65535);
    let gy = wgs.div_ceil(65535);
    for r0 in (0..m).step_by(8) {
      let take = 8.min(m - r0);
      let k = dec.gemvs.get(&self.gpu.device, op(BatchCap::for_rows(take)), l.weight.kind());
      let params = [take as u32, out_n as u32, l.k as u32, mode, alpha, l.dual as u32, r0 as u32];
      self.run(k, buffers, &params, [gx, gy, 1]);
    }
  }

  /// `c[r][..]` = `epilogue(a[r]·Wᵀ + b)` for `m` rows, reading each weight row once per up to 8
  /// rows without the GEMM's 64-row tile padding or f16 activation rounding.
  pub(crate) fn gemv_batch(
    &mut self,
    a: &Buffer,
    l: &Linear,
    c: &Buffer,
    m: usize,
    epilogue: Epilogue,
  ) {
    assert_eq!(l.dual, 0, "gemv_batch does not yet write dual-bias outputs");
    assert_eq!(l.src_k, 0, "gemv_batch does not support padded src_k");
    let [mode, alpha] = epilogue.params();
    let buffers = [a, &l.bias, c, l.weight.buffer(), l.weight.scales().unwrap_or(&l.bias)];
    self.dispatch_gemv_batch(
      &buffers,
      l,
      m,
      l.cols,
      l.cols.div_ceil(8),
      mode,
      alpha,
      GemvOp::Batch,
    );
  }

  /// Single-pass fused `RMSNorm(x, n, eps) · Wᵀ` for `m` rows and a biasless `Linear`. With
  /// `swiglu`, `l` is row-interleaved `[up_0, gate_0, ...]` and writes `SiLU(gate) · up`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn gemv_batch_rms(
    &mut self,
    x: &Buffer,
    n: &Channels,
    l: &Linear,
    c: &Buffer,
    m: usize,
    eps: f32,
    swiglu: bool,
  ) {
    assert_eq!(l.dual, 0, "gemv_batch_rms does not support dual-bias outputs");
    assert_eq!(l.src_k, 0, "gemv_batch_rms does not support padded src_k");
    let buffers = [x, &n.w, c, l.weight.buffer(), l.weight.scales().unwrap_or(&l.bias)];
    let (out_n, wgs) = if swiglu {
      assert!(l.cols.is_multiple_of(2), "gemv_batch_rms swiglu expects interleaved up/gate rows");
      let pairs = l.cols / 2;
      (pairs, pairs.div_ceil(4))
    } else {
      (l.cols, l.cols.div_ceil(8))
    };
    let op = if swiglu { GemvOp::BatchRmsSwiGlu } else { GemvOp::BatchRms };
    self.dispatch_gemv_batch(&buffers, l, m, out_n, wgs, 0, eps.to_bits(), op);
  }

  /// Fused `RMSNorm(x, n, eps) · Wᵀ` into `c[offset..]` for one row `x` and a biasless `Linear`
  /// (two rows per 64-thread workgroup). With `swiglu`, `l` is row-interleaved `[up_0, gate_0,
  /// ...]` and `c[offset + i] = SiLU(gate_i) · up_i`.
  #[allow(clippy::too_many_arguments)]
  pub fn gemv_rms(
    &mut self,
    x: &Buffer,
    n: &Channels,
    l: &Linear,
    c: &Buffer,
    eps: f32,
    swiglu: bool,
    offset: usize,
  ) {
    let params = [
      1,
      l.cols as u32,
      l.k as u32,
      swiglu as u32,
      eps.to_bits(),
      0,
      offset as u32,
      l.src_k as u32,
    ];
    let buffers = [x, &n.w, c, l.weight.buffer(), l.weight.scales().unwrap_or(&l.bias)];
    let dec = self.gpu.decoder();
    if swiglu {
      let k = dec.gemvs.get(&self.gpu.device, GemvOp::WideRmsSwiGlu, l.weight.kind());
      self.run(k, &buffers, &params, [l.cols / 2, 1, 1]);
    } else {
      let k = dec.gemvs.get(&self.gpu.device, GemvOp::WideRms, l.weight.kind());
      self.run(k, &buffers, &params, [l.cols, 1, 1]);
    }
  }

  /// `c` = row `ids[i]` of the table `l` + `pos[offset..]` + the table's bias, `l.k` values. `ids`
  /// holds token ids as u32 bits, so a step can be recorded before its token is known.
  pub fn embed(
    &mut self,
    l: &Linear,
    pos: &Buffer,
    c: &Buffer,
    (ids, i): (&Buffer, usize),
    offset: usize,
  ) {
    self.embed_rows(l, pos, (c, 0), (ids, i), 1, offset);
  }

  /// `embed` of `rows` tokens `ids[i..]`, each plus the same `pos[offset..]`, into rows `row..` of
  /// `c`.
  pub fn embed_rows(
    &mut self,
    l: &Linear,
    pos: &Buffer,
    (c, row): (&Buffer, usize),
    (ids, i): (&Buffer, usize),
    rows: usize,
    offset: usize,
  ) {
    let params = [i, row * l.k, l.k, 0, 0, 0, offset, l.src_k].map(|v| v as u32);
    let buffers = [pos, &l.bias, c, l.weight.buffer(), l.weight.scales().unwrap_or(&l.bias), ids];
    let k = self.gpu.decoder().gemvs.get(&self.gpu.device, GemvOp::Embed, l.weight.kind());
    self.run(k, &buffers, &params, [l.k.div_ceil(256), rows, 1]);
  }

  /// Attention of one query per head, `q` `[heads · head_dim]`, over keys 0..n of an F16 cache of
  /// `cols` positions (see `pack`) into `o`, through `part` (`attend_len` floats). With `group`
  /// query heads per K/V head (grouped-query attention), the cache holds heads / group heads and
  /// query head h reads head h / group; 1 for one each.
  #[allow(clippy::too_many_arguments)]
  pub fn attend(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    part: &Buffer,
    o: &Buffer,
    n: usize,
    cols: usize,
    heads: usize,
    hd: usize,
    group: usize,
  ) {
    self.attend_rows(
      q,
      kv,
      (part, attend_len(n, heads, hd)),
      o,
      [n, cols],
      [1, 0],
      heads,
      hd,
      group,
    );
  }

  /// `attend` of `rows` rows of queries, `stride` floats apart, each over the keys up to its own
  /// position: the last over keys 0..n, the one before over 0..n − 1 and so on (causal). `o` gets
  /// `[rows][heads · head_dim]`; n ≥ rows. The rows go in groups whose scratch fits `part`, of
  /// `len` ≥ `attend_len(n, ..)` floats: all at once in `rows · attend_len(n, ..)`.
  #[allow(clippy::too_many_arguments)]
  pub fn attend_rows(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    (part, len): (&Buffer, usize),
    o: &Buffer,
    [n, cols]: [usize; 2],
    [rows, stride]: [usize; 2],
    heads: usize,
    hd: usize,
    group: usize,
  ) {
    self.attend_rows_at(q, kv, 0, (part, len), o, [n, cols], [rows, stride], heads, hd, group);
  }

  /// Like [`attend_rows`](Self::attend_rows), reading from `kv[kv_off..]` inside a contiguous
  /// multi-lane KV cache.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn attend_rows_at(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    kv_off: usize,
    (part, len): (&Buffer, usize),
    o: &Buffer,
    [n, cols]: [usize; 2],
    [rows, stride]: [usize; 2],
    heads: usize,
    hd: usize,
    group: usize,
  ) {
    let scale = (1.0 / (hd as f32).sqrt()).to_bits();
    let k = self.gpu.decoder();
    if rows >= 16
      && hd <= 128
      && hd.is_multiple_of(8)
      && let Some(fc) = &k.flash_causal
    {
      let pos = n - rows;
      let params = [
        rows as u32,
        pos as u32,
        cols as u32,
        stride as u32,
        heads as u32,
        hd as u32,
        group as u32,
        scale,
        kv_off as u32,
      ];
      self.run(fc, &[q, kv, o], &params, [rows.div_ceil(32), heads, 1]);
      return;
    }
    let per = (len / attend_len(n, heads, hd)).max(1);
    for first in (0..rows).step_by(per) {
      let r = per.min(rows - first);
      // The group's last row reads the keys up to its own position.
      let keys = n + first + r - rows;
      let [n, c, g, f, s, ko] = [keys, cols, group, first, stride, kv_off].map(|v| v as u32);
      let params = [n, hd as u32, scale, c, g, f, s, ko];
      self.run(&k.attend, &[q, kv, part, o], &params, [keys.div_ceil(ATTEND_KEYS), heads, r]);
      // With one part per head `attend` writes o.
      if keys > ATTEND_KEYS {
        self.run(&k.combine, &[part, o], &params, [heads, r, 1]);
      }
    }
  }

  /// Attention of one query row `row` of `q` (`stride` floats per row) over keys `0..n` of the
  /// F16 cache `kv` of `cols` positions, into row `row` of `o`, through `part`
  /// (`attend_len(n, heads, hd)` floats): [`attend_rows`](Self::attend_rows) for one lane of a
  /// batch, whose query and output row are explicit.
  #[cfg(test)]
  #[allow(clippy::too_many_arguments)]
  pub fn attend_lane(
    &mut self,
    q: &Buffer,
    row: usize,
    kv: &Buffer,
    kv_off: usize,
    part: &Buffer,
    o: &Buffer,
    n: usize,
    cols: usize,
    heads: usize,
    hd: usize,
    group: usize,
    stride: usize,
  ) {
    let scale = (1.0 / (hd as f32).sqrt()).to_bits();
    let k = self.gpu.decoder();
    let params = [
      n as u32,
      hd as u32,
      scale,
      cols as u32,
      group as u32,
      row as u32,
      stride as u32,
      kv_off as u32,
    ];
    self.run(&k.attend, &[q, kv, part, o], &params, [n.div_ceil(ATTEND_KEYS), heads, 1]);
    if n > ATTEND_KEYS {
      self.run(&k.combine, &[part, o], &params, [heads, 1, 1]);
    }
  }

  /// Packs `rows` rows of `x` from float `src` on, `stride` floats apart, each K then V of `d`
  /// floats, into the F16 cache `y` of `cols` positions at positions `col..`. The cache holds K
  /// transposed (pair i of position j at word i·cols + j), then V by position (word d/2·cols +
  /// j·d/2 + i).
  #[allow(clippy::too_many_arguments)]
  pub fn pack(
    &mut self,
    x: &Buffer,
    [src, stride]: [usize; 2],
    y: &Buffer,
    rows: usize,
    d: usize,
    [cols, col]: [usize; 2],
  ) {
    self.pack_at(x, [src, stride], y, 0, rows, d, [cols, col]);
  }

  /// Like [`pack`](Self::pack), writing to `y[kv_off..]` inside a contiguous multi-lane KV cache.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn pack_at(
    &mut self,
    x: &Buffer,
    [src, stride]: [usize; 2],
    y: &Buffer,
    kv_off: usize,
    rows: usize,
    d: usize,
    [cols, col]: [usize; 2],
  ) {
    let params = [rows, d, 0, cols, col, src, stride, kv_off].map(|v| v as u32);
    let size =
      if rows == 1 { [d.div_ceil(256), 1, 1] } else { [rows.div_ceil(16), d.div_ceil(16), 1] };
    self.run(&self.gpu.decoder().pack, &[x, y], &params, size);
  }

  /// Batched Q/K RMSNorm + NeoX RoPE (in place on `qkv`) and F16 KV pack into contiguous
  /// `[batch][cols][kv]` cache `kv`, using per-lane `pos_buf[lane]` and `active_mask`. With
  /// `no_norm` (a model without learned Q/K head norms) the norms are skipped and the rope is
  /// interleaved: pairs `(2i, 2i + 1)` rotate instead of NeoX `(i, i + hd/2)`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q3b_qkv_norm_pack(
    &mut self,
    qkv: &Buffer,
    w: &Buffer,
    rope: &Buffer,
    kv: &Buffer,
    pos_buf: &Buffer,
    batch: usize,
    [heads, kv_heads, hd, rope_dim]: [usize; 4],
    eps: f32,
    [cols, stride]: [usize; 2],
    rope_first: bool,
    no_norm: bool,
    lane_map: u32,
  ) {
    let rope_param = (rope_dim as u32 & 0x3fffffff)
      | (if rope_first { 1 << 31 } else { 0 })
      | (if no_norm { 1 << 30 } else { 0 });
    let params = [
      heads as u32,
      kv_heads as u32,
      hd as u32,
      eps.to_bits(),
      cols as u32,
      stride as u32,
      lane_map,
      rope_param,
    ];
    self.run(
      &self.gpu.qwen3_batch().qkv_norm_pack_b,
      &[qkv, w, rope, kv, pos_buf],
      &params,
      [heads + 2 * kv_heads, batch, 1],
    );
  }

  /// GQA-paired batched attention over contiguous `[lanes][cols][kv]` F16 cache `kv` using
  /// per-lane `pos_buf[phys]` and packed 4-bit `lane_map` (`phys = (lane_map >> 4*compact) & 0xf`).
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q3b_attend(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    part: &Buffer,
    o: &Buffer,
    pos_buf: &Buffer,
    batch: usize,
    max_n: usize,
    [cols, heads, kv_heads, hd, stride]: [usize; 5],
    lane_map: u32,
  ) {
    let group = heads / kv_heads;
    let scale = (1.0 / (hd as f32).sqrt()).to_bits();
    // When `batch * kv_heads` already fills a 40-CU GPU, run `ceil(max_n / 256)` online-softmax
    // tiles per workgroup up to `8 * ATTEND_KEYS` (2048 keys, covering a full 60 s MOSS window)
    // so `parts == 1` (zero `combine_b` dispatches/barriers); beyond that use 4 tiles/wg.
    let tpw: usize = if max_n > ATTEND_KEYS && batch * kv_heads >= 40 {
      if max_n <= 8 * ATTEND_KEYS { max_n.div_ceil(ATTEND_KEYS) } else { 4 }
    } else {
      1
    };
    let part_keys = tpw * ATTEND_KEYS;
    let params = [
      max_n as u32,
      hd as u32,
      scale,
      cols as u32,
      group as u32,
      stride as u32,
      lane_map,
      (heads as u32) | ((tpw as u32) << 16),
    ];
    let k = self.gpu.qwen3_batch();
    self.run(
      &k.attend_b,
      &[q, kv, part, o, pos_buf],
      &params,
      [max_n.div_ceil(part_keys), kv_heads, batch],
    );
    if max_n > part_keys {
      assert!(max_n <= part_keys * 256, "qwen3 combine_b supports at most 256 parts");
      self.run(&k.combine_b, &[part, o], &params, [heads, batch, 1]);
    }
  }

  /// Quantizes `rows` of F32 K and V from `qkv` into `lane`'s per-32-element Q8_0 KV cache
  /// (`kv` + F16 block `scales`) at positions `pos..pos + rows`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q3b_pack_q8(
    &mut self,
    qkv: &Buffer,
    [src, stride]: [usize; 2],
    kv: &Buffer,
    scales: &Buffer,
    lane: usize,
    rows: usize,
    [cols, pos]: [usize; 2],
    [kv_heads, hd]: [usize; 2],
  ) {
    assert!(hd.is_multiple_of(32) && hd <= 128, "q3b_pack_q8 requires hd in {{32, 64, 96, 128}}");
    let sc_pairs = (hd / 32).div_ceil(2);
    let params = [
      rows as u32,
      kv_heads as u32,
      hd as u32,
      cols as u32,
      pos as u32,
      src as u32,
      stride as u32,
      lane as u32,
    ];
    self.run(
      &self.gpu.qwen3_batch().pack_q8_at,
      &[qkv, kv, scales],
      &params,
      [rows, 2 * kv_heads * sc_pairs, 1],
    );
  }

  /// Batched Q/K RMSNorm + NeoX RoPE (in place on `qkv`) and per-32-element Q8_0 KV pack into
  /// contiguous `kv` + F16 block `scales`. `no_norm` as in
  /// [`q3b_qkv_norm_pack`](Self::q3b_qkv_norm_pack).
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q3b_qkv_norm_pack_q8(
    &mut self,
    qkv: &Buffer,
    w: &Buffer,
    rope: &Buffer,
    kv: &Buffer,
    scales: &Buffer,
    pos_buf: &Buffer,
    batch: usize,
    [heads, kv_heads, hd, rope_dim]: [usize; 4],
    eps: f32,
    [cols, stride]: [usize; 2],
    rope_first: bool,
    no_norm: bool,
    lane_map: u32,
  ) {
    assert!(
      hd.is_multiple_of(32) && hd <= 128,
      "q3b_qkv_norm_pack_q8 requires hd in {{32, 64, 96, 128}}"
    );
    let rope_param = (rope_dim as u32 & 0x3fffffff)
      | (if rope_first { 1 << 31 } else { 0 })
      | (if no_norm { 1 << 30 } else { 0 });
    let params = [
      heads as u32,
      kv_heads as u32,
      hd as u32,
      eps.to_bits(),
      cols as u32,
      stride as u32,
      lane_map,
      rope_param,
    ];
    self.run(
      &self.gpu.qwen3_batch().qkv_norm_pack_b_q8,
      &[qkv, w, rope, kv, pos_buf, scales],
      &params,
      [heads + 2 * kv_heads, batch, 1],
    );
  }

  /// GQA-paired batched attention over per-32-element Q8_0 KV cache (`kv` + F16 block `scales`).
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q3b_attend_q8(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    scales: &Buffer,
    part: &Buffer,
    o: &Buffer,
    pos_buf: &Buffer,
    batch: usize,
    max_n: usize,
    [cols, heads, kv_heads, hd, stride]: [usize; 5],
    lane_map: u32,
  ) {
    assert!(hd.is_multiple_of(32) && hd <= 128, "q3b_attend_q8 requires hd in {{32, 64, 96, 128}}");
    let group = heads / kv_heads;
    let scale = (1.0 / (hd as f32).sqrt()).to_bits();
    let tpw: usize = if max_n > ATTEND_KEYS && batch * kv_heads >= 40 {
      if max_n <= 8 * ATTEND_KEYS { max_n.div_ceil(ATTEND_KEYS) } else { 4 }
    } else {
      1
    };
    let part_keys = tpw * ATTEND_KEYS;
    let params = [
      max_n as u32,
      hd as u32,
      scale,
      cols as u32,
      group as u32,
      stride as u32,
      lane_map,
      (heads as u32) | ((tpw as u32) << 16),
    ];
    let k = self.gpu.qwen3_batch();
    self.run(
      &k.attend_b_q8,
      &[q, kv, part, o, pos_buf, scales],
      &params,
      [max_n.div_ceil(part_keys), kv_heads, batch],
    );
    if max_n > part_keys {
      assert!(max_n <= part_keys * 256, "qwen3 combine_b supports at most 256 parts");
      self.run(&k.combine_b, &[part, o], &params, [heads, batch, 1]);
    }
  }

  /// Columns for a conv1d with `[kernel, stride, pad]` over `x` `[t][ch]`, rows of `ch · kernel`
  /// padded with zeros to a multiple of 32.
  pub fn im2col(&mut self, x: &Buffer, col: &Buffer, t: usize, ch: usize, conv: [usize; 3]) {
    let [kernel, stride, pad] = conv;
    let rows = (t + 2 * pad - kernel) / stride + 1;
    let params = [t, ch, 0, 0, kernel, 0, stride, pad].map(|v| v as u32);
    let width = (ch * kernel).next_multiple_of(32);
    self.run(&self.gpu.kernels.im2col, &[x, col], &params, [width.div_ceil(256), rows, 1]);
  }

  /// Conformer conv module between the pointwise convs: GLU, depthwise conv (odd `kernel`,
  /// centred) + bias, `norm`, SiLU. `h` is `[t][2·ch]`, `y` is `[t][ch]`.
  #[allow(clippy::too_many_arguments)]
  pub fn conv_glu(
    &mut self,
    h: &Buffer,
    dw: &Channels,
    kernel: usize,
    n: &Channels,
    norm: ConvNorm,
    y: &Buffer,
    t: usize,
    ch: usize,
  ) {
    let gpu = self.gpu;
    let buffers = [h, &dw.w, &dw.b, &n.w, &n.b, y];
    let layer_norm = (norm == ConvNorm::LayerNorm) as u32;
    let params = [t as u32, ch as u32, 0, 0, kernel as u32, layer_norm];
    match &gpu.fast.conv_glu {
      Some(k) => self.run(k, &buffers, &params, [t.div_ceil(4), 1, 1]),
      None => self.run(&gpu.kernels.conv_glu, &buffers, &params, [t, 1, 1]),
    }
  }

  /// Multi-head attention over `qk` `[t][q | k]` and `v` `[t][heads · head_dim]` into `o`, or
  /// without `v` over `qk` `[t][q | k | v]`. With relative positions `pos`, the projected positions
  /// `[pos_rows(t)][heads · head_dim]` (row r is position t + 15 − r), it is over `qk`
  /// `[t][q + u | k | v | q + v]` (no `v`): score (i, j) is then `((q + u)_i·k_j + (q + v)_i·pos[j
  /// − i + t + 15]) / √head_dim`. `s` holds `scores_len` floats. Apple's fast path reads rows of
  /// `qk` and `v` up to `t` rounded up to 64, which must be finite, and with heads of 4·(2k + 1)
  /// dims 4 floats past the last row of `v`.
  #[allow(clippy::too_many_arguments)]
  pub fn attention(
    &mut self,
    qk: &Buffer,
    v: Option<&Buffer>,
    pos: Option<&Buffer>,
    s: &Buffer,
    o: &Buffer,
    t: usize,
    heads: usize,
    head_dim: usize,
  ) {
    let ch = (heads * head_dim) as u32;
    // attention.wgsl's params: stride, v_stride, v_offset and relative after t, ch, head_dim and
    // the scale.
    let (v, [a, b, c, d]) = match (v, pos) {
      (Some(v), _) => (v, [2 * ch, ch, 0, 0]),
      (None, None) => (qk, [3 * ch, 3 * ch, 2 * ch, 0]),
      (None, Some(_)) => (qk, [4 * ch, 4 * ch, 2 * ch, 1]),
    };
    let scale = (1.0 / (head_dim as f32).sqrt()).to_bits();
    let params = [t as u32, ch, head_dim as u32, scale, a, b, c, d];
    let pos = pos.unwrap_or(qk);
    if let Some((tier, k)) = self.gpu.flash(head_dim, d == 1) {
      let buffers: &[&Buffer] = if d == 1 { &[qk, v, pos, o] } else { &[qk, v, o] };
      let blocks = if d == 1 { 1 } else { head_dim.div_ceil(64) };
      let size = [t.div_ceil(tier.queries(d == 1)), heads, blocks];
      return self.run(k, buffers, &params[..7 + d as usize], size);
    }
    let (k, tiles) = (&self.gpu.kernels, t.div_ceil(16));
    if Gpu::portable_flash(head_dim, d == 1) {
      let (k, buffers) = if d == 1 { (&k.relative, [qk, pos, o]) } else { (&k.flash, [qk, v, o]) };
      return self.run(k, &buffers, &params[..7], [t.div_ceil(32), heads, 1]);
    }
    self.run(&k.scores, &[qk, pos, s], &params, [tiles, tiles, heads]);
    self.run(&k.softmax, &[s], &params[..1], [t, heads, 1]);
    self.run(&k.values, &[s, v, o], &params, [tiles, heads, 1]);
  }

  /// Self-attention of `chunks` independent sequences of `t` frames stacked in `qk`
  /// `[chunks*t][3*ch]` into `o` `[chunks*t][ch]`. Requires `gpu.supports_batched_attention`.
  pub fn attention_batched(
    &mut self,
    qk: &Buffer,
    o: &Buffer,
    t: usize,
    chunks: usize,
    heads: usize,
    head_dim: usize,
  ) {
    let ch = (heads * head_dim) as u32;
    let scale = (1.0 / (head_dim as f32).sqrt()).to_bits();
    let params = [t as u32, ch, head_dim as u32, scale, 3 * ch, 3 * ch, 2 * ch];
    let (tier, k) =
      self.gpu.flash(head_dim, false).expect("attention_batched requires Subgroup flash");
    self.run(k, &[qk, qk, o], &params, [t.div_ceil(tier.queries(false)), heads, chunks]);
  }

  /// Depthwise 3×3 conv, stride 2, padding 1, + bias (weight `[9][ch]`) over the image
  /// `[t][f][ch]` into output rows t0..t0 + rows of `y` `[⌈t/2⌉][⌈f/2⌉][ch]`; `x` holds the
  /// image's rows from 2·t0 − 1 on. With `first` the image is ReLU(`first` + bias), or SiLU with
  /// its `true`, a 3×3 stride-2 conv from the one-channel image `x` `[t][f]` to ch channels that
  /// is never stored, and `y` gets `rows` rows of `[⌈f/4⌉][ch]`, the output rows from 2·t0 − 1 on,
  /// those from ⌈t/4⌉ on zero.
  #[allow(clippy::too_many_arguments)]
  pub fn depthwise(
    &mut self,
    x: &Buffer,
    first: Option<(&Channels, bool)>,
    dw: &Channels,
    y: &Buffer,
    image: [usize; 3],
    t0: usize,
    rows: usize,
  ) {
    let k = &self.gpu.kernels;
    let [t, f, ch] = image.map(|v| v as u32);
    match first {
      None => {
        let params = [t, f, ch, t0 as u32];
        self.run(&k.depthwise, &[x, &dw.w, &dw.b, y], &params, [half(image[1]), rows, 1])
      }
      Some((c, silu)) => {
        let params = [t, f, ch, t0 as u32, silu as u32];
        let buffers = [x, &dw.w, &dw.b, y, &c.w, &c.b];
        self.run(&k.first_depthwise, &buffers, &params, [half(half(image[1])), rows, 1]);
      }
    }
  }

  /// Rotary embedding in place over `rows` rows `[q | k | v]` of `heads` heads of `hd`, at
  /// positions `pos..`: in q's and k's heads, for 2i < `rot`, the pairs (2i, 2i + 1) rotate, or
  /// with `neox` the pairs (i, i + `rot` / 2). The table holds per position `rot` / 2 cosines, then
  /// as many sines.
  pub fn rope(
    &mut self,
    table: &Buffer,
    qkv: &Buffer,
    rows: usize,
    pos: usize,
    shape: [usize; 3],
    neox: bool,
  ) {
    let [heads, hd, rot] = shape;
    let params =
      [rows, 3 * heads * hd, hd, 0, rot, neox as usize, 2 * heads, pos].map(|v| v as u32);
    let size = [(heads * rot).div_ceil(256), rows, 1];
    self.run(&self.gpu.kernels.rope, &[table, qkv], &params, size);
  }

  /// GroupNorm with one group, in place over `x` `[t][ch]`: normalized over all its values, then
  /// times `n.w` and plus `n.b` per channel.
  pub fn group_norm(&mut self, x: &Buffer, n: &Channels, t: usize, ch: usize, eps: f32) {
    let params = [t as u32, ch as u32, 0, eps.to_bits()];
    self.run(&self.gpu.kernels.group_norm, &[x, &n.w, &n.b], &params, [1, 1, 1]);
  }

  /// SwiGLU in place over one row `h` `[x | gate]` of 2·`ch`: `h[..ch]` = SiLU(gate) · x.
  pub fn swiglu(&mut self, h: &Buffer, ch: usize) {
    self.run(&self.gpu.kernels.swiglu, &[h], &[0, ch as u32], [ch.div_ceil(256), 1, 1]);
  }

  /// ReLU in place over `x[..n]`.
  pub fn relu(&mut self, x: &Buffer, n: usize) {
    self.run(&self.gpu.kernels.relu, &[x], &[n as u32], [n.div_ceil(256), 1, 1]);
  }

  /// The index of the largest of `x[..n]` (the lowest on a tie), as the bits of `out[i]`.
  pub fn argmax(&mut self, x: &Buffer, (out, i): (&Buffer, usize), n: usize) {
    self.argmax_at(x, 0, (out, i), n);
  }

  /// [`argmax`](Self::argmax) of `x[offset..offset + n]`, a batch's lane of logits.
  pub fn argmax_at(&mut self, x: &Buffer, offset: usize, (out, i): (&Buffer, usize), n: usize) {
    if n > 4096 {
      let part = &self.gpu.argmax_part;
      let params = [n as u32, 0, offset as u32];
      self.run(&self.gpu.kernels.argmax_part, &[x, part], &params, [64, 1, 1]);
      self.run(&self.gpu.kernels.argmax_merge, &[part, out], &[0, i as u32], [1, 1, 1]);
    } else {
      let params = [n as u32, i as u32, offset as u32];
      self.run(&self.gpu.kernels.argmax, &[x, out], &params, [1, 1, 1]);
    }
  }

  /// Columns of a 3×3 conv with `stride` over `x` `[t][f][ch]` (pixels `cs` floats apart: a GEMM's
  /// output width), `pt` zero frames before and `pb` after, `pf` bands on both sides: rows
  /// `[t'][f']` of `ch · 9` (column c·9 + 3a + b, a over t and b over f; c·9 + 3b + a with
  /// `transposed`, a PyTorch weight over `[f][t]` images), padded with zeros to a multiple of 32 as
  /// `Gpu::conv` pads W. `images` `[first, n]`: `x` holds images one after another and the n from
  /// image `first` on are each padded on their own, their rows one after another. Returns `[t',
  /// f']`.
  #[allow(clippy::too_many_arguments)]
  pub fn im2col2d(
    &mut self,
    x: &Buffer,
    col: &Buffer,
    [t, f, ch, cs]: [usize; 4],
    stride: usize,
    [pt, pb, pf]: [usize; 3],
    [first, n]: [usize; 2],
    transposed: bool,
  ) -> [usize; 2] {
    let to = (t + pt + pb - 3) / stride + 1;
    let fo = (f + 2 * pf - 3) / stride + 1;
    let width = (ch * 9).next_multiple_of(32);
    let e = pt | pf << 8 | (transposed as usize) << 15 | first << 16;
    let params = [t, f, ch, stride, e, cs, fo, width].map(|v| v as u32);
    let size = [(fo * width).div_ceil(256), to, n];
    self.run(&self.gpu.zap().im2col2d, &[x, col], &params, size);
    [to, fo]
  }

  /// The causal depthwise 3×3 conv of GigaAM's ConvNeXt block (2 frames before, 1 band each
  /// side) + bias over `x` `[t][f][ch]` into `y`; `dw` holds the taps `[ch][3][3]`.
  pub fn dw2d(&mut self, x: &Buffer, dw: &Channels, y: &Buffer, [t, f, ch]: [usize; 3]) {
    let params = [t, f, ch].map(|v| v as u32);
    self.run(&self.gpu.zap().dw2d, &[x, &dw.w, &dw.b, y], &params, [(f * ch).div_ceil(256), t, 1]);
  }

  /// RMS norm over `rows` rows of `cols`: `x · n.w / √(mean(x²) + eps)` into `y`, and the rows
  /// copied to `copy`.
  #[allow(clippy::too_many_arguments)]
  pub fn rms_norm(
    &mut self,
    x: &Buffer,
    n: &Channels,
    y: &Buffer,
    copy: Option<&Buffer>,
    rows: usize,
    cols: usize,
    eps: f32,
  ) {
    let params = [cols as u32, eps.to_bits(), copy.is_some() as u32];
    if copy.is_none() && cols.is_multiple_of(4) && cols <= 2048 {
      self.run(&self.gpu.zap().rms_norm_row, &[x, &n.w, y], &params, [rows, 1, 1]);
      return;
    }
    let c = copy.unwrap_or(&self.gpu.spare);
    self.run(&self.gpu.zap().rms_norm, &[x, &n.w, y, c], &params, [rows, 1, 1]);
  }

  /// A Zapformer layer's end in place over its input `x`: `x = RMS(x + ¼(y − x))·n.w + n.b`,
  /// then `bypass += alpha · x`.
  #[allow(clippy::too_many_arguments)]
  pub fn mix_norm(
    &mut self,
    x: &Buffer,
    y: &Buffer,
    n: &Channels,
    bypass: &Buffer,
    alpha: f32,
    rows: usize,
    cols: usize,
  ) {
    let params = [cols as u32, alpha.to_bits()];
    self.run(&self.gpu.zap().mix_norm, &[x, y, &n.w, &n.b, bypass], &params, [rows, 1, 1]);
  }

  /// `o[r][c] = x[r][ox + c] · sigmoid(g[r][og + c])` for `rows` rows and `cols` columns, rows of
  /// `x`, `g` and `o` `[sx, sg, so]` floats apart.
  #[allow(clippy::too_many_arguments)]
  pub fn gate(
    &mut self,
    (x, ox): (&Buffer, usize),
    (g, og): (&Buffer, usize),
    o: &Buffer,
    [sx, sg, so]: [usize; 3],
    rows: usize,
    cols: usize,
  ) {
    let params = [cols, sx, ox, sg, og, so].map(|v| v as u32);
    self.run(&self.gpu.zap().gate, &[x, g, o], &params, [cols.div_ceil(256), rows, 1]);
  }

  /// `m[c] = w.w[c] · mean(a[..rows][c])`, rows of `a` `stride` floats apart.
  pub fn col_mean(
    &mut self,
    a: &Buffer,
    w: &Channels,
    m: &Buffer,
    rows: usize,
    cols: usize,
    stride: usize,
  ) {
    let params = [rows, cols, stride].map(|v| v as u32);
    self.run(&self.gpu.zap().col_mean, &[a, &w.w, m], &params, [cols.div_ceil(64), 1, 1]);
  }

  /// GigaAM's Zapformer conv module between its linear layers over `a` `[t][x | gate]` of 2·`ch`:
  /// `act((dw(x) + dw.b + m) · sigmoid(gate))` into `z` `[t][ch]`, the taps `[kernel][ch]`
  /// centred; `act` 0: SiLU, 1: SwishR, 2: SwishL.
  #[allow(clippy::too_many_arguments)]
  pub fn zap_conv(
    &mut self,
    a: &Buffer,
    dw: &Channels,
    m: &Buffer,
    z: &Buffer,
    t: usize,
    ch: usize,
    kernel: usize,
    act: u32,
  ) {
    let params = [t as u32, ch as u32, kernel as u32, act];
    self.run(&self.gpu.zap().conv, &[a, &dw.w, &dw.b, m, z], &params, [ch.div_ceil(256), t, 1]);
  }

  /// `x = s1 · h`, then `h = s0 · h`, over `n` floats.
  pub fn scale2(&mut self, h: &Buffer, x: &Buffer, n: usize, s0: f32, s1: f32) {
    let params = [n as u32, s0.to_bits(), s1.to_bits()];
    let groups = n.div_ceil(256);
    let size = [groups.min(65535), groups.div_ceil(65535), 1];
    self.run(&self.gpu.zap().scale2, &[h, x], &params, size);
  }

  /// Zeros `x[start..start + n]`.
  pub fn zero(&mut self, x: &Buffer, start: usize, n: usize) {
    let params = [start as u32, n as u32];
    self.run(&self.gpu.zap().zero, &[x], &params, [n.div_ceil(256).max(1), 1, 1]);
  }

  /// `o[r][i] = gelu(a[r][i]) · b[r · stride + off + i]` for `rows` rows of `n` columns.
  pub(crate) fn g4_gelu_mul(
    &mut self,
    a: &Buffer,
    b: &Buffer,
    o: &Buffer,
    (rows, n): (usize, usize),
    (stride, off): (usize, usize),
  ) {
    let p = [n as u32, stride as u32, off as u32, 0, 0, 0, 0, 0];
    self.run(&self.gpu.gemma4().gelu_mul, &[a, b, o], &p, [n.div_ceil(256), rows, 1]);
  }

  /// `o = (ctx + tok · tok_scale) · scale` over `n` floats.
  pub(crate) fn g4_ple(
    &mut self,
    ctx: &Buffer,
    tok: &Buffer,
    o: &Buffer,
    n: usize,
    (tok_scale, scale): (f32, f32),
  ) {
    let p = [n as u32, tok_scale.to_bits(), scale.to_bits(), 0, 0, 0, 0, 0];
    let groups = n.div_ceil(256);
    let size = [groups.min(65535), groups.div_ceil(65535), 1];
    self.run(&self.gpu.gemma4().ple, &[ctx, tok, o], &p, size);
  }

  /// `o = cap · tanh((a + zero) / cap)` over `n` floats: the final logit softcap.
  #[allow(dead_code)]
  pub(crate) fn g4_softcap(&mut self, a: &Buffer, zero: &Buffer, o: &Buffer, n: usize, cap: f32) {
    let p = [n as u32, cap.to_bits(), 0, 0, 0, 0, 0, 0];
    self.run(&self.gpu.gemma4().softcap, &[a, zero, o], &p, [n.div_ceil(256), 1, 1]);
  }

  /// `dst = (x + scale · rms_norm(out, n))` over `rows` rows of `cols` floats, the residual add
  /// after a post-norm with an optional output scale.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn g4_rms_add_scale(
    &mut self,
    out: &Buffer,
    n: &Channels,
    x: &Buffer,
    dst: &Buffer,
    rows: usize,
    cols: usize,
    eps: f32,
    scale: f32,
  ) {
    let p = [cols as u32, rows as u32, scale.to_bits(), eps.to_bits(), 0, 0, 0, 0];
    self.run(&self.gpu.gemma4().rms_add_scale, &[out, &n.w, x, dst], &p, [rows, 1, 1]);
  }

  /// Packs `rows` f32 rows of `src` (`len` floats each) as F16 pairs into `dst` from row `at`:
  /// the packed K/V cache, two halves per word.
  pub(crate) fn g4_pack(&mut self, src: &Buffer, dst: &Buffer, len: usize, rows: usize, at: usize) {
    let pairs = len / 2;
    let p = [pairs as u32, len as u32, at as u32, 0, 0, 0, 0, 0];
    self.run(&self.gpu.gemma4().pack, &[src, dst], &p, [pairs.div_ceil(256), rows, 1]);
  }

  /// Causal attention of `rows` query rows over the F16-packed caches `k` and `v` of `cols`
  /// positions, `window` keys at most (0: all), one workgroup per (head, row); row `r` sits at
  /// position `pos + r`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn g4_attend(
    &mut self,
    q: &Buffer,
    k: &Buffer,
    v: &Buffer,
    o: &Buffer,
    [heads, kv_heads, hd]: [usize; 3],
    cols: usize,
    pos: usize,
    window: usize,
    rows: usize,
  ) {
    assert!(hd <= G4_MAX_HEAD, "g4_attend_rows supports head_dim <= {G4_MAX_HEAD}, got {hd}");
    let p =
      [hd as u32, heads as u32, kv_heads as u32, cols as u32, pos as u32, window as u32, 0, 0];
    self.run(&self.gpu.gemma4().attend, &[q, k, v, o], &p, [heads, rows, 1]);
  }

  /// Interleaved rotary embedding in place over the first `heads` heads of `hd` of `rows` rows of
  /// `x`, `stride` floats apart: pairs (2i, 2i + 1) rotate by the table's per-position `hd` / 2
  /// cosines, then as many sines.
  pub fn rope_pairs(
    &mut self,
    table: &Buffer,
    x: &Buffer,
    rows: usize,
    stride: usize,
    heads: usize,
    hd: usize,
  ) {
    let params = [stride, hd, heads].map(|v| v as u32);
    self.run(&self.gpu.zap().rope, &[table, x], &params, [(heads * hd / 2).div_ceil(256), rows, 1]);
  }

  /// The RMS norm of each attention head in place, `x · w / √(mean(x²) + eps)` over its `hd`
  /// values with `w` from `w[offset..]`: `heads` heads from float `first` of each of `rows` rows
  /// `stride` floats apart. With `rope` (a table and the first row's position) the pairs (i, i +
  /// hd/2) then rotate as GPT-NeoX does, the table holding per position hd/2 cosines, then as
  /// many sines.
  #[allow(clippy::too_many_arguments)]
  pub fn head_norm(
    &mut self,
    x: &Buffer,
    (w, offset): (&Buffer, usize),
    rows: usize,
    [stride, first, heads, hd]: [usize; 4],
    eps: f32,
    rope: Option<(&Buffer, usize)>,
  ) {
    self.head_norms(x, (w, offset), rows, [stride, first, heads, hd], usize::MAX, eps, rope);
  }

  /// `head_norm` of q's `heads` heads from float 0 of each row with `w[..hd]`, and of k's
  /// `kv_heads` right after them with `w[hd..]`, in one dispatch.
  #[allow(clippy::too_many_arguments)]
  pub fn qk_norm(
    &mut self,
    x: &Buffer,
    w: &Buffer,
    rows: usize,
    dims: [usize; 4],
    eps: f32,
    rope: Option<(&Buffer, usize)>,
  ) {
    self.qk_norm_order(x, w, rows, dims, eps, rope, false);
  }

  /// Like [`qk_norm`](Self::qk_norm), applying RoPE before the learned norm weights when
  /// `rope_first` is true.
  #[allow(clippy::too_many_arguments)]
  pub fn qk_norm_order(
    &mut self,
    x: &Buffer,
    w: &Buffer,
    rows: usize,
    [stride, heads, kv_heads, hd]: [usize; 4],
    eps: f32,
    rope: Option<(&Buffer, usize)>,
    rope_first: bool,
  ) {
    self.head_norms_order(
      x,
      (w, 0),
      rows,
      [stride, 0, heads + kv_heads, hd],
      heads,
      eps,
      rope,
      rope_first,
    );
  }

  /// Rotary embedding in place over `heads` heads of `hd` from float `first` of each of `rows`
  /// rows `stride` floats apart, at the positions `pos..`, for a model whose heads have no learned
  /// norm. The pairs (i, i + hd / 2) rotate by the table's per-position hd / 2 cosines, then as
  /// many sines.
  pub fn rope_heads(
    &mut self,
    x: &Buffer,
    rows: usize,
    [stride, first, heads, hd]: [usize; 4],
    (table, pos): (&Buffer, usize),
  ) {
    let params = [stride, first, hd, 0, 0, pos, 3, u32::MAX as usize].map(|v| v as u32);
    self.run(&self.gpu.cohere().head_norm, &[x, table, table], &params, [heads, rows, 1]);
  }

  /// [`qk_norm_order`](Self::qk_norm_order) of one row `row` of a batch's `x`, whose rows are
  /// `stride` floats apart, at the position `rope.1`.
  #[cfg(test)]
  #[allow(clippy::too_many_arguments)]
  pub fn qk_norm_lane(
    &mut self,
    x: &Buffer,
    w: &Buffer,
    row: usize,
    [stride, heads, kv_heads, hd]: [usize; 4],
    eps: f32,
    rope: (&Buffer, usize),
    rope_first: bool,
  ) {
    self.head_norms_order(
      x,
      (w, 0),
      1,
      [stride, row * stride, heads + kv_heads, hd],
      heads,
      eps,
      Some(rope),
      rope_first,
    );
  }

  /// `head_norm` with the norm at `offset + hd` from head `split` on.
  #[allow(clippy::too_many_arguments)]
  fn head_norms(
    &mut self,
    x: &Buffer,
    (w, offset): (&Buffer, usize),
    rows: usize,
    dims: [usize; 4],
    split: usize,
    eps: f32,
    rope: Option<(&Buffer, usize)>,
  ) {
    self.head_norms_order(x, (w, offset), rows, dims, split, eps, rope, false);
  }

  #[allow(clippy::too_many_arguments)]
  fn head_norms_order(
    &mut self,
    x: &Buffer,
    (w, offset): (&Buffer, usize),
    rows: usize,
    [stride, first, heads, hd]: [usize; 4],
    split: usize,
    eps: f32,
    rope: Option<(&Buffer, usize)>,
    rope_first: bool,
  ) {
    let (table, pos) = rope.unwrap_or((w, 0));
    let rotate = match (rope.is_some(), rope_first) {
      (false, _) => 0,
      (true, false) => 1,
      (true, true) => 2,
    };
    let params = [
      stride,
      first,
      hd,
      eps.to_bits() as usize,
      offset,
      pos,
      rotate,
      split.min(u32::MAX as usize),
    ]
    .map(|v| v as u32);
    self.run(&self.gpu.cohere().head_norm, &[x, w, table], &params, [heads, rows, 1]);
  }

  /// Like [`qkv_norm_pack_order`](Self::qkv_norm_pack_order), with norm before RoPE.
  #[allow(dead_code, clippy::too_many_arguments)]
  pub fn qkv_norm_pack(
    &mut self,
    qkv: &Buffer,
    w: &Buffer,
    table: &Buffer,
    cache: &Buffer,
    dims: [usize; 3],
    eps: f32,
    pos_cols: [usize; 2],
  ) {
    self.qkv_norm_pack_order(qkv, w, table, cache, dims, eps, pos_cols, false);
  }

  /// Like [`qkv_norm_pack`](Self::qkv_norm_pack), applying RoPE before learned norm weights when
  /// `rope_first` is true.
  #[allow(clippy::too_many_arguments)]
  pub fn qkv_norm_pack_order(
    &mut self,
    qkv: &Buffer,
    w: &Buffer,
    table: &Buffer,
    cache: &Buffer,
    [heads, kv_heads, hd]: [usize; 3],
    eps: f32,
    [cols, pos]: [usize; 2],
    rope_first: bool,
  ) {
    let params = [heads, kv_heads, hd, eps.to_bits() as usize, cols, pos, usize::from(rope_first)]
      .map(|v| v as u32);
    self.run(
      &self.gpu.cohere().qkv_norm_pack,
      &[qkv, w, table, cache],
      &params,
      [heads + 2 * kv_heads, 1, 1],
    );
  }

  /// [`qkv_norm_pack_order`](Self::qkv_norm_pack_order) for a model whose heads have no learned
  /// norm: rotates q in place and k into the cache, and packs k and v into the F16 cache, at
  /// `pos`.
  pub fn qkv_rope_pack_order(
    &mut self,
    qkv: &Buffer,
    table: &Buffer,
    cache: &Buffer,
    [heads, kv_heads, hd]: [usize; 3],
    [cols, pos]: [usize; 2],
  ) {
    let params = [heads, kv_heads, hd, 0, cols, pos, 0, 1].map(|v| v as u32);
    self.run(
      &self.gpu.cohere().qkv_norm_pack,
      &[qkv, table, table, cache],
      &params,
      [heads + 2 * kv_heads, 1, 1],
    );
  }

  /// SwiGLU over `rows` rows of `h` `[x | gate]` 2·`ch` wide: `y` `[rows][ch]` = SiLU(gate) · x.
  pub fn swiglu_rows(&mut self, h: &Buffer, y: &Buffer, rows: usize, ch: usize) {
    self.swiglu_rows_layout(h, y, rows, ch, false);
  }

  /// Like [`swiglu_rows`](Self::swiglu_rows), with `interleaved = true` for `[x0, gate0, ...]` rows.
  pub fn swiglu_rows_layout(
    &mut self,
    h: &Buffer,
    y: &Buffer,
    rows: usize,
    ch: usize,
    interleaved: bool,
  ) {
    let k = &self.gpu.cohere().swiglu_rows;
    self.run(k, &[h, y], &[ch as u32, interleaved as u32], [ch.div_ceil(256), rows, 1]);
  }

  /// `x` `[t][f][ch]` to `y` `[t][ch · f]` from row `row` on, channel-major.
  pub fn flatten(&mut self, x: &Buffer, (y, row): (&Buffer, usize), t: usize, f: usize, ch: usize) {
    let k = &self.gpu.kernels.flatten;
    self.run(k, &[x, y], &[t, f, ch, row].map(|v| v as u32), [t, 1, 1]);
  }

  /// Causal depthwise conv1d + SiLU over the first `conv_dim` channels of `input`
  /// (`[rows][in_stride]`), updating `state` (`[conv_dim][conv_k - 1]`) and writing `out`
  /// (`[rows][conv_dim]`).
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_conv_silu(
    &mut self,
    input: &Buffer,
    weight: &Buffer,
    state: &Buffer,
    out: &Buffer,
    rows: usize,
    conv_dim: usize,
    conv_k: usize,
    in_stride: usize,
  ) {
    self
      .q35_conv_silu_at(input, weight, state, out, rows, conv_dim, conv_k, in_stride, 0, 0, false);
  }

  /// Like [`q35_conv_silu`](Self::q35_conv_silu) starting at packed row `start_row` and flat
  /// `state[state_off..]`, optionally resetting the initial state to zeros in registers.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_conv_silu_at(
    &mut self,
    input: &Buffer,
    weight: &Buffer,
    state: &Buffer,
    out: &Buffer,
    rows: usize,
    conv_dim: usize,
    conv_k: usize,
    in_stride: usize,
    start_row: usize,
    state_off: usize,
    reset: bool,
  ) {
    let params = [
      rows as u32,
      conv_dim as u32,
      conv_k as u32,
      in_stride as u32,
      start_row as u32,
      state_off as u32,
      reset as u32,
      0,
    ];
    self.run(
      &self.gpu.qwen35().conv_silu,
      &[input, weight, state, out],
      &params,
      [conv_dim.div_ceil(256), 1, 1],
    );
  }

  /// L2-normalizes Q and K heads in `qkv` and computes `g` and `beta` in place in `ba` at column
  /// offset `0`.
  #[cfg(test)]
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_gdn_prep(
    &mut self,
    qkv: &Buffer,
    ba: &Buffer,
    dt_a: &Buffer,
    rows: usize,
    [conv_dim, num_k_heads, head_k_dim, num_v_heads, ba_stride]: [usize; 5],
    eps: f32,
  ) {
    self.q35_gdn_prep_at(
      qkv,
      ba,
      dt_a,
      rows,
      [conv_dim, num_k_heads, head_k_dim, num_v_heads, ba_stride, 0],
      eps,
    );
  }

  /// Like [`q35_gdn_prep`](Self::q35_gdn_prep) reading/writing `alpha` and `beta` at column
  /// offset `ba_off` inside `ba` (for example stacked at the tail of `qkvz`).
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_gdn_prep_at(
    &mut self,
    qkv: &Buffer,
    ba: &Buffer,
    dt_a: &Buffer,
    rows: usize,
    [conv_dim, num_k_heads, head_k_dim, num_v_heads, ba_stride, ba_off]: [usize; 6],
    eps: f32,
  ) {
    let params = [
      conv_dim as u32,
      num_k_heads as u32,
      head_k_dim as u32,
      num_v_heads as u32,
      ba_stride as u32,
      eps.to_bits(),
      ba_off as u32,
      0,
    ];
    self.run(
      &self.gpu.qwen35().gdn_prep,
      &[qkv, ba, dt_a],
      &params,
      [2 * num_k_heads + 1, rows, 1],
    );
  }

  /// Gated DeltaNet recurrence over `rows` tokens, updating `state` (`[H_v][S_v][S_k]`) and
  /// writing `out` (`[rows][H_v * S_v]`).
  #[cfg(test)]
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_gdn_recur(
    &mut self,
    qkv: &Buffer,
    ba: &Buffer,
    state: &Buffer,
    out: &Buffer,
    rows: usize,
    [conv_dim, num_k_heads, head_dim, num_v_heads, ba_stride]: [usize; 5],
  ) {
    self.q35_gdn_recur_at(
      qkv,
      ba,
      state,
      out,
      rows,
      [conv_dim, num_k_heads, head_dim, num_v_heads, ba_stride, 0],
      0,
      0,
      false,
    );
  }

  /// Like [`q35_gdn_recur`](Self::q35_gdn_recur) over packed rows `start_row..start_row + rows`
  /// into flat batch `state` slot `lane`, reading `g`/`beta` at `ba_off` and optionally resetting
  /// initial state to zeros.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_gdn_recur_at(
    &mut self,
    qkv: &Buffer,
    ba: &Buffer,
    state: &Buffer,
    out: &Buffer,
    rows: usize,
    [conv_dim, num_k_heads, head_dim, num_v_heads, ba_stride, ba_off]: [usize; 6],
    start_row: usize,
    lane: usize,
    reset: bool,
  ) {
    let scale = (1.0 / (head_dim as f32).sqrt()).to_bits();
    let params = [
      (rows as u32 & 0x7fffffff) | if reset { 1 << 31 } else { 0 },
      conv_dim as u32,
      num_k_heads as u32,
      head_dim as u32,
      (num_v_heads as u32) | ((lane as u32) << 16),
      (ba_stride as u32) | ((ba_off as u32) << 16),
      scale,
      start_row as u32,
    ];
    self.run(
      &self.gpu.qwen35().gdn_recur,
      &[qkv, ba, state, out],
      &params,
      [head_dim, num_v_heads, 1],
    );
  }

  /// Per-head gated RMSNorm in place on `x` (`[rows][num_v_heads * head_v_dim]`) using `z` from
  /// `qkvz` at offset `conv_dim` and `weight` (`[head_v_dim]`).
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_norm_gated(
    &mut self,
    x: &Buffer,
    qkvz: &Buffer,
    weight: &Buffer,
    rows: usize,
    [num_v_heads, head_v_dim, qkvz_stride, conv_dim]: [usize; 4],
    eps: f32,
  ) {
    let params = [
      num_v_heads as u32,
      head_v_dim as u32,
      qkvz_stride as u32,
      conv_dim as u32,
      eps.to_bits(),
      0,
      0,
      0,
    ];
    self.run(&self.gpu.qwen35().norm_gated, &[x, qkvz, weight], &params, [num_v_heads, rows, 1]);
  }

  /// Full-attention Q/K RMSNorm + partial NeoX RoPE + F16 KV cache pack over `rows` rows.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_attn_prep(
    &mut self,
    qkv: &Buffer,
    head_norms: &Buffer,
    rope: &Buffer,
    cache: &Buffer,
    rows: usize,
    [heads, kv_heads, hd, rope_dim, cols, pos, stride]: [usize; 7],
    eps: f32,
  ) {
    self.q35_attn_prep_at(
      qkv,
      head_norms,
      rope,
      cache,
      rows,
      [heads, kv_heads, hd, rope_dim, cols, pos, stride],
      eps,
      0,
      0,
    );
  }

  /// Like [`q35_attn_prep`](Self::q35_attn_prep) over packed rows `start_row..start_row + rows`
  /// writing into flat batch KV `cache` slot `lane`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_attn_prep_at(
    &mut self,
    qkv: &Buffer,
    head_norms: &Buffer,
    rope: &Buffer,
    cache: &Buffer,
    rows: usize,
    [heads, kv_heads, hd, rope_dim, cols, pos, stride]: [usize; 7],
    eps: f32,
    start_row: usize,
    lane: usize,
  ) {
    let params = [
      (heads as u32) | ((kv_heads as u32) << 16),
      start_row as u32,
      (hd as u32) | ((rope_dim as u32) << 16),
      lane as u32,
      eps.to_bits(),
      cols as u32,
      pos as u32,
      stride as u32,
    ];
    self.run(
      &self.gpu.qwen35().attn_prep,
      &[qkv, head_norms, rope, cache],
      &params,
      [heads + 2 * kv_heads, rows, 1],
    );
  }

  /// Causal GQA attention for `hd <= 256` with fused `* sigmoid(gate)` into `o`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_attend_gated(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    (part, len): (&Buffer, usize),
    o: &Buffer,
    [n, cols]: [usize; 2],
    [rows, stride]: [usize; 2],
    [heads, hd, group]: [usize; 3],
  ) {
    self.q35_attend_gated_at(
      q,
      kv,
      (part, len),
      o,
      [n, cols],
      [rows, stride],
      [heads, hd, group],
      0,
      0,
    );
  }

  /// Like [`q35_attend_gated`](Self::q35_attend_gated) over packed rows `start_row..start_row + rows`
  /// reading flat batch KV `kv` slot `lane`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_attend_gated_at(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    (part, len): (&Buffer, usize),
    o: &Buffer,
    [n, cols]: [usize; 2],
    [rows, stride]: [usize; 2],
    [heads, hd, group]: [usize; 3],
    start_row: usize,
    lane: usize,
  ) {
    let scale = (1.0 / (hd as f32).sqrt()).to_bits();
    let per = (len / attend_len(n, heads, hd)).max(1);
    for first in (0..rows).step_by(per) {
      let r = per.min(rows - first);
      let keys = n + first + r - rows;
      let params = [
        keys as u32,
        hd as u32,
        scale,
        cols as u32,
        group as u32,
        (start_row + first) as u32,
        stride as u32,
        lane as u32,
      ];
      let k = self.gpu.qwen35();
      self.run(&k.attend_gated, &[q, kv, part, o], &params, [keys.div_ceil(ATTEND_KEYS), heads, r]);
      if keys > ATTEND_KEYS {
        self.run(&k.combine_gated, &[part, q, o], &params, [heads, r, 1]);
      }
    }
  }

  /// Copies `count` 32-bit elements from `src[src_off..]` to `dst[dst_off..]`.
  pub(crate) fn q35_copy_u32(
    &mut self,
    src: &Buffer,
    src_off: usize,
    dst: &Buffer,
    dst_off: usize,
    count: usize,
  ) {
    if count == 0 {
      return;
    }
    let params = [count as u32, src_off as u32, dst_off as u32, 0, 0, 0, 0, 0];
    let groups = count.div_ceil(256);
    self.run(
      &self.gpu.qwen35().copy_u32,
      &[src, dst],
      &params,
      [groups.min(65535), groups.div_ceil(65535), 1],
    );
  }

  /// Batched single-row causal depthwise conv1d + SiLU over `batch` lanes.
  #[cfg(test)]
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_conv_silu_b(
    &mut self,
    input: &Buffer,
    weight: &Buffer,
    state: &Buffer,
    out: &Buffer,
    batch: usize,
    conv_dim: usize,
    conv_k: usize,
    in_stride: usize,
    active_mask: u32,
  ) {
    self.q35_conv_silu_b_mapped(
      input,
      weight,
      state,
      out,
      batch,
      conv_dim,
      conv_k,
      in_stride,
      active_mask,
      None,
    );
  }

  /// Like [`q35_conv_silu_b`](Self::q35_conv_silu_b) with optional 4-bit packed `lane_map`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_conv_silu_b_mapped(
    &mut self,
    input: &Buffer,
    weight: &Buffer,
    state: &Buffer,
    out: &Buffer,
    batch: usize,
    conv_dim: usize,
    conv_k: usize,
    in_stride: usize,
    active_mask: u32,
    lane_map: Option<u32>,
  ) {
    let a = (conv_dim as u32 & 0x7fffffff) | if lane_map.is_some() { 1 << 31 } else { 0 };
    let params = [a, conv_k as u32, in_stride as u32, active_mask, lane_map.unwrap_or(0), 0, 0, 0];
    self.run(
      &self.gpu.qwen35().conv_silu_b,
      &[input, weight, state, out],
      &params,
      [conv_dim.div_ceil(256), batch, 1],
    );
  }

  /// Batched single-row Gated DeltaNet recurrence over `batch` lanes.
  #[cfg(test)]
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_gdn_recur_b(
    &mut self,
    qkv: &Buffer,
    ba: &Buffer,
    state: &Buffer,
    out: &Buffer,
    batch: usize,
    [conv_dim, num_k_heads, head_dim, num_v_heads, ba_stride]: [usize; 5],
    active_mask: u32,
  ) {
    self.q35_gdn_recur_b_mapped(
      qkv,
      ba,
      state,
      out,
      batch,
      [conv_dim, num_k_heads, head_dim, num_v_heads, ba_stride, 0],
      active_mask,
      None,
    );
  }

  /// Like [`q35_gdn_recur_b`](Self::q35_gdn_recur_b) reading `g`/`beta` at `ba_off` with optional
  /// 4-bit packed `lane_map`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_gdn_recur_b_mapped(
    &mut self,
    qkv: &Buffer,
    ba: &Buffer,
    state: &Buffer,
    out: &Buffer,
    batch: usize,
    [conv_dim, num_k_heads, head_dim, num_v_heads, ba_stride, ba_off]: [usize; 6],
    active_mask: u32,
    lane_map: Option<u32>,
  ) {
    let scale = (1.0 / (head_dim as f32).sqrt()).to_bits();
    let a = (conv_dim as u32 & 0x7fffffff) | if lane_map.is_some() { 1 << 31 } else { 0 };
    let params = [
      a,
      num_k_heads as u32,
      head_dim as u32,
      num_v_heads as u32,
      (ba_stride as u32) | ((ba_off as u32) << 16),
      scale,
      active_mask,
      lane_map.unwrap_or(0),
    ];
    self.run(
      &self.gpu.qwen35().gdn_recur_b,
      &[qkv, ba, state, out],
      &params,
      [head_dim, num_v_heads, batch],
    );
  }

  /// Batched single-row full-attention Q/K RMSNorm + partial NeoX RoPE + F16 KV pack.
  #[cfg(test)]
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_attn_prep_b(
    &mut self,
    qkv: &Buffer,
    head_norms: &Buffer,
    rope: &Buffer,
    cache: &Buffer,
    pos_buf: &Buffer,
    batch: usize,
    [heads, kv_heads, hd, rope_dim, cols, stride]: [usize; 6],
    eps: f32,
    active_mask: u32,
  ) {
    self.q35_attn_prep_b_mapped(
      qkv,
      head_norms,
      rope,
      cache,
      pos_buf,
      batch,
      [heads, kv_heads, hd, rope_dim, cols, stride],
      eps,
      active_mask,
      None,
    );
  }

  /// Like [`q35_attn_prep_b`](Self::q35_attn_prep_b) with optional 4-bit packed `lane_map`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_attn_prep_b_mapped(
    &mut self,
    qkv: &Buffer,
    head_norms: &Buffer,
    rope: &Buffer,
    cache: &Buffer,
    pos_buf: &Buffer,
    batch: usize,
    [heads, kv_heads, hd, rope_dim, cols, stride]: [usize; 6],
    eps: f32,
    active_mask: u32,
    lane_map: Option<u32>,
  ) {
    let params = [
      (heads as u32) | ((kv_heads as u32) << 16),
      lane_map.unwrap_or(0),
      (hd as u32) | ((rope_dim as u32) << 16),
      lane_map.is_some() as u32,
      eps.to_bits(),
      cols as u32,
      stride as u32,
      active_mask,
    ];
    self.run(
      &self.gpu.qwen35().attn_prep_b,
      &[qkv, head_norms, rope, cache, pos_buf],
      &params,
      [heads + 2 * kv_heads, batch, 1],
    );
  }

  /// Batched causal GQA attention for `hd <= 256` with fused `* sigmoid(gate)` into `o`.
  #[cfg(test)]
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_attend_gated_b(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    part: &Buffer,
    o: &Buffer,
    pos_buf: &Buffer,
    batch: usize,
    [max_n, cols, stride]: [usize; 3],
    [heads, hd, group]: [usize; 3],
    active_mask: u32,
  ) {
    self.q35_attend_gated_b_mapped(
      q,
      kv,
      part,
      o,
      pos_buf,
      batch,
      [max_n, cols, stride],
      [heads, hd, group],
      active_mask,
      None,
    );
  }

  /// Like [`q35_attend_gated_b`](Self::q35_attend_gated_b) with optional 4-bit packed `lane_map`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_attend_gated_b_mapped(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    part: &Buffer,
    o: &Buffer,
    pos_buf: &Buffer,
    batch: usize,
    [max_n, cols, stride]: [usize; 3],
    [heads, hd, group]: [usize; 3],
    active_mask: u32,
    lane_map: Option<u32>,
  ) {
    let scale = (1.0 / (hd as f32).sqrt()).to_bits();
    let a = (max_n as u32 & 0x7fffffff) | if lane_map.is_some() { 1 << 31 } else { 0 };
    let params = [
      a,
      hd as u32,
      scale,
      cols as u32,
      group as u32,
      stride as u32,
      active_mask,
      lane_map.unwrap_or(0),
    ];
    let k = self.gpu.qwen35();
    self.run(
      &k.attend_gated_b,
      &[q, kv, part, o, pos_buf],
      &params,
      [max_n.div_ceil(ATTEND_KEYS), heads, batch],
    );
    if max_n > ATTEND_KEYS {
      assert!(max_n <= ATTEND_KEYS * 256, "q35 combine_gated_b supports at most 256 parts");
      self.run(&k.combine_gated_b, &[part, q, o], &params, [heads, batch, 1]);
    }
  }

  /// Per-lane argmax over `x[lane * stride .. lane * stride + n]` into `out[out_off + lane]`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn q35_argmax_b(
    &mut self,
    x: &Buffer,
    scratch: &Buffer,
    out: &Buffer,
    batch: usize,
    n: usize,
    stride: usize,
    out_off: usize,
    active_mask: u32,
  ) {
    let parts = Q35_ARGMAX_PARTS;
    let k = self.gpu.qwen35();
    let p_part = [n as u32, stride as u32, active_mask, parts as u32, 0, 0, 0, 0];
    self.run(&k.argmax_b_part, &[x, scratch], &p_part, [parts, batch, 1]);
    let p_merge = [out_off as u32, active_mask, parts as u32, 0, 0, 0, 0, 0];
    self.run(&k.argmax_b_merge, &[scratch, out], &p_merge, [batch, 1, 1]);
  }

  /// Increments `pos_buf[lane]` by 1 for every active lane (`active_mask` bit `lane`).
  pub(crate) fn q35_inc_pos(&mut self, pos_buf: &Buffer, batch: usize, active_mask: u32) {
    let params = [batch as u32, active_mask, 0, 0, 0, 0, 0, 0];
    self.run(&self.gpu.qwen35().inc_pos, &[pos_buf], &params, [1, 1, 1]);
  }

  /// GeGLU over `rows` rows of `ch`: `out = gelu(gate) · up`, in place when `out` is `up`.
  pub(crate) fn g3_geglu(
    &mut self,
    up: &Buffer,
    gate: &Buffer,
    out: &Buffer,
    rows: usize,
    ch: usize,
  ) {
    let params = [ch as u32, 0, 0, 0, 0, 0, 0, 0];
    self.run(&self.gpu.gemma3().geglu, &[up, gate, out], &params, [ch.div_ceil(256), rows, 1]);
  }

  /// `x[offset..] += RMSNorm(t, w, eps)` over `rows` rows of `cols`, in place on `x`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn g3_rms_add(
    &mut self,
    x: &Buffer,
    t: &Buffer,
    w: &Channels,
    rows: usize,
    cols: usize,
    offset: usize,
    eps: f32,
  ) {
    let params = [cols as u32, offset as u32, eps.to_bits(), 0, 0, 0, 0, 0];
    self.run(&self.gpu.gemma3().rms_add, &[x, t, &w.w], &params, [rows, 1, 1]);
  }

  /// `x[offset..offset + n] *= s`.
  pub(crate) fn g3_scale(&mut self, x: &Buffer, offset: usize, n: usize, s: f32) {
    let params = [n as u32, s.to_bits(), offset as u32, 0, 0, 0, 0, 0];
    self.run(&self.gpu.gemma3().scale, &[x], &params, [n.div_ceil(256).min(65535), 1, 1]);
  }

  /// Packs `rows` rows of K and V into the F16 cache at positions `pos..`, K then V by position.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn g3_kv_pack(
    &mut self,
    k: &Buffer,
    v: &Buffer,
    cache: &Buffer,
    rows: usize,
    pos: usize,
    kv_heads: usize,
    hd: usize,
    cols: usize,
  ) {
    let params = [kv_heads as u32, hd as u32, cols as u32, pos as u32, 0, 0, 0, 0];
    self.run(&self.gpu.gemma3().kv_pack, &[k, v, cache], &params, [kv_heads, rows, 1]);
  }

  /// Causal GQA attention of `rows` query rows over the F16 cache, each row over at most the
  /// last `window` keys (every key when 0), through `part` (`attend_len` floats).
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn g3_attend(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    (part, len): (&Buffer, usize),
    o: &Buffer,
    [n, cols]: [usize; 2],
    [rows, stride]: [usize; 2],
    [heads, hd, group]: [usize; 3],
    window: usize,
  ) {
    let scale = (1.0 / (hd as f32).sqrt()).to_bits();
    let per = (len / attend_len(n, heads, hd)).max(1);
    for first in (0..rows).step_by(per) {
      let r = per.min(rows - first);
      let keys = n + first + r - rows;
      let params = [
        keys as u32,
        hd as u32,
        scale,
        cols as u32,
        group as u32,
        first as u32,
        stride as u32,
        window as u32,
      ];
      let k = self.gpu.gemma3();
      self.run(&k.attend, &[q, kv, part, o], &params, [keys.div_ceil(ATTEND_KEYS), heads, r]);
      if keys > ATTEND_KEYS {
        self.run(&k.combine, &[part, o], &params, [heads, r, 1]);
      }
    }
  }

  /// [`g3_attend`](Self::g3_attend) of one row `lane` of a batch's queries: `q` rows `stride`
  /// floats apart, over the cache `kv`, at `n` keys, into row `lane` of `o`.
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn g3_attend_lane(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    part: &Buffer,
    o: &Buffer,
    [n, cols]: [usize; 2],
    [lane, stride]: [usize; 2],
    [heads, hd, group]: [usize; 3],
    window: usize,
  ) {
    let scale = (1.0 / (hd as f32).sqrt()).to_bits();
    let params = [
      n as u32,
      hd as u32,
      scale,
      cols as u32,
      group as u32,
      lane as u32,
      stride as u32,
      window as u32,
    ];
    let k = self.gpu.gemma3();
    self.run(&k.attend, &[q, kv, part, o], &params, [n.div_ceil(ATTEND_KEYS), heads, 1]);
    if n > ATTEND_KEYS {
      self.run(&k.combine, &[part, o], &params, [heads, 1, 1]);
    }
  }
}

#[cfg(test)]
mod tests;
