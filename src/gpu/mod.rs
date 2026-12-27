// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! wgpu device, weight upload, and a recorder that encodes kernel dispatches into compute passes.
//! Each kernel has a portable version; a fast one (subgroups, cooperative matrices) replaces it
//! when the device supports it and a probe dispatch of that pipeline succeeds.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, mpsc};

mod cache;
mod device;
mod formats;
mod groups;
mod info;
mod kernel;
#[cfg(test)]
pub(crate) mod kernel_tests;
mod kernels;
mod linear;
mod metal;
mod pass;
mod probes;
mod source;
mod tiers;

use device::{
  AdapterFacts, Forced, KernelPlan, Metal8Gemm, choose_kernels, detect_vram_bytes, request_device,
};
pub(crate) use device::{Vram, set_background_gpu_priority};
pub use device::{debug_kernels, debug_tiers};
pub use groups::Groups;
pub use info::{
  Api, Device, DeviceKind, KernelId, KernelRejection, Kernels, ProbeFloat, RejectionReason,
  SubgroupLayout,
};
#[cfg(test)]
pub(crate) use kernel_tests as shader_checks;
pub(crate) use linear::StackedLinear;
pub use linear::{Channels, ConvNorm, Epilogue, Linear};
use linear::{LinearWeight, f32_fits_f16};
use metal::{compile_simd, compile_tensor};
use tiers::{
  CompileResult, Decoder, Fast, FastPipelines, FastTier, Flash, GemmPair, GemmWeight, MatrixSize,
  MetalGemm, OverflowGuard, Portable, PortableGemm, ProbeSpec, ProbedOp, compile_fast,
  keep_or_reject,
};
pub use wgpu::Buffer;

use crate::error::{Error, Result};

/// One pipeline slot per [`GemmWeight`], in `WTYPE` order (see `formats::GemmWeight::ALL`).
const WEIGHT_TYPES: usize = GemmWeight::ALL.len();

type Pipeline = wgpu::ComputePipeline;

/// Submissions a call may make (slots in `Gpu::marks`).
const MARKS: u64 = 512;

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

/// A lazily built value behind a mutex, rebuilt in place when it no longer fits its use.
pub(crate) struct ArenaSlot<T>(Mutex<Option<T>>);

impl<T> ArenaSlot<T> {
  pub(crate) const fn new() -> Self {
    Self(Mutex::new(None))
  }

  /// Locks the slot and returns its value if `keep` accepts it. Otherwise drops the old value
  /// before `build` runs, so its GPU buffers are freed before the new ones are allocated, and
  /// recovers a poisoned lock since a half-built value is no worse than none.
  pub(crate) fn get_or_rebuild(
    &self,
    keep: impl FnOnce(&T) -> bool,
    build: impl FnOnce() -> T,
  ) -> MutexGuard<'_, Option<T>> {
    let mut slot = self.0.lock().unwrap_or_else(PoisonError::into_inner);
    if slot.as_ref().is_some_and(keep) {
      return slot;
    }
    drop(slot.take());
    *slot = Some(build());
    slot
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
  /// Shared `Abi<Gemm>` used across portable F32 GEMM, `gemm_wide`, `FastGemm`, Metal GEMMs, and
  /// `GemvKernels`.
  gemm_abi: kernel::Abi<kernels::gemm::Gemm>,
  kernels: Portable,
  fast: Fast,
  /// Bound for a writable output a dispatch doesn't use, so no writable binding aliases another.
  spare: Buffer,
  /// Partial (value_bits, index) pairs for two-stage `Pass::argmax`.
  argmax_part: Buffer,
  /// Overflow indirect-args, workgroup bitmask, and reset kernel for compact `gemm_f16_16k`.
  compact_ovf: Option<OverflowGuard>,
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
  /// Fast kernel compile errors from lazily initialized pipelines (such as `Gpu::decoder`).
  lazy_rejected: Mutex<Vec<KernelRejection>>,
  /// The tensor GEMM's input as f16, grown to the largest so far (bind groups keep older ones).
  halves: ArenaSlot<Buffer>,
  /// Fallback `[heads][t][t]` scratch buffer allocated only if lazy flash attention fails after
  /// [`Self::scores_len`] returned `1`.
  scores_fallback: ArenaSlot<Buffer>,
  /// Cached adapter capabilities and subgroup/LDS limits, updated once `probed_wave` is known.
  facts: kernel::Facts,
  /// Test-only `Backend::Noop` probe-accept mode so CI dispatches fast/F16/compact paths through
  /// `Pass` and `wgpu-core` validation without a physical GPU.
  #[cfg(test)]
  accept_noop_probes: bool,
  /// Dedicated VRAM reported by the OS for this adapter, when available (Linux DRM sysfs).
  vram_bytes: Vram,
  /// Opt-in Vulkan driver pipeline cache (saved atomically on drop when `WAVO_PIPELINE_CACHE` is
  /// enabled).
  pipeline_cache: Option<cache::PipelineCacheHandle>,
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

impl Gpu {
  /// The device on the adapter at `index` of [`devices`] (by default the one `adapter()` picks),
  /// with the fast kernels that pass their probes, or only the portable ones.
  pub fn new(fast: bool, index: Option<usize>) -> Result<Self> {
    let value = std::env::var_os("WAVO_KERNELS").filter(|_| fast);
    let forced = Forced::parse(value.as_ref().map(|v| v.to_string_lossy()).as_deref())?;
    let adapter = adapter_at(index)?;
    let adapter_info = adapter.get_info();
    let facts = AdapterFacts::from_adapter(&adapter, &adapter_info);
    let plan = KernelPlan::resolve(fast, forced, &facts, &adapter_info.name)?;
    let max_lds = (forced == Some(Forced::Compact)).then_some(16384);
    let gpu = Self::from_plan_inner(&adapter, &adapter_info, &facts, plan, max_lds, false)?;
    if let Some(forced) = forced.filter(|f| !f.kept(&gpu.fast)) {
      return Err(Error::Gpu(format!("WAVO_KERNELS: {forced:?} failed a probe")));
    }
    Ok(gpu)
  }

  #[cfg(feature = "cli")]
  pub(crate) fn prepare_streaming_attention(&mut self) {
    if self.fast.attention.is_some()
      && self.device.features().contains(wgpu::Features::SUBGROUP)
      && self.facts.effective_min_subgroup() >= 32
      && self.fast.rel_attn_stream.is_none()
    {
      self.fast.rel_attn_stream = self.probe_rel_attn_stream();
    }
  }

  #[cfg(test)]
  fn from_plan(
    adapter: &wgpu::Adapter,
    adapter_info: &wgpu::AdapterInfo,
    facts: &AdapterFacts,
    plan: KernelPlan,
  ) -> Result<Self> {
    Self::from_plan_inner(adapter, adapter_info, facts, plan, None, false)
  }

  #[cfg(test)]
  fn from_plan_noop_accepted(
    adapter: &wgpu::Adapter,
    adapter_info: &wgpu::AdapterInfo,
    facts: &AdapterFacts,
    plan: KernelPlan,
    max_lds_cap: Option<u32>,
  ) -> Result<Self> {
    assert_eq!(adapter.get_info().backend, wgpu::Backend::Noop);
    Self::from_plan_inner(adapter, adapter_info, facts, plan, max_lds_cap, true)
  }

  fn from_plan_inner(
    adapter: &wgpu::Adapter,
    adapter_info: &wgpu::AdapterInfo,
    facts: &AdapterFacts,
    plan: KernelPlan,
    max_lds_cap: Option<u32>,
    accept_noop_probes: bool,
  ) -> Result<Self> {
    if accept_noop_probes {
      assert_eq!(adapter.get_info().backend, wgpu::Backend::Noop);
    }
    let info = Device::new(adapter_info, Kernels::Portable);
    let mappable = facts.mappable();
    let cache_dir = cache::resolve_cache_dir(std::env::var_os("WAVO_PIPELINE_CACHE").as_deref());
    let mut features = plan.required_features();
    if mappable {
      features |= wgpu::Features::MAPPABLE_PRIMARY_BUFFERS;
    }
    if cache_dir.is_some() && adapter.features().contains(wgpu::Features::PIPELINE_CACHE) {
      features |= wgpu::Features::PIPELINE_CACHE;
    }
    let supported = adapter.limits();
    let max_lds = max_lds_cap.map_or(supported.max_compute_workgroup_storage_size, |cap| {
      supported.max_compute_workgroup_storage_size.min(cap)
    });
    let (device, queue) = request_device(
      adapter,
      adapter_info,
      &wgpu::DeviceDescriptor {
        required_features: features,
        required_limits: wgpu::Limits {
          max_immediate_size: 32,
          max_buffer_size: supported.max_buffer_size,
          max_storage_buffer_binding_size: supported.max_storage_buffer_binding_size,
          max_compute_workgroup_storage_size: max_lds,
          // Compute-only: don't fail on mobile drivers (e.g. PowerVR) reporting < 16.
          max_inter_stage_shader_variables: 16.min(supported.max_inter_stage_shader_variables),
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
      },
    )?;
    let failure = Arc::new(Mutex::new(None));
    let f = failure.clone();
    device.on_uncaptured_error(Arc::new(move |e| fail(&f, e.to_string())));
    let f = failure.clone();
    device.set_device_lost_callback(move |_, message| fail(&f, format!("device lost: {message}")));
    let pipeline_cache = cache_dir
      .as_deref()
      .and_then(|dir| cache::PipelineCacheHandle::open(&device, adapter_info, Some(dir)));
    let compile_ctx = kernel::CompileCtx::new(
      &device,
      pipeline_cache.as_ref().map(cache::PipelineCacheHandle::get),
    );
    let gemm_abi = kernel::Abi::<kernels::gemm::Gemm>::new(&device);
    let (kernels, mut rejected) = Portable::new(compile_ctx, &gemm_abi, plan.portable_gemm_mode())?;
    let op_facts = kernel::Facts::from_device(adapter_info.backend, &device, facts.subgroups, None);

    let compiled = match plan {
      KernelPlan::Portable(_) | KernelPlan::NonCoop { subgroup_attention: false, .. } => {
        CompiledFast::None
      }
      KernelPlan::NonCoop { subgroup_attention: true, .. } => {
        let flash =
          match ProbedOp::prepare(&kernels::attention::FLASH_SG, compile_ctx, &op_facts, None) {
            Ok(op) => Some(Flash::Subgroup(op)),
            Err(reason) => {
              if let Some(rejection) = reason.kernel_rejection() {
                rejected.push(rejection);
              }
              None
            }
          };
        CompiledFast::Subgroup { flash }
      }
      KernelPlan::Matrix8(gemm) => {
        let fast = keep_or_reject(
          compile_fast(compile_ctx, FastTier::Matrix8, &op_facts, &kernels.ops),
          KernelId::FastMatrix8,
          &mut rejected,
        )
        .map(Box::new);
        let metal_gemm = match gemm {
          Metal8Gemm::Coop => None,
          Metal8Gemm::Tensor => keep_or_reject(
            compile_tensor(&device, &gemm_abi, compile_ctx.cache).map(MetalGemm::Tensor),
            KernelId::GemmTensor,
            &mut rejected,
          ),
          Metal8Gemm::Simd => keep_or_reject(
            compile_simd(&device, &gemm_abi, compile_ctx.cache).map(MetalGemm::Simd),
            KernelId::GemmSimd,
            &mut rejected,
          ),
        };
        CompiledFast::Coop { tier: FastTier::Matrix8, fast, metal_gemm }
      }
      KernelPlan::Matrix16(m16) => CompiledFast::Coop {
        tier: FastTier::Matrix16(m16),
        fast: keep_or_reject(
          compile_fast(compile_ctx, FastTier::Matrix16(m16), &op_facts, &kernels.ops),
          KernelId::FastMatrix16,
          &mut rejected,
        )
        .map(Box::new),
        metal_gemm: None,
      },
    };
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
    let compact_ovf = kernels.gemm.is_compact().then(|| OverflowGuard::new(compile_ctx));
    let vram_bytes = detect_vram_bytes(&adapter.get_info());
    let mut gpu = Self {
      info,
      device,
      queue,
      weights,
      gemm_abi,
      kernels,
      fast: Fast::default(),
      spare,
      argmax_part,
      compact_ovf,
      marks,
      marks_read,
      calls: AtomicU32::new(0),
      pending: AtomicU64::new(0),
      busy: Mutex::new(()),
      failure,
      lazy_rejected: Mutex::new(Vec::new()),
      halves: ArenaSlot::new(),
      scores_fallback: ArenaSlot::new(),
      facts: op_facts,
      #[cfg(test)]
      accept_noop_probes,
      vram_bytes,
      pipeline_cache,
      #[cfg(all(test, feature = "hub"))]
      packed: armed_weights(),
    };
    match compiled {
      CompiledFast::None => gpu.probe_non_coop_fast(None, false, &mut rejected),
      CompiledFast::Subgroup { flash } => gpu.probe_non_coop_fast(flash, true, &mut rejected),
      CompiledFast::Coop { tier, fast, metal_gemm } => {
        if let Some(fast) = fast {
          gpu.fast = gpu.probe_into(tier, *fast, &mut rejected);
          if gpu.fast.tier.is_some() {
            gpu.facts.probed_wave = Some(u32::from(tier.wave()));
          }
        }
        gpu.fast.metal_gemm = metal_gemm;
        if gpu.fast.metal_gemm.is_some()
          && let Err(reason) = gpu.probe_msl()
        {
          let kernel =
            if gpu.fast.has_tensor() { KernelId::GemmTensor } else { KernelId::GemmSimd };
          rejected.push(KernelRejection::new(kernel, reason));
          gpu.fast.metal_gemm = None;
        }
        if gpu.fast.has_tensor() {
          gpu.fast.gemm = None;
        }
      }
    }
    if matches!(plan, KernelPlan::NonCoop { subgroup_attention: true, .. })
      && gpu.facts.effective_min_subgroup() >= 32
      && gpu.fast.attention.is_some()
    {
      match gpu.kernels.ops.layer_norm.subgroup.get(
        gpu.compile_ctx(),
        &gpu.kernels.ops.layer_norm.abi.layout,
        (),
      ) {
        Ok(_) => gpu.fast.layer_norm_sg = true,
        Err(reason) => rejected.push(KernelRejection::new(KernelId::LayerNormSg, reason.clone())),
      }
      match gpu.kernels.ops.conv_glu.subgroup.get(
        gpu.compile_ctx(),
        &gpu.kernels.ops.conv_glu.abi.layout,
        (),
      ) {
        Ok(_) => gpu.fast.conv_glu_ln_sg = true,
        Err(reason) => rejected.push(KernelRejection::new(KernelId::ConvGluLnSg, reason.clone())),
      }
    }
    #[cfg(test)]
    if matches!(
      plan,
      KernelPlan::Matrix8(_)
        | KernelPlan::Matrix16(_)
        | KernelPlan::NonCoop { subgroup_attention: true, .. }
    ) && facts.features.contains(wgpu::Features::SUBGROUP)
      && gpu.facts.effective_min_subgroup() >= 32
    {
      gpu.fast.rel_attn_stream = gpu.probe_rel_attn_stream();
    }

    gpu.info.rejected = rejected;
    // The tensor GEMM runs even when the 8×8 one failed its probe.
    gpu.info.kernels = match gpu.fast.tier.map(FastTier::matrix_size) {
      _ if gpu.fast.has_tensor() => Kernels::Tensor,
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
  pub(crate) fn vram_bytes(&self) -> Vram {
    self.vram_bytes
  }

  /// Surface shader validation errors at model load, before the first dispatch.
  pub(crate) fn compile_scoped<T>(&self, build: impl FnOnce() -> T) -> Result<T> {
    tiers::compile_scoped(&self.device, build).map_err(|(_, message)| Error::Gpu(message))
  }

  /// Underlying wgpu device for custom internal compute pipelines.
  pub(crate) fn device(&self) -> &wgpu::Device {
    &self.device
  }

  /// Largest storage buffer binding this device allows, in bytes.
  pub(crate) fn max_storage_binding_bytes(&self) -> u64 {
    self.device.limits().max_storage_buffer_binding_size
  }

  /// A buffer of at least `len` f16s for the tensor GEMM's input.
  fn halves(&self, len: usize) -> Buffer {
    let halves =
      self.halves.get_or_rebuild(|h| h.size() >= 2 * len as u64, || self.buffer(len.div_ceil(2)));
    halves.clone().unwrap()
  }

  fn scores_fallback(&self, len: usize) -> Buffer {
    let bytes = (len as u64).checked_mul(4).expect("attention scores size overflow");
    let buf = self.scores_fallback.get_or_rebuild(|b| b.size() >= bytes, || self.buffer(len));
    buf.clone().unwrap()
  }

  #[cfg(test)]
  fn scores_fallback_bytes(&self) -> u64 {
    self
      .scores_fallback
      .0
      .lock()
      .unwrap_or_else(PoisonError::into_inner)
      .as_ref()
      .map_or(0, Buffer::size)
  }

  const fn op_facts(&self) -> kernel::Facts {
    self.facts
  }

  fn compile_ctx(&self) -> kernel::CompileCtx<'_> {
    kernel::CompileCtx::new(&self.device, self.pipeline_cache())
  }

  /// Driver pipeline cache when `WAVO_PIPELINE_CACHE` is enabled and supported.
  pub(crate) fn pipeline_cache(&self) -> Option<&wgpu::PipelineCache> {
    self.pipeline_cache.as_ref().map(cache::PipelineCacheHandle::get)
  }

  fn gemm_handled_by_metal(&self, ty: GemmWeight) -> bool {
    match &self.fast.metal_gemm {
      Some(MetalGemm::Tensor(_)) => true,
      Some(MetalGemm::Simd(k)) => k.get(ty).is_some(),
      None => false,
    }
  }

  fn mark_fast_gemm_used(&self, ty: GemmWeight) {
    if let Some(g) = &self.fast.gemm
      && !self.gemm_handled_by_metal(ty)
    {
      g.mark_used(ty);
    }
  }

  /// Compiles all recorded `FastGemm` `(weight, short/tall)` pairs in parallel and probes every
  /// unprobed pair in one batched submission, recording any rejections in deterministic
  /// [`GemmWeight`] order. Safe to call repeatedly; no-op when no unprobed weights remain.
  pub fn prepare_gemms(&self) {
    let Some(g) = &self.fast.gemm else { return };
    let mask = g.used_weights();
    let pending: Vec<GemmWeight> = GemmWeight::ALL
      .into_iter()
      .filter(|&ty| {
        (mask & (1u16 << (ty as u8))) != 0
          && !self.gemm_handled_by_metal(ty)
          && !g.is_initialized(ty)
      })
      .collect();
    if pending.is_empty() {
      return;
    }
    let ctx = self.compile_ctx();
    let compile_one = |ty: GemmWeight| {
      let mut mod_err = None;
      let Some(shader) = g.module_for(&self.device, ty, |k, r| {
        mod_err = Some(KernelRejection::new(k, r));
      }) else {
        return (ty, None, mod_err);
      };
      match g.compile_pair(ctx, &self.gemm_abi.layout, shader, ty) {
        Ok(pair) => (ty, Some(pair), None),
        Err(reason) => (ty, None, Some(KernelRejection::new(KernelId::GemmFast, reason))),
      }
    };
    let compiled: Vec<(GemmWeight, Option<GemmPair>, Option<KernelRejection>)> =
      match pending.as_slice() {
        &[ty] => vec![compile_one(ty)],
        tys => std::thread::scope(|s| {
          let handles: Vec<_> =
            tys.iter().copied().map(|ty| s.spawn(move || compile_one(ty))).collect();
          handles.into_iter().map(|h| h.join().unwrap()).collect()
        }),
      };
    let mut to_probe: Vec<(GemmWeight, GemmPair)> = Vec::new();
    for (ty, pair, err) in compiled {
      match pair {
        Some(p) => to_probe.push((ty, p)),
        None => {
          if g.set_pair(ty, None)
            && let Some(rej) = err
          {
            self.record_lazy_rejected(rej);
          }
        }
      }
    }
    if to_probe.is_empty() {
      return;
    }
    let specs: Vec<ProbeSpec<'_>> = to_probe
      .iter()
      .flat_map(|(_, pair)| {
        [
          ProbeSpec::of_interface::<kernels::gemm::Gemm>(Some((&pair.short, &self.gemm_abi.bgl))),
          ProbeSpec::of_interface::<kernels::gemm::Gemm>(Some((&pair.tall, &self.gemm_abi.bgl))),
        ]
      })
      .collect();
    let expected = SubgroupLayout::new(f32::from(g.tier.wave()), 4.0);
    let probe_res = self.run_probes_raw(&specs);
    match probe_res {
      Err(reason) => {
        for (ty, _) in to_probe {
          if g.set_pair(ty, None) {
            self.record_lazy_rejected(KernelRejection::new(KernelId::GemmFast, reason.clone()));
          }
        }
      }
      Ok(got) => {
        #[cfg(test)]
        if self.accept_noop_probes {
          for (ty, pair) in to_probe {
            g.set_pair(ty, Some(pair));
          }
          return;
        }
        if got.len() != to_probe.len() * 2 {
          let reason =
            RejectionReason::DeviceError(format!("unexpected readback length {}", got.len()));
          for (ty, _) in to_probe {
            if g.set_pair(ty, None) {
              self.record_lazy_rejected(KernelRejection::new(KernelId::GemmFast, reason.clone()));
            }
          }
          return;
        }
        for (i, (ty, pair)) in to_probe.into_iter().enumerate() {
          let pair_got = &got[2 * i..2 * i + 2];
          if let Some(&bad) = pair_got.iter().find(|&&v| v != expected) {
            if g.set_pair(ty, None) {
              self.record_lazy_rejected(KernelRejection::new(
                KernelId::GemmFast,
                RejectionReason::ProbeLayout { got: bad, expected: Some(expected) },
              ));
            }
          } else {
            g.set_pair(ty, Some(pair));
          }
        }
      }
    }
  }

  /// Compiles and probes the fast GEMM pair (`short`, `tall`) for `ty` once on demand.
  fn ensure_fast_gemm(&self, ty: GemmWeight) -> Option<&GemmPair> {
    let g = self.fast.gemm.as_ref()?;
    if self.gemm_handled_by_metal(ty) {
      return None;
    }
    g.get_or_init(ty, || {
      let shader = g.module_for(&self.device, ty, |kernel, reason| {
        self.record_lazy_rejected(KernelRejection::new(kernel, reason));
      })?;
      let pair = self.keep_lazy(
        KernelId::GemmFast,
        g.compile_pair(self.compile_ctx(), &self.gemm_abi.layout, shader, ty),
      )?;
      let mut rejected = Vec::new();
      let probed = self.probe_gemm_pair(g.tier, pair, &mut rejected);
      for entry in rejected {
        self.record_lazy_rejected(entry);
      }
      probed
    })
  }

  fn record_lazy_rejected(&self, entry: KernelRejection) {
    self.lazy_rejected.lock().unwrap_or_else(PoisonError::into_inner).push(entry);
  }

  fn keep_lazy<T>(&self, kernel: KernelId, result: CompileResult<T>) -> Option<T> {
    keep_or_reject(
      result,
      kernel,
      &mut self.lazy_rejected.lock().unwrap_or_else(PoisonError::into_inner),
    )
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

  pub fn write(&self, buffer: &Buffer, data: &[f32]) {
    self.queue.write_buffer(buffer, 0, bytemuck::cast_slice(data));
  }

  /// Writes `data` into `buffer` starting at `offset` `f32` elements (byte offset `offset * 4`,
  /// always 4-byte aligned for wgpu), leaving the rest of the buffer untouched.
  ///
  /// Expects `offset * 4 + size_of_val(data) <= buffer.size()`.
  pub fn write_at(&self, buffer: &Buffer, offset: usize, data: &[f32]) {
    let byte_offset = (offset as u64)
      .checked_mul(std::mem::size_of::<f32>() as u64)
      .expect("write_at offset overflow");
    let bytes: &[u8] = bytemuck::cast_slice(data);
    debug_assert!(
      byte_offset.checked_add(bytes.len() as u64).is_some_and(|end| end <= buffer.size()),
      "write_at out of bounds: byte_offset={byte_offset} + {} > {}",
      bytes.len(),
      buffer.size()
    );
    self.queue.write_buffer(buffer, byte_offset, bytes);
  }
  fn decoder(&self) -> &Decoder {
    self.kernels.decoder.get_or_init(|| {
      let device = &self.device;
      let ctx = self.compile_ctx();
      let sg = self.use_subgroup(32);
      let flash_causal = (self.fast.attention.is_some() || self.fast.relative.is_some())
        .then(|| {
          let facts = self.op_facts();
          let mut skipped = Vec::new();
          let op = kernels::FLASH_CAUSAL.choose(ctx, &facts, &mut skipped);
          for (_, reason) in skipped {
            if let Some(rejection) = reason.kernel_rejection() {
              self.record_lazy_rejected(rejection);
            }
          }
          op
        })
        .flatten();
      let layer_norm_sg = self.fast.layer_norm_sg
        || (sg
          && match self.kernels.ops.layer_norm.subgroup.get(
            ctx,
            &self.kernels.ops.layer_norm.abi.layout,
            (),
          ) {
            Ok(_) => true,
            Err(reason) => {
              self.record_lazy_rejected(KernelRejection::new(
                KernelId::DecoderLayerNormSg,
                reason.clone(),
              ));
              false
            }
          });
      Decoder {
        layer_norm_sg,
        gemvs: kernels::gemm::GemvKernels::new(device, self.gemm_abi.clone(), sg),
        decode: kernels::decode::Decode::new(device, sg),
        flash_causal,
      }
    })
  }

  /// Number of weight-specialized decoder pipelines compiled so far (out of 140 possible).
  #[cfg(test)]
  pub(crate) fn decoder_pipeline_count(&self) -> usize {
    self.kernels.decoder.get().map_or(0, |d| d.gemvs.compiled_count())
  }

  /// Number of fast GEMM pipelines currently kept (2 per initialized weight type).
  #[cfg(test)]
  pub(crate) fn fast_gemm_pipeline_count(&self) -> usize {
    self.fast.gemm.as_ref().map_or(0, tiers::FastGemm::compiled_count)
  }

  fn use_subgroup(&self, min_wave: u32) -> bool {
    self.facts.caps.has(kernel::Caps::SUBGROUP) && self.facts.effective_min_subgroup() >= min_wave
  }

  /// Fast GEMM pipeline and dispatch grid for `m` rows of `l`, or `None` for the portable GEMM.
  fn fast_gemm(&self, l: &Linear, m: usize) -> Option<(&Pipeline, [usize; 3])> {
    if !l.fits_f16 {
      return None;
    }
    let g = self.fast.gemm.as_ref()?;
    let short = 4 * usize::from(g.tier.matrix_size().dim());
    let (cols, m8, m4) = (l.n.div_ceil(2 * short), m.div_ceil(2 * short), m.div_ceil(short));
    let (min_wgs, row_wgs, row_num, row_den) = match (g.tier.matrix_size(), self.info.kind) {
      (MatrixSize::M16, DeviceKind::IntegratedGpu) => (8, 16, 4, 3),
      // Tiles 128 wide (F = 16) in fewer than 16 workgroups ran slower than the portable 64×64
      // ones on an RTX 4060: GigaAM's 768-wide layers at 113 rows, 12 workgroups, by 1.5×.
      (MatrixSize::M16, _) => (16, 64, 20, 11),
      (MatrixSize::M8, _) => (0, 64, 20, 11),
    };
    if cols * m4 < min_wgs {
      return None;
    }
    let pair = self.ensure_fast_gemm(l.weight.kind())?;
    // 8F-row tiles unless they leave few workgroups or pad more rows than 4F-row ones.
    let (k, row_tiles) = if m8 * cols >= row_wgs && m8 * row_num <= m4 * row_den {
      (&pair.tall, m8)
    } else {
      (&pair.short, m4)
    };
    Some((k, [cols, row_tiles, 1]))
  }

  /// Whether `Pass::attend_rows_at` runs the tiled subgroup `flash_causal` kernel for the given
  /// attention geometry (skipping the `part` scratch buffer when `rows >= 16`).
  pub(crate) fn flash_causal_supports(&self, heads: usize, group: usize, hd: usize) -> bool {
    flash_causal_shape_ok(heads, group, hd) && self.decoder().flash_causal.is_some()
  }

  /// Whether `attention_batched` can run multiple chunks in one dispatch for `head_dim`.
  pub fn supports_batched_attention(&self, head_dim: usize) -> bool {
    self
      .fast
      .attention
      .as_ref()
      .is_some_and(|a| a.is_subgroup() && a.supports(&self.facts, head_dim))
  }

  fn has_fast_attention(&self, facts: &kernel::Facts, head_dim: usize, relative: bool) -> bool {
    if relative {
      self.fast.relative.as_ref().is_some_and(|r| r.supports(facts, head_dim))
    } else {
      self.fast.attention.as_ref().is_some_and(|a| a.supports(facts, head_dim))
    }
  }

  /// Floats of attention scratch for `t` frames: the portable path without flash attention keeps
  /// all scores. Checks candidate capability/limit rules without compiling any shader.
  pub fn scores_len(&self, t: usize, heads: usize, head_dim: usize, relative: bool) -> usize {
    let facts = self.op_facts();
    if self.has_fast_attention(&facts, head_dim, relative)
      || self.kernels.portable_flash_supports(&facts, head_dim, relative)
    {
      1
    } else {
      heads * t * t
    }
  }

  fn begin(&self) -> (wgpu::CommandEncoder, wgpu::ComputePass<'static>) {
    let mut encoder =
      self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let pass =
      encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default()).forget_lifetime();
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
    let (r, _) = self.record_call(groups, out, read, len, record);
    self.complete(busy, r, || ())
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
    let (r, queued) = self.record_call(groups, out, read, len, record);
    assert!(!queued, "Gpu::record of a call with Pass::layers");
    r
  }

  /// Submits a call from `record`, runs `meanwhile` while the GPU works, then waits for it and
  /// returns its output, read through the buffer `record` copied into.
  pub fn finish(&self, r: Recorded, meanwhile: impl FnOnce()) -> Result<Vec<f32>> {
    self.complete(self.busy(), r, meanwhile)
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
  ) -> (Recorded, bool) {
    let call = self.calls.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    let mut p = Pass::new(self, groups, call);
    record(&mut p);
    let (mut encoder, marked, queued) = p.finish_call(out);
    assert!(marked as u64 <= MARKS, "submission exceeded {MARKS} completion marks");
    let (size, marks) = ((len * 4) as u64, marked as u64 * 4);
    encoder.copy_buffer_to_buffer(out, 0, read, 0, size);
    encoder.copy_buffer_to_buffer(&self.marks, 0, &self.marks_read, 0, marks);
    let read = read.clone();
    (Recorded { commands: encoder.finish(), call, size, marks, read }, queued)
  }

  fn complete(
    &self,
    _busy: MutexGuard<'_, ()>,
    r: Recorded,
    meanwhile: impl FnOnce(),
  ) -> Result<Vec<f32>> {
    let Recorded { commands, call, size, marks, read } = r;
    self.queue.submit([commands]);
    meanwhile();

    let slices = [read.slice(..size), self.marks_read.slice(..marks)];
    let (tx, rx) = mpsc::channel();
    for slice in &slices {
      let tx = tx.clone();
      slice.map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    }
    // The buffers are mapped or being mapped from here: every exit path, be it a failed poll, a
    // map error, a failed `get_mapped_range` or a panic, must unmap them or `marks_read` stays
    // mapped and wedges every later call on this `Gpu`.
    let _unmap_read = MappedGuard(&read);
    let _unmap_marks = MappedGuard(&self.marks_read);
    self.device.poll(wgpu::PollType::wait_indefinitely())?;
    for _ in &slices {
      rx.recv().unwrap()?;
    }
    let data = bytemuck::cast_slice(&slices[0].get_mapped_range()?).to_vec();
    let done =
      bytemuck::cast_slice::<_, u32>(&slices[1].get_mapped_range()?).iter().all(|&m| m == call);
    if let Some(failure) = self.failure.lock().unwrap_or_else(PoisonError::into_inner).take() {
      return Err(Error::Gpu(failure));
    }
    if !done {
      return Err(Error::Gpu("the driver did not finish the work (cancelled as too long?)".into()));
    }
    Ok(data)
  }
}

/// Unmaps a buffer when dropped, for every exit path out of a readback.
struct MappedGuard<'a>(&'a wgpu::Buffer);

impl Drop for MappedGuard<'_> {
  fn drop(&mut self) {
    self.0.unmap();
  }
}

/// A call recorded by `Gpu::record`, to run with `Gpu::finish`.
pub struct Recorded {
  commands: wgpu::CommandBuffer,
  call: u32,
  /// Bytes to read back: the output and the marks.
  size: u64,
  marks: u64,
  /// The buffer the output was copied into, and is read back from.
  read: Buffer,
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

/// A Vulkan or Metal adapter, else DX12 (Windows without a Vulkan driver), which has no fast tier.
/// `WGPU_BACKEND` (e.g. `dx12`) and wgpu's other `WGPU_*` variables override the choice, within
/// these three: `Api` names no other.
fn adapter() -> Result<wgpu::Adapter> {
  Ok(picked()?.1)
}

/// `adapter()`'s adapter and the instance it came from.
fn picked() -> Result<(wgpu::Instance, wgpu::Adapter)> {
  #[cfg(target_os = "linux")]
  let mesa_override = device::has_mesa_device_select_override();
  #[cfg(target_os = "linux")]
  if !mesa_override {
    let backends = wgpu::Backends::VULKAN | wgpu::Backends::METAL;
    let instance = instance(backends);
    let mut all = pollster::block_on(instance.enumerate_adapters(backends));
    if !all.is_empty() {
      let infos: Vec<wgpu::AdapterInfo> = all.iter().map(wgpu::Adapter::get_info).collect();
      if let Some(chosen) = choose_default_linux_adapter(&infos) {
        return Ok((instance, all.swap_remove(chosen)));
      }
      if let Ok(adapter) =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
          power_preference: wgpu::PowerPreference::HighPerformance,
          ..Default::default()
        }))
      {
        return Ok((instance, adapter));
      }
    }
  }
  #[cfg(target_os = "linux")]
  let power_preference = if mesa_override {
    // Preserve Vulkan enumeration order so Mesa's device-select layer stays authoritative.
    wgpu::PowerPreference::None
  } else {
    wgpu::PowerPreference::HighPerformance
  };
  #[cfg(not(target_os = "linux"))]
  let power_preference = wgpu::PowerPreference::HighPerformance;
  let request = |backends| {
    let instance = instance(backends);
    let adapter = pollster::block_on(
      instance
        .request_adapter(&wgpu::RequestAdapterOptions { power_preference, ..Default::default() }),
    )?;
    Ok::<_, wgpu::RequestAdapterError>((instance, adapter))
  };
  let primary = request(wgpu::Backends::VULKAN | wgpu::Backends::METAL);
  Ok(primary.or_else(|e| request(wgpu::Backends::DX12).map_err(|_| e))?)
}

/// On multi-GPU Linux hosts without a `MESA_VK_DEVICE_SELECT` override, picks the least-busy
/// hardware GPU once per process so `devices()` and `Backend::GpuAt(i)` stay consistent.
#[cfg(target_os = "linux")]
fn choose_default_linux_adapter(infos: &[wgpu::AdapterInfo]) -> Option<usize> {
  static DEFAULT_ADAPTER: std::sync::OnceLock<wgpu::AdapterInfo> = std::sync::OnceLock::new();
  if let Some(saved) = DEFAULT_ADAPTER.get()
    && let Some(i) = infos.iter().position(|info| info == saved)
  {
    return Some(i);
  }
  let hw_count = infos
    .iter()
    .filter(|i| {
      matches!(i.device_type, wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu)
    })
    .count();
  if hw_count < 2 {
    return None;
  }
  let cards = device::read_drm_cards(std::path::Path::new("/sys/class/drm"));
  let candidates: Vec<_> = infos.iter().map(device::AdapterCandidate::from).collect();
  let idx = device::select_least_busy_index(&candidates, &cards)?;
  let _ = DEFAULT_ADAPTER.set(infos[idx].clone());
  Some(idx)
}

/// An instance of `backends`, within those wgpu's `WGPU_*` variables allow.
fn instance(backends: wgpu::Backends) -> wgpu::Instance {
  let mut desc = wgpu::InstanceDescriptor::new_without_display_handle().with_env();
  desc.backends &= backends;
  wgpu::Instance::new(desc)
}

/// Fast-path pipelines compiled for a [`KernelPlan`], before their probes.
enum CompiledFast {
  None,
  Subgroup { flash: Option<Flash> },
  Coop { tier: FastTier, fast: Option<Box<FastPipelines>>, metal_gemm: Option<MetalGemm> },
}

fn module_labeled(device: &wgpu::Device, label: Option<&str>, source: &str) -> wgpu::ShaderModule {
  let desc =
    wgpu::ShaderModuleDescriptor { label, source: wgpu::ShaderSource::Wgsl(source.into()) };
  // SAFETY: the bundled kernels only index inside the buffers their callers size for them.
  unsafe { device.create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked()) }
}

#[cfg(test)]
fn module(device: &wgpu::Device, source: &str) -> wgpu::ShaderModule {
  module_labeled(device, None, source)
}

/// An explicit bind-group layout and matching pipeline layout for storage buffers at bindings
/// `0..bindings.len()`, writable where a binding's `bool` is false, with `immediates` bytes of
/// push constants.
///
/// A binding's `min_binding_size` lets `wgpu-core` validate a buffer once, at bind-group creation,
/// instead of tracking a late-bound size on every bind and dispatch; `None` accepts any size.
///
/// Pipelines that share one layout also share `wgpu-core`'s binder, so their bind groups stay
/// valid across transitions.
pub(super) fn shared_pipeline_layout(
  device: &wgpu::Device,
  label: &str,
  bindings: &[(bool, Option<u64>)],
  immediates: u32,
) -> (wgpu::BindGroupLayout, wgpu::PipelineLayout) {
  let entries: Vec<_> = bindings
    .iter()
    .enumerate()
    .map(|(binding, &(read_only, min_binding_size))| wgpu::BindGroupLayoutEntry {
      binding: binding as u32,
      visibility: wgpu::ShaderStages::COMPUTE,
      ty: wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: min_binding_size.and_then(wgpu::BufferSize::new),
      },
      count: None,
    })
    .collect();
  let group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
    label: Some(label),
    entries: &entries,
  });
  let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
    label: Some(label),
    bind_group_layouts: &[Some(&group)],
    immediate_size: immediates,
  });
  (group, layout)
}

#[cfg(test)]
fn pipeline(
  device: &wgpu::Device,
  module: &wgpu::ShaderModule,
  entry: &str,
  constants: &[(&str, f64)],
) -> Pipeline {
  pipeline_with_layout(device, module, entry, entry, constants, None, None)
}

fn pipeline_with_layout(
  device: &wgpu::Device,
  module: &wgpu::ShaderModule,
  label: &str,
  entry: &str,
  constants: &[(&str, f64)],
  layout: Option<&wgpu::PipelineLayout>,
  cache: Option<&wgpu::PipelineCache>,
) -> Pipeline {
  device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
    label: Some(label),
    layout,
    module,
    entry_point: Some(entry),
    compilation_options: wgpu::PipelineCompilationOptions {
      constants,
      zero_initialize_workgroup_memory: false,
    },
    cache,
  })
}

pub use pass::Pass;
pub(crate) use pass::{
  AttendArgs, AttentionArgs, ConvGluArgs, CopyColsArgs, DepthwiseArgs, G3AttendArgs, G3KvPackArgs,
  G3RmsAddArgs, G4AttendArgs, G4HeadNormArgs, G4RmsAddArgs, GemvRmsArgs, Im2col2dArgs, KvCacheRef,
  MixNormArgs, PackArgs, Q3bAttendArgs, Q3bPackQ8Args, Q3bQkvArgs, Q35ArgmaxArgs, Q35AttendArgs,
  Q35AttnPrepArgs, Q35AttnPrepAt, Q35BatchLanes, Q35ConvArgs, Q35ConvAt, Q35GdnArgs, Q35GdnAt,
  Q35LaneMask, Q35LaneSlice, QkNormArgs, QkvNormPackArgs, RmsNormArgs, StackedOut,
  TigerAvgPoolArgs, TigerConvDims, TigerDwConvArgs, TigerGlobLnArgs, TigerImsArgs, TigerLnResDims,
  TigerPackDims, TigerQkvPostArgs, TigerScatterCtxArgs, TigerTransposeDims, ZapConvArgs,
  tiger_linear_view,
};

#[cfg(test)]
mod arena_slot_tests {
  use std::cell::RefCell;
  use std::rc::Rc;

  use super::ArenaSlot;

  /// Logs its name when dropped, to observe the order of drops and builds.
  struct Tracked(&'static str, Rc<RefCell<Vec<&'static str>>>);

  impl Drop for Tracked {
    fn drop(&mut self) {
      self.1.borrow_mut().push(self.0);
    }
  }

  #[test]
  fn arena_slot_drops_the_old_value_before_rebuilding() {
    let log = Rc::new(RefCell::new(Vec::new()));
    let slot = ArenaSlot::new();
    drop(slot.get_or_rebuild(|_| false, || Tracked("first", log.clone())));

    let kept = slot.get_or_rebuild(|_| true, || unreachable!("a kept value is not rebuilt"));
    assert!(matches!(kept.as_ref(), Some(Tracked("first", _))));
    drop(kept);

    let rebuilt = slot.get_or_rebuild(
      |_| false,
      || {
        log.borrow_mut().push("build");
        Tracked("second", log.clone())
      },
    );
    assert_eq!(*log.borrow(), ["first", "build"]);
    drop(rebuilt);
    drop(slot);
    assert_eq!(*log.borrow(), ["first", "build", "second"]);
  }
}

pub(super) const fn flash_causal_shape_ok(heads: usize, group: usize, hd: usize) -> bool {
  hd <= 128 && hd.is_multiple_of(8) && heads <= 0xffff && group <= 0xff
}

#[cfg(test)]
mod tests;
