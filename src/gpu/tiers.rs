// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU16, Ordering};

pub(super) use super::formats::GemmWeight;
use super::kernel::{
  Abi, ActiveOp, Binding, CompileCtx, Facts, Interface, Kernel, LazyOp, Op, OpSlot, Rejection,
  Slots, compile_def_cached,
};
use super::kernels::attention::{
  self, AttentionFast, FlashCoop8, FlashF16, FlashParams, FlashVec4, RelativeF16, RelativeVec4,
  ScoresKernel, ValuesKernel,
};
use super::kernels::cohere::Cohere;
use super::kernels::decode::Decode;
use super::kernels::gemm::{
  CompactReset, CompactResetKernel, F16Rows, Gemm, GemmF16CompactF16Kernel,
  GemmF16CompactF32Kernel, GemmF16CompactQ8Kernel, GemmF16Exact, GemmF16ExactF16Kernel,
  GemmF16ExactF32, GemmF16ExactF32Kernel, GemmF16ExactQ8Kernel, GemmF16F16, GemmF16F16Kernel,
  GemmF16F32, GemmF16F32Kernel, GemmF16Ovf, GemmF16OvfF32, GemmF16Q8, GemmF16Q8Kernel, GemmKernels,
  GemmTile, GemmWideKernel, GemvKernels, fast_gemm_constants, fast_gemm_def,
};
use super::kernels::gemma3::Gemma3;
use super::kernels::gemma4::Gemma4;
#[cfg(test)]
use super::kernels::ops_test::OpsTest;
use super::kernels::qwen3_batch::Qwen3Batch;
use super::kernels::qwen35::Qwen35;
use super::kernels::tiger::Tiger;
use super::kernels::zap::Zap;
use super::kernels::{self, FlashCausal, OpsKernels, SoftmaxKernel};
#[cfg(test)]
use super::pipeline;
use super::{
  Buffer, KernelId, KernelRejection, Linear, Pipeline, RejectionReason, SubgroupLayout,
  WEIGHT_TYPES, module_labeled, pipeline_with_layout,
};
use crate::Result;

/// Valid `gemm.wgsl` / `gemm_cpu` tile geometries (`cols × rows`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PortableTile {
  /// 128 × 64 (`gemm.wgsl`, `ROWS = 64`).
  Rows64,
  /// 128 × 32 (`gemm.wgsl`, `ROWS = 32`), used as the 16×16 tier's small-GEMM fallback.
  Rows32,
  /// 64 × 64 (`gemm_cpu`, `gemm64`), used on CPU adapters.
  Cpu,
}

impl PortableTile {
  pub(super) const fn dims(self) -> (u16, u16) {
    match self {
      Self::Rows64 => (128, 64),
      Self::Rows32 => (128, 32),
      Self::Cpu => (64, 64),
    }
  }

  /// Tile geometry for `w`: Q4_K stages half as many columns, so its kernels compile at 64
  /// columns.
  pub(super) const fn dims_for(self, w: GemmWeight) -> (u16, u16) {
    let (cols, rows) = self.dims();
    match (w, self) {
      (GemmWeight::Q4_K, Self::Rows64 | Self::Rows32) => (64, rows),
      _ => (cols, rows),
    }
  }
}

/// Which portable GEMM shader and tile geometry `Portable::new` compiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PortableGemmMode {
  /// `gemm.wgsl` (or `gemm_cpu` for [`PortableTile::Cpu`]).
  F32(PortableTile),
  /// `gemm_f16.wgsl` (64 × 64 and 64 × 32 tiles) on non-cooperative GPUs with `SHADER_F16`.
  F16,
}

/// Portable GEMM pipelines: `gemm_tile` / `gemm_cpu` (`F32`), `gemm_f16_*`
/// (`F16`), or compact `gemm_f16_16k_*` with indirect exact fallback (`F16Compact`), each
/// compiled lazily per weight type via [`Slots`].
pub(super) enum PortableGemm {
  /// `gemm_tile` or `gemm_cpu`, sharing `Abi<Gemm>`.
  F32(GemmKernels),
  /// `gemm_f16_{f32,f16,q8}` (64-column tiles, 4 bindings for F32/F16 and 5 for Q8_0).
  F16(F16Gemm),
  /// Compact `gemm_f16_16k_{f32,f16,q8}` (64×64) with separate indirect exact overflow module.
  F16Compact(F16CompactGemm),
}

/// Non-compact `gemm_f16_*` lazy caches and explicit layouts.
pub(super) struct F16Gemm {
  pub(super) f32_abi: Abi<GemmF16F32>,
  pub(super) f16_abi: Abi<GemmF16F16>,
  pub(super) q8_abi: Abi<GemmF16Q8>,
  pub(super) f32: Slots<GemmF16F32Kernel>,
  pub(super) f16: Slots<GemmF16F16Kernel>,
  pub(super) q8: Slots<GemmF16Q8Kernel>,
}

/// Compact `gemm_f16_16k_*` lazy caches and exact overflow fallback.
pub(super) struct F16CompactGemm {
  pub(super) ovf_abi: Abi<GemmF16Ovf>,
  pub(super) ovf_f32_abi: Abi<GemmF16OvfF32>,
  pub(super) f32: Slots<GemmF16CompactF32Kernel>,
  pub(super) f16: Slots<GemmF16CompactF16Kernel>,
  pub(super) q8: Slots<GemmF16CompactQ8Kernel>,
  pub(super) exact: CompactExact,
}

/// Separate exact F32 fallback pipelines for compact `gemm_f16_16k_*`.
pub(super) struct CompactExact {
  pub(super) abi: Abi<GemmF16Exact>,
  pub(super) f32_abi: Abi<GemmF16ExactF32>,
  pub(super) f32: Slots<GemmF16ExactF32Kernel>,
  f16: Slots<GemmF16ExactF16Kernel>,
  q8: Slots<GemmF16ExactQ8Kernel>,
}

impl CompactExact {
  fn new(device: &wgpu::Device) -> Self {
    Self {
      abi: Abi::new(device),
      f32_abi: Abi::new(device),
      f32: Slots::new(),
      f16: Slots::new(),
      q8: Slots::new(),
    }
  }

  pub(super) fn get_or_init(
    &self,
    ctx: CompileCtx<'_>,
    w: GemmWeight,
  ) -> Option<(&Pipeline, &wgpu::BindGroupLayout)> {
    match w {
      GemmWeight::F32 => {
        Some((self.f32.get(ctx, &self.f32_abi.layout, ()).ok()?, &self.f32_abi.bgl))
      }
      GemmWeight::F16 => Some((self.f16.get(ctx, &self.abi.layout, ()).ok()?, &self.abi.bgl)),
      GemmWeight::Q8_0 => Some((self.q8.get(ctx, &self.abi.layout, ()).ok()?, &self.abi.bgl)),
      _ => None,
    }
  }

  pub(super) fn probe_pipe(&self, ctx: CompileCtx<'_>) -> Option<&Pipeline> {
    self.f16.get(ctx, &self.abi.layout, ()).ok()
  }
}

/// Indirect dispatch args, per-workgroup overflow bitmask, and reset kernel for compact kernels
/// that spill out-of-range workgroups to an indirect exact fallback module.
pub(super) struct OverflowGuard {
  pub(super) ind: Buffer,
  pub(super) bits: Buffer,
  pub(super) reset_bg: wgpu::BindGroup,
  pub(super) reset: Pipeline,
}

impl OverflowGuard {
  /// `u32` words in the overflow bitmask (`4096 * 32 = 131,072` workgroups).
  pub(super) const WORDS: usize = 4096;
  pub(super) const MAX_WGS: usize = Self::WORDS * 32;

  pub(super) fn new(ctx: CompileCtx<'_>) -> Self {
    let device = ctx.device;
    let make = |size, usage| {
      let b = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage,
        mapped_at_creation: true,
      });
      let zeros = vec![0u8; size as usize];
      b.get_mapped_range_mut(..)
        .expect("freshly created buffer is mapped")
        .slice(..)
        .copy_from_slice(&zeros);
      b.unmap();
      b
    };
    let ind = make(16, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT);
    let bits = make((Self::WORDS * 4) as u64, wgpu::BufferUsages::STORAGE);
    let reset_abi = Abi::<CompactReset>::new(device);
    let reset_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
      label: None,
      layout: &reset_abi.bgl,
      entries: &[wgpu::BindGroupEntry { binding: 0, resource: ind.as_entire_binding() }],
    });
    let reset = super::kernel::compile_def_cached(
      ctx,
      &reset_abi.layout,
      CompactResetKernel::DEF,
      &OnceLock::new(),
      0,
    )
    .expect("compact_reset failed to compile");
    Self { ind, bits, reset_bg, reset }
  }

  /// Whether `grid` fits inside the bitmask (`<= MAX_WGS` workgroups).
  pub(super) const fn can_track(grid: [usize; 3]) -> bool {
    let Some(xy) = grid[0].checked_mul(grid[1]) else {
      return false;
    };
    let Some(n) = xy.checked_mul(grid[2]) else {
      return false;
    };
    n <= Self::MAX_WGS
  }
}

impl F16Gemm {
  fn new(device: &wgpu::Device) -> Self {
    Self {
      f32_abi: Abi::new(device),
      f16_abi: Abi::new(device),
      q8_abi: Abi::new(device),
      f32: Slots::new(),
      f16: Slots::new(),
      q8: Slots::new(),
    }
  }

  pub(super) fn get_or_init(
    &self,
    ctx: CompileCtx<'_>,
    w: GemmWeight,
    rows: F16Rows,
  ) -> Option<(&Pipeline, &wgpu::BindGroupLayout)> {
    match w {
      GemmWeight::F32 => {
        Some((self.f32.get(ctx, &self.f32_abi.layout, rows).ok()?, &self.f32_abi.bgl))
      }
      GemmWeight::F16 => {
        Some((self.f16.get(ctx, &self.f16_abi.layout, rows).ok()?, &self.f16_abi.bgl))
      }
      GemmWeight::Q8_0 => {
        Some((self.q8.get(ctx, &self.q8_abi.layout, rows).ok()?, &self.q8_abi.bgl))
      }
      _ => None,
    }
  }

  pub(super) fn probe_pipe(&self, ctx: CompileCtx<'_>) -> Option<&Pipeline> {
    self.f16.get(ctx, &self.f16_abi.layout, F16Rows::Rows32).ok()
  }
}

impl F16CompactGemm {
  fn new(device: &wgpu::Device) -> Self {
    Self {
      ovf_abi: Abi::new(device),
      ovf_f32_abi: Abi::new(device),
      f32: Slots::new(),
      f16: Slots::new(),
      q8: Slots::new(),
      exact: CompactExact::new(device),
    }
  }

  pub(super) fn get_or_init(
    &self,
    ctx: CompileCtx<'_>,
    w: GemmWeight,
  ) -> Option<(&Pipeline, &wgpu::BindGroupLayout)> {
    match w {
      GemmWeight::F32 => {
        Some((self.f32.get(ctx, &self.ovf_f32_abi.layout, ()).ok()?, &self.ovf_f32_abi.bgl))
      }
      GemmWeight::F16 => {
        Some((self.f16.get(ctx, &self.ovf_abi.layout, ()).ok()?, &self.ovf_abi.bgl))
      }
      GemmWeight::Q8_0 => {
        Some((self.q8.get(ctx, &self.ovf_abi.layout, ()).ok()?, &self.ovf_abi.bgl))
      }
      _ => None,
    }
  }

  pub(super) fn probe_pipe(&self, ctx: CompileCtx<'_>) -> Option<&Pipeline> {
    self.f16.get(ctx, &self.ovf_abi.layout, ()).ok()
  }
}

impl PortableGemm {
  pub(super) const fn is_f16(&self) -> bool {
    matches!(self, Self::F16(_) | Self::F16Compact(_))
  }

  pub(super) const fn is_compact(&self) -> bool {
    matches!(self, Self::F16Compact(_))
  }

  /// Picks the non-compact F16 or portable F32 GEMM pipeline (compiling it on first use), its
  /// shared bind-group layout, and its dispatch grid for `l` × `m`. Returns `None` for compact
  /// F16 (which dispatches through `Pass::run_guarded`) or unsupported F16 weight types.
  pub(super) fn pick_pipe<'a>(
    &'a self,
    ctx: CompileCtx<'_>,
    l: &Linear,
    m: usize,
  ) -> Option<(&'a Pipeline, &'a wgpu::BindGroupLayout, [usize; 3])> {
    let ty = l.weight.kind();
    match self {
      Self::F16(g) => {
        let cols = l.n.div_ceil(64);
        let (m4, m8) = (m.div_ceil(32), m.div_ceil(64));
        // Prefer 32-row tiles when 64-row tiles leave too few workgroups or pad more rows.
        let use_32 = m8 * cols < 64 || (m <= 224 && m4 * 32 < m8 * 64);
        let (rows, row_h) = if use_32 { (F16Rows::Rows32, 32) } else { (F16Rows::Rows64, 64) };
        let (pipe, bgl) = g.get_or_init(ctx, ty, rows)?;
        Some((pipe, bgl, [cols, m.div_ceil(row_h), 1]))
      }
      Self::F16Compact(_) => None,
      Self::F32(g) => {
        let (cols, rows) = g.tile.dims_for(ty);
        let pipe = Portable::get_f32_pipe(ctx, g, ty);
        Some((
          pipe,
          &g.abi.bgl,
          [l.n.div_ceil(usize::from(cols)), m.div_ceil(usize::from(rows)), 1],
        ))
      }
    }
  }
}

/// The portable kernels, which every adapter runs; `Fast` replaces some of them.
pub(super) struct Portable {
  pub(super) gemm: PortableGemm,
  pub(super) ops: OpsKernels,
  /// Lazy portable flash attention; `supports_on` checks `max_lds` and `head_dim` without
  /// compiling any shader.
  pub(super) flash: LazyOp<FlashVec4>,
  /// `None` when the adapter has `< 24 KiB` LDS without compact F16 GEMM; otherwise lazy
  /// `relative_portable` / `relative_16k`.
  pub(super) relative: Option<LazyOp<RelativeVec4>>,
  pub(super) scores: OpSlot<ScoresKernel>,
  pub(super) softmax: OpSlot<SoftmaxKernel>,
  pub(super) values: OpSlot<ValuesKernel>,
  /// Compiled on first use in tests only: test-only `kernels::ops_test::OpsTest` kernels.
  #[cfg(test)]
  ops_test: OnceLock<OpsTest>,
  /// Exponent-preserving `gemm_tile` (`staging_f32`), compiled lazily on first use by
  /// a [`Linear`] whose weights are not guaranteed to fit binary16. Shares `Gpu::gemm_abi`.
  pub(super) gemm_wide: Slots<GemmWideKernel>,
  /// Compiled on first use: only encoder–decoder models need them.
  pub(super) decoder: OnceLock<Decoder>,
  /// Compiled on first use: only GigaAM's Zapformer needs them.
  pub(super) zap: OnceLock<Zap>,
  /// Compiled on first use: only Cohere Transcribe needs them.
  pub(super) cohere: OnceLock<Cohere>,
  /// Compiled on first use: only Qwen3.5 hybrid translation models need them.
  pub(super) qwen35: OnceLock<Qwen35>,
  /// Compiled on first use: only Gemma 3 translation models need them.
  pub(super) gemma3: OnceLock<Gemma3>,
  /// Compiled on first use: batched Qwen3/MOSS decoder kernels.
  pub(super) qwen3_batch: OnceLock<Qwen3Batch>,
  /// Compiled on first use: only Gemma 4 translation models need them.
  pub(super) gemma4: OnceLock<Gemma4>,
  /// Compiled on first use: only DBS-TIGER-DnR separator needs them.
  pub(super) tiger: OnceLock<Tiger>,
}

/// Workgroup storage bytes of the full `128×64` F32-staged `gemm_wide` tile
/// (`576` activation quads + `1024` weight quads, 16 bytes each).
const WIDE_FULL_LDS: u32 = (576 + 1024) * 16;

/// Adapters below this workgroup storage limit run compact 2 KiB `gemm_f16_16k` (64×64 only).
pub(super) const F16_COMPACT_LDS: u32 = 24 * 1024;

/// Tile geometry `(cols, rows)` for `gemm_wide` given the adapter's workgroup storage limit.
/// Adapters below [`WIDE_FULL_LDS`] (e.g. mobile 16 KiB Vulkan parts) drop to `64×32`
/// (`AT = 288, WT = 512`, 12,800 B).
pub(super) const fn wide_tile(tile: PortableTile, max_lds: u32) -> (u16, u16) {
  if max_lds < WIDE_FULL_LDS { (64, 32) } else { tile.dims() }
}

impl Portable {
  pub(super) fn compile_f16_gemm(ctx: CompileCtx<'_>) -> CompileResult<PortableGemm> {
    let compact = ctx.device.limits().max_compute_workgroup_storage_size < F16_COMPACT_LDS;
    if compact {
      let g = F16CompactGemm::new(ctx.device);
      // Compile only the probe pipelines; the others compile on first use.
      g.f16.get(ctx, &g.ovf_abi.layout, ()).map_err(Clone::clone)?;
      g.exact.f16.get(ctx, &g.exact.abi.layout, ()).map_err(Clone::clone)?;
      Ok(PortableGemm::F16Compact(g))
    } else {
      let g = F16Gemm::new(ctx.device);
      g.f16.get(ctx, &g.f16_abi.layout, F16Rows::Rows32).map_err(Clone::clone)?;
      Ok(PortableGemm::F16(g))
    }
  }

  pub(super) fn get_f32_pipe<'a>(
    ctx: CompileCtx<'_>,
    g: &'a GemmKernels,
    w: GemmWeight,
  ) -> &'a Pipeline {
    match g.tile {
      PortableTile::Cpu => {
        g.cpu.get(ctx, &g.abi.layout, w).unwrap_or_else(|e| panic!("gemm64 failed: {e}"))
      }
      PortableTile::Rows64 | PortableTile::Rows32 => {
        let (cols, rows) = g.tile.dims_for(w);
        let tile = GemmTile::from_dims(cols, rows);
        g.f16_staged
          .get(ctx, &g.abi.layout, (w, tile))
          .unwrap_or_else(|e| panic!("gemm failed: {e}"))
      }
    }
  }

  pub(super) fn compile_f32_gemm(gemm_abi: &Abi<Gemm>, tile: PortableTile) -> PortableGemm {
    PortableGemm::F32(GemmKernels::new(gemm_abi.clone(), tile))
  }

  /// Selects the exponent-preserving GEMM (`staging_f32`) for weights that may exceed
  /// binary16, returning its pipeline, shared bind-group layout, and dispatch grid.
  pub(super) fn dispatch_wide<'a>(
    &'a self,
    ctx: CompileCtx<'_>,
    gemm_abi: &'a Abi<Gemm>,
    l: &Linear,
    m: usize,
  ) -> (&'a Pipeline, &'a wgpu::BindGroupLayout, [usize; 3]) {
    let ty = l.weight.kind();
    let max_lds = ctx.device.limits().max_compute_workgroup_storage_size;
    let (abi, slots, tile) = match &self.gemm {
      // `gemm_cpu` already stages weights in F32 (`wt64: array<f32, 2112>`).
      PortableGemm::F32(g) if g.tile == PortableTile::Cpu => {
        let (cols, rows) = PortableTile::Cpu.dims();
        let pipe = Self::get_f32_pipe(ctx, g, ty);
        return (
          pipe,
          &g.abi.bgl,
          [l.n.div_ceil(usize::from(cols)), m.div_ceil(usize::from(rows)), 1],
        );
      }
      PortableGemm::F32(g) => (&g.abi, &g.f32_staged, g.tile),
      PortableGemm::F16(_) | PortableGemm::F16Compact(_) => {
        (gemm_abi, &self.gemm_wide, PortableTile::Rows64)
      }
    };
    let (cols, rows) = wide_tile(tile, max_lds);
    let gt = GemmTile::from_dims(cols, rows);
    let pipe =
      slots.get(ctx, &abi.layout, (ty, gt)).unwrap_or_else(|e| panic!("gemm_wide failed: {e}"));
    (pipe, &abi.bgl, [l.n.div_ceil(usize::from(cols)), m.div_ceil(usize::from(rows)), 1])
  }

  pub(super) fn new(
    ctx: CompileCtx<'_>,
    gemm_abi: &Abi<Gemm>,
    gemm_mode: PortableGemmMode,
  ) -> Result<(Self, Vec<KernelRejection>)> {
    let device = ctx.device;
    let max_lds = device.limits().max_compute_workgroup_storage_size;
    let ops = OpsKernels::new(device);
    let mut rejected = Vec::new();
    let gemm = match gemm_mode {
      PortableGemmMode::F16 => match Self::compile_f16_gemm(ctx) {
        Ok(gemm) => gemm,
        Err(reason) => {
          let kernel =
            if max_lds < F16_COMPACT_LDS { KernelId::GemmF16Compact } else { KernelId::GemmF16 };
          rejected.push(KernelRejection::new(kernel, reason));
          Self::compile_f32_gemm(gemm_abi, PortableTile::Rows64)
        }
      },
      PortableGemmMode::F32(tile) => Self::compile_f32_gemm(gemm_abi, tile),
    };
    let flash = LazyOp::new(&attention::FLASH_PORTABLE);
    let relative = (max_lds >= F16_COMPACT_LDS || gemm.is_compact())
      .then(|| LazyOp::new(&attention::RELATIVE_PORTABLE));
    let scores = OpSlot::new(device);
    let softmax = OpSlot::new(device);
    let values = OpSlot::new(device);
    Ok((
      Self {
        gemm,
        ops,
        flash,
        relative,
        scores,
        softmax,
        values,
        #[cfg(test)]
        ops_test: OnceLock::new(),
        gemm_wide: Slots::new(),
        decoder: OnceLock::new(),
        zap: OnceLock::new(),
        cohere: OnceLock::new(),
        qwen35: OnceLock::new(),
        gemma3: OnceLock::new(),
        qwen3_batch: OnceLock::new(),
        gemma4: OnceLock::new(),
        tiger: OnceLock::new(),
      },
      rejected,
    ))
  }

  #[cfg(test)]
  pub(super) fn ops_test(&self, device: &wgpu::Device) -> &OpsTest {
    self.ops_test.get_or_init(|| OpsTest::new(device))
  }

  /// Whether a portable flash kernel runs heads of `head_dim` on this adapter without compiling.
  pub(super) fn portable_flash_supports(
    &self,
    facts: &Facts,
    head_dim: usize,
    relative: bool,
  ) -> bool {
    let probe = attention::probe_flash_params(head_dim);
    if relative {
      self.relative.as_ref().is_some_and(|op| op.supports(facts, &probe))
    } else {
      self.flash.supports(facts, &probe)
    }
  }
}

/// Compiled fast GEMM pipeline pair for one weight type: 4F-row (`short`) and 8F-row (`tall`).
#[derive(Clone)]
pub(super) struct GemmPair {
  pub(super) short: Pipeline,
  pub(super) tall: Pipeline,
}

/// Lazy cache of per-weight fast GEMM pipeline pairs for a cooperative-matrix [`FastTier`].
///
/// Neither `gemm_fast.wgsl` module nor any per-weight pipeline compiles at device load: each
/// weight type compiles and probes once on demand when first uploaded or dispatched.
pub(super) struct FastGemm {
  pub(super) tier: FastTier,
  used: AtomicU16,
  packed_module: OnceLock<CompileResult<wgpu::ShaderModule>>,
  f16_module: OnceLock<CompileResult<wgpu::ShaderModule>>,
  pairs: ByWeight<OnceLock<Option<GemmPair>>>,
}

const _: () = assert!(WEIGHT_TYPES <= 16, "AtomicU16 bitset fits every GemmWeight");

impl FastGemm {
  pub(super) fn new(tier: FastTier) -> Self {
    Self {
      tier,
      used: AtomicU16::new(0),
      packed_module: OnceLock::new(),
      f16_module: OnceLock::new(),
      pairs: ByWeight::new(|_| OnceLock::new()),
    }
  }

  /// Records `ty` as used during parallel weight upload without compiling or probing.
  pub(super) fn mark_used(&self, ty: GemmWeight) {
    self.used.fetch_or(1u16 << (ty as u8), Ordering::Relaxed);
  }

  pub(super) fn used_weights(&self) -> u16 {
    self.used.load(Ordering::Relaxed)
  }

  pub(super) fn is_initialized(&self, ty: GemmWeight) -> bool {
    self.pairs.get(ty).get().is_some()
  }

  /// Initializes the cached pair slot for `ty` if unset, returning whether this call set it.
  pub(super) fn set_pair(&self, ty: GemmWeight, pair: Option<GemmPair>) -> bool {
    let mut initialized = false;
    self.pairs.get(ty).get_or_init(|| {
      initialized = true;
      pair
    });
    initialized
  }

  pub(super) fn get_or_init(
    &self,
    ty: GemmWeight,
    init: impl FnOnce() -> Option<GemmPair>,
  ) -> Option<&GemmPair> {
    self.pairs.get(ty).get_or_init(init).as_ref()
  }

  /// Returns the cached shader module for `ty`, compiling it once on first request and reporting
  /// a compile error through `on_err` only on the failing compilation.
  pub(super) fn module_for(
    &self,
    device: &wgpu::Device,
    ty: GemmWeight,
    on_err: impl FnOnce(KernelId, RejectionReason),
  ) -> Option<&wgpu::ShaderModule> {
    // Naga 30 lacks width-changing `bitcast<vec2<f16>>(u32)`, so F16 weights use a second typed
    // view (`wf16`) at @binding(3) instead of round-tripping through `unpack2x16float`. WGSL
    // forbids one entry point from statically referencing both bindings at the same slot, so
    // compile a separate module selecting `fast_stage_f16` rather than duplicating `fn main`.
    let slot = match ty {
      GemmWeight::F16 => &self.f16_module,
      _ => &self.packed_module,
    };
    slot
      .get_or_init(|| {
        let def = fast_gemm_def(self.tier, ty);
        let res = try_compile(device, || module_labeled(device, Some(def.name), &def.wgsl()));
        if let Err(ref reason) = res {
          on_err(KernelId::GemmFast, reason.clone());
        }
        res
      })
      .as_ref()
      .ok()
  }

  /// Compiles the `4F` (`short`) and `8F` (`tall`) cooperative GEMM pipelines for `ty`.
  pub(super) fn compile_pair(
    &self,
    ctx: CompileCtx<'_>,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    ty: GemmWeight,
  ) -> CompileResult<GemmPair> {
    let label = fast_gemm_def(self.tier, ty).name;
    try_compile(ctx.device, || {
      let short_c = fast_gemm_constants(self.tier, ty, false);
      let tall_c = fast_gemm_constants(self.tier, ty, true);
      GemmPair {
        short: pipeline_with_layout(
          ctx.device,
          shader,
          label,
          "main",
          &short_c,
          Some(layout),
          ctx.cache,
        ),
        tall: pipeline_with_layout(
          ctx.device,
          shader,
          label,
          "main",
          &tall_c,
          Some(layout),
          ctx.cache,
        ),
      }
    })
  }

  /// Number of fast GEMM pipelines currently kept (2 per initialized weight type).
  #[cfg(test)]
  pub(super) fn compiled_count(&self) -> usize {
    self.pairs.0.iter().filter(|s| s.get().is_some_and(Option::is_some)).count() * 2
  }
}

/// A single fast implementation with a once-only layout check. Flash pipelines join the
/// startup submission. Other pipelines compile and probe on the first supported dispatch.
pub(super) struct ProbedOp<I: Interface> {
  op: LazyOp<I>,
  kernel: KernelId,
  expected: Option<SubgroupLayout>,
  accepted: OnceLock<bool>,
}

impl<I: Interface> ProbedOp<I> {
  pub(super) fn new(
    op: &'static Op<I>,
    kernel: KernelId,
    expected: Option<SubgroupLayout>,
  ) -> Self {
    assert_eq!(op.0.len(), 1, "one probe per pipeline");
    Self { op: LazyOp::new(op), kernel, expected, accepted: OnceLock::new() }
  }

  /// Precompile for the batched startup submission without a second pipeline cache.
  pub(super) fn prepare(
    op: &'static Op<I>,
    ctx: CompileCtx<'_>,
    facts: &Facts,
    expected: Option<SubgroupLayout>,
  ) -> std::result::Result<Self, Rejection> {
    let mut tier = Self::new(op, op.0[0].id.expect("tracked probe"), expected);
    tier.op.prepare(ctx, facts)?;
    Ok(tier)
  }

  fn supports(&self, facts: &Facts, params: &I::Params) -> bool {
    self.accepted.get() != Some(&false) && self.op.supports(facts, params)
  }

  #[cfg(test)]
  pub(super) fn runtime_state(&self, kernel: &str) -> Option<super::kernel::TierOutcome> {
    use super::kernel::TierOutcome;
    self.op.is_compiled(kernel).then(|| {
      if self.accepted.get() == Some(&true) { TierOutcome::Selected } else { TierOutcome::Compiled }
    })
  }

  /// Record a failed readback or layout exactly once, even on concurrent first dispatches.
  fn accept(
    &self,
    read: impl FnOnce() -> CompileResult<SubgroupLayout>,
    reject: impl FnOnce(KernelRejection),
  ) -> bool {
    *self.accepted.get_or_init(|| {
      let result = read().and_then(|got| {
        let expected = self.expected;
        let valid = match expected {
          Some(layout) => got == layout,
          None => super::Gpu::subgroup_aligned(got),
        };
        if valid { Ok(()) } else { Err(RejectionReason::ProbeLayout { got, expected }) }
      });
      if let Err(reason) = result {
        reject(KernelRejection::new(self.kernel, reason));
        return false;
      }
      true
    })
  }

  pub(super) fn pick(
    &self,
    gpu: &super::Gpu,
    params: &I::Params,
  ) -> Option<(&Pipeline, &wgpu::BindGroupLayout, [u32; 3])> {
    if let Some(&accepted) = self.accepted.get() {
      return if accepted { self.op.pick_prepared(params) } else { None };
    }
    let target =
      self.op.pick(gpu.compile_ctx(), &gpu.op_facts(), params, |r| gpu.record_lazy_rejected(r))?;
    self
      .accept(
        || {
          let spec = ProbeSpec::of_interface::<I>(Some((target.0, target.1)));
          let got = gpu.run_probes_raw(&[spec])?;
          #[cfg(test)]
          if gpu.accept_noop_probes {
            return Ok(self.expected.unwrap_or(SubgroupLayout::new(32.0, 4.0)));
          }
          match got.as_slice() {
            &[actual] => Ok(actual),
            _ => {
              Err(RejectionReason::DeviceError(format!("unexpected readback length {}", got.len())))
            }
          }
        },
        |r| gpu.record_lazy_rejected(r),
      )
      .then_some(target)
  }

  pub(super) fn dispatch(
    &self,
    pass: &mut super::Pass<'_>,
    bind: &I::Bind<'_>,
    params: &I::Params,
  ) -> bool {
    let Some((pipe, bgl, grid)) = self.pick(pass.gpu(), params) else { return false };
    pass.dispatch_typed_shared::<I>(pipe, bgl, bind, params, grid);
    true
  }
}

impl ProbedOp<kernels::ConvGlu> {
  pub(super) fn conv_glu(abi: &Abi<kernels::ConvGlu>) -> Self {
    let mut op = Self::new(
      &kernels::CONV_GLU_FAST,
      KernelId::ConvGluFast,
      Some(SubgroupLayout::new(32.0, 4.0)),
    );
    op.op.share_abi(abi);
    op
  }
}

/// Only the binding types differ between flash implementations.
pub(super) enum Flash {
  Subgroup(ProbedOp<FlashVec4>),
  Matrix8(ProbedOp<FlashCoop8>),
  Matrix16(ProbedOp<FlashF16>),
}

impl Flash {
  pub(super) fn supports(&self, facts: &Facts, head_dim: usize) -> bool {
    let p = attention::probe_flash_params(head_dim);
    match self {
      Self::Subgroup(op) => op.supports(facts, &p),
      Self::Matrix8(op) => op.supports(facts, &p),
      Self::Matrix16(op) => op.supports(facts, &p),
    }
  }

  pub(super) fn is_subgroup(&self) -> bool {
    matches!(self, Self::Subgroup(_))
  }

  #[cfg(test)]
  pub(super) fn packs_f16(&self) -> bool {
    !matches!(self, Self::Matrix8(_))
  }

  #[cfg(test)]
  pub(super) fn runtime_state(&self, kernel: &str) -> Option<super::kernel::TierOutcome> {
    match self {
      Self::Subgroup(op) => op.runtime_state(kernel),
      Self::Matrix8(op) => op.runtime_state(kernel),
      Self::Matrix16(op) => op.runtime_state(kernel),
    }
  }

  pub(super) fn probe_target(&self) -> (&Pipeline, &wgpu::BindGroupLayout) {
    match self {
      Self::Subgroup(op) => op.op.probe_target(),
      Self::Matrix8(op) => op.op.probe_target(),
      Self::Matrix16(op) => op.op.probe_target(),
    }
  }

  pub(super) fn accept(&self, got: SubgroupLayout, rejected: &mut Vec<KernelRejection>) -> bool {
    let reject = |r| rejected.push(r);
    match self {
      Self::Subgroup(op) => op.accept(|| Ok(got), reject),
      Self::Matrix8(op) => op.accept(|| Ok(got), reject),
      Self::Matrix16(op) => op.accept(|| Ok(got), reject),
    }
  }

  pub(super) fn dispatch(
    &self,
    pass: &mut super::Pass<'_>,
    qk: &Buffer,
    v: &Buffer,
    o: &Buffer,
    params: &FlashParams,
  ) -> bool {
    match self {
      Self::Subgroup(op) => {
        op.dispatch(pass, &attention::FlashVec4Bind { fl_qk: qk, fl_v: v, fl_o: o }, params)
      }
      Self::Matrix8(op) => op.dispatch(pass, &attention::FlashCoop8Bind { qk, v, o }, params),
      Self::Matrix16(op) => op.dispatch(pass, &attention::FlashF16Bind { qk, v, o }, params),
    }
  }

  pub(super) fn dispatch_batched(
    &self,
    pass: &mut super::Pass<'_>,
    qk: &Buffer,
    o: &Buffer,
    params: &FlashParams,
    chunks: u32,
  ) {
    let Self::Subgroup(op) = self else {
      panic!("attention_batched requires Subgroup flash");
    };
    let (pipe, bgl, [gx, gy, _]) =
      op.pick(pass.gpu(), params).expect("attention_batched head_dim unsupported by flash_sg");
    pass.dispatch_typed_shared::<FlashVec4>(
      pipe,
      bgl,
      &attention::FlashVec4Bind { fl_qk: qk, fl_v: qk, fl_o: o },
      params,
      [gx, gy, chunks],
    );
  }
}

/// Both subgroup and Matrix16 use the packed F16 interface, with distinct probe IDs.
pub(super) enum Relative {
  F16(ProbedOp<RelativeF16>),
  Matrix8(ProbedOp<AttentionFast>),
}

impl Relative {
  pub(super) fn f16(id: KernelId) -> Self {
    Self::F16(ProbedOp::new(&attention::RELATIVE_F16, id, None))
  }

  pub(super) fn matrix8() -> Self {
    Self::Matrix8(ProbedOp::new(
      &attention::ATTENTION_FAST,
      KernelId::RelativeFast,
      Some(SubgroupLayout::new(32.0, 1.0)),
    ))
  }

  pub(super) fn supports(&self, facts: &Facts, head_dim: usize) -> bool {
    let p = attention::probe_flash_params(head_dim);
    match self {
      Self::F16(op) => op.supports(facts, &p),
      Self::Matrix8(op) => op.supports(facts, &p),
    }
  }

  #[cfg(test)]
  pub(super) fn packs_f16(&self) -> bool {
    matches!(self, Self::F16(_))
  }

  #[cfg(test)]
  pub(super) fn runtime_state(&self, kernel: &str) -> Option<super::kernel::TierOutcome> {
    match self {
      Self::F16(op) => op.runtime_state(kernel),
      Self::Matrix8(op) => op.runtime_state(kernel),
    }
  }

  pub(super) fn dispatch(
    &self,
    pass: &mut super::Pass<'_>,
    qk: &Buffer,
    v: &Buffer,
    pos: &Buffer,
    o: &Buffer,
    params: &FlashParams,
  ) -> bool {
    match self {
      Self::F16(op) => op.dispatch(
        pass,
        &attention::RelativeF16Bind { rl_qk: qk, rl_v: v, rl_pos: pos, rl_o: o },
        params,
      ),
      Self::Matrix8(op) => op.dispatch(
        pass,
        &attention::AttentionFastBind { att_qk: qk, att_v: v, att_pos: pos, att_o: o },
        params,
      ),
    }
  }
}

/// Compiled non-GEMM fast kernels (before their subgroup layout probes).
///
/// Only the upfront probe kernels compile here (`layer_norm_fast` + `flash_coop8` on Matrix8,
/// `flash_f16` on Matrix16); `conv_glu_fast`, `attention_fast`, `relative_f16`, and fast GEMMs
/// compile and probe lazily on first use.
pub(super) struct FastPipelines {
  pub(super) layer_norm: Option<Pipeline>,
  pub(super) attention: Option<Flash>,
}

/// Cooperative-matrix tile edge length for fast kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MatrixSize {
  /// 8×8 cooperative matrices (Apple GPUs).
  M8,
  /// 16×16 cooperative matrices (NVIDIA and AMD RADV GPUs).
  M16,
}

impl MatrixSize {
  pub(super) const fn dim(self) -> u16 {
    match self {
      Self::M8 => 8,
      Self::M16 => 16,
    }
  }
}

/// One entry per [`GemmWeight`], indexed by enum instead of raw ints.
#[derive(Clone)]
pub(super) struct ByWeight<T>([T; WEIGHT_TYPES]);

impl<T> ByWeight<T> {
  pub(super) fn new(f: impl FnMut(GemmWeight) -> T) -> Self {
    Self(GemmWeight::ALL.map(f))
  }

  pub(super) const fn get(&self, w: GemmWeight) -> &T {
    &self.0[w as usize]
  }
}

impl<T> ByWeight<Option<T>> {
  pub(super) fn unwrap_all(self) -> Option<ByWeight<T>> {
    let mut out = Vec::with_capacity(WEIGHT_TYPES);
    for v in self.0 {
      out.push(v?);
    }
    out.try_into().ok().map(ByWeight)
  }
}

/// Whether the 16×16 Wave64 cooperative GEMM pairs two row tiles per workgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RowTiling {
  Single,
  Paired,
}

/// 16×16 cooperative-matrix subgroup width and GEMM row tiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Matrix16 {
  /// 32-lane subgroups (NVIDIA Vulkan).
  Wave32,
  /// 64-lane subgroups (AMD RADV Vulkan).
  Wave64(RowTiling),
}

/// Supported cooperative-matrix tile size and subgroup layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FastTier {
  /// 8×8 cooperative matrices on 32-lane subgroups (Apple GPUs).
  Matrix8,
  /// 16×16 cooperative matrices on 32- or 64-lane subgroups.
  Matrix16(Matrix16),
}

impl FastTier {
  pub(super) const fn matrix_size(self) -> MatrixSize {
    match self {
      Self::Matrix8 => MatrixSize::M8,
      Self::Matrix16(_) => MatrixSize::M16,
    }
  }

  pub(super) const fn wave(self) -> u16 {
    match self {
      Self::Matrix8 | Self::Matrix16(Matrix16::Wave32) => 32,
      Self::Matrix16(Matrix16::Wave64(_)) => 64,
    }
  }
}

/// Result of compiling or probing a GPU kernel/tier, carrying a typed [`RejectionReason`].
pub(super) type CompileResult<T> = std::result::Result<T, RejectionReason>;

/// Keeps `Ok(value)` or pushes a [`KernelRejection`] onto `rejected` and returns `None`.
pub(super) fn keep_or_reject<T>(
  result: CompileResult<T>,
  kernel: KernelId,
  rejected: &mut Vec<KernelRejection>,
) -> Option<T> {
  match result {
    Ok(v) => Some(v),
    Err(reason) => {
      rejected.push(KernelRejection::new(kernel, reason));
      None
    }
  }
}

/// Runs `build` inside wgpu's per-thread internal and validation error scopes; returns
/// [`RejectionReason::Compile`] with joined error text if any error fired.
pub(super) fn try_compile<T>(device: &wgpu::Device, build: impl FnOnce() -> T) -> CompileResult<T> {
  // Error scopes are per thread and pop in LIFO order.
  let scopes = [wgpu::ErrorFilter::Internal, wgpu::ErrorFilter::Validation]
    .map(|f| device.push_error_scope(f));
  let out = build();
  let errors: Vec<String> = scopes
    .into_iter()
    .rev()
    .filter_map(|s| pollster::block_on(s.pop()))
    .map(|e| {
      let msg = e.to_string();
      let trimmed = msg.trim();
      if trimmed.is_empty() { format!("{e:?}") } else { trimmed.to_owned() }
    })
    .collect();
  if errors.is_empty() { Ok(out) } else { Err(RejectionReason::Compile(errors.join("; "))) }
}

fn prepare_flash<I: Interface>(
  op: &'static Op<I>,
  ctx: CompileCtx<'_>,
  facts: &Facts,
  expected: SubgroupLayout,
) -> CompileResult<ProbedOp<I>> {
  let name = op.0[0].def.name;
  ProbedOp::prepare(op, ctx, facts, Some(expected)).map_err(|r| match r {
    Rejection::Compile { reason, .. } => reason,
    Rejection::DoesNotFit(why) => RejectionReason::Compile(format!("{name}: {why}")),
    Rejection::MissingCaps(caps) => {
      RejectionReason::Compile(format!("{name}: missing caps ({})", caps.describe()))
    }
  })
}

/// Compiles the non-GEMM fast kernels for `tier` using shared `Abi`s and `Op<I>` chains; fast
/// GEMMs compile lazily per weight type via [`FastGemm`]. Returns the error text if the core
/// cooperative kernels fail.
pub(super) fn compile_fast(
  ctx: CompileCtx<'_>,
  tier: FastTier,
  facts: &Facts,
  ops: &OpsKernels,
) -> CompileResult<FastPipelines> {
  let expected = SubgroupLayout::new(f32::from(tier.wave()), 4.0);
  let (layer_norm, attention) = match tier {
    FastTier::Matrix8 => {
      let ln = compile_def_cached(
        ctx,
        &ops.layer_norm.abi.layout,
        kernels::LayerNormFastKernel::DEF,
        &OnceLock::new(),
        0,
      )?;
      let flash = prepare_flash(&attention::FLASH_COOP8, ctx, facts, expected)?;
      (Some(ln), Some(Flash::Matrix8(flash)))
    }
    FastTier::Matrix16(m16) => {
      let op = match m16 {
        Matrix16::Wave32 => &attention::FLASH_F16_W32,
        Matrix16::Wave64(_) => &attention::FLASH_F16_W64,
      };
      (None, Some(Flash::Matrix16(prepare_flash(op, ctx, facts, expected)?)))
    }
  };
  Ok(FastPipelines { layer_norm, attention })
}

/// Compiles a single WGSL entry point inside error scopes; returns the error text if validation
/// or compilation fails.
#[cfg(test)]
pub(super) fn compile_pipeline(
  device: &wgpu::Device,
  source: &str,
  entry: &str,
) -> CompileResult<Pipeline> {
  try_compile(device, || {
    let shader = module_labeled(device, Some(entry), source);
    pipeline(device, &shader, entry, &[])
  })
}

/// Kernels for one decoder token: `gemv` and `embed` per weight type, `attend`, `combine`, `pack`
/// and, with the fast tier, a LayerNorm of one row. With the fast tier their reductions are
/// subgroup's.
pub(super) struct Decoder {
  pub(super) layer_norm_sg: bool,
  pub(super) gemvs: GemvKernels,
  pub(super) decode: Decode,
  pub(super) flash_causal: Option<ActiveOp<FlashCausal>>,
}

/// Returns the index of the single `read_write` binding in `binds`.
const fn single_rw_binding(binds: &[Binding]) -> usize {
  let mut found = None;
  let mut i = 0;
  while i < binds.len() {
    if matches!(binds[i].access.as_bytes(), b"read_write") {
      assert!(found.is_none(), "probe interface must have exactly one read_write binding");
      found = Some(i);
    }
    i += 1;
  }
  match found {
    Some(idx) => idx,
    None => panic!("probe interface must have one read_write binding"),
  }
}

/// Dispatch shape for one subgroup-layout probe inside [`Gpu::run_probes_raw`].
pub(super) struct ProbeSpec<'a> {
  pub(super) target: Option<(&'a Pipeline, &'a wgpu::BindGroupLayout)>,
  pub(super) bindings: usize,
  pub(super) output: usize,
  pub(super) params: usize,
}

impl<'a> ProbeSpec<'a> {
  pub(super) const fn of_interface<I: Interface>(
    target: Option<(&'a Pipeline, &'a wgpu::BindGroupLayout)>,
  ) -> Self {
    Self {
      target,
      bindings: I::BINDS.len(),
      output: single_rw_binding(I::BINDS),
      params: I::PARAMS.len(),
    }
  }

  /// Like [`Self::of_interface`] for interfaces with multiple `read_write` bindings, checking at
  /// compile time that `output` is writable.
  pub(super) const fn of_interface_out<I: Interface>(
    target: Option<(&'a Pipeline, &'a wgpu::BindGroupLayout)>,
    output: usize,
  ) -> Self {
    assert!(output < I::BINDS.len(), "probe output index out of bounds");
    assert!(
      matches!(I::BINDS[output].access.as_bytes(), b"read_write"),
      "probe output binding must be read_write"
    );
    Self { target, bindings: I::BINDS.len(), output, params: I::PARAMS.len() }
  }
}

#[derive(Default)]
pub(super) struct Fast {
  /// Active cooperative-matrix tier after its upfront subgroup-layout probe passed.
  pub(super) tier: Option<FastTier>,
  /// Lazy per-weight fast GEMM cache; `None` when no cooperative tier is active or when
  /// `MetalGemm::Tensor` passed its probe on Apple M5+.
  pub(super) gemm: Option<FastGemm>,
  pub(super) layer_norm: Option<Pipeline>,
  pub(super) conv_glu: Option<ProbedOp<kernels::ConvGlu>>,
  /// Active fast non-relative flash attention (`flash_coop8`, `flash_f16`, or `flash_sg`).
  pub(super) attention: Option<Flash>,
  /// Lazy fast relative flash attention (`attention_fast` or `relative_f16`).
  pub(super) relative: Option<Relative>,
  /// Metal passthrough GEMM (tensor or simdgroup) replacing the 8×8 cooperative one.
  pub(super) metal_gemm: Option<MetalGemm>,
  /// Subgroup `rel_attn_stream_sg` pipeline for `head_dim = 128` after its alignment probe.
  #[cfg(test)]
  pub(super) rel_attn_stream: Option<(Abi<kernels::ops_test::RelAttnStreamSg>, Pipeline)>,
  /// Subgroup-reduction `layer_norm` and LayerNorm-mode `conv_glu` (compiled into `Portable::ops`
  /// slots) on non-cooperative subgroup-capable GPUs (`subgroups[0] >= 32`).
  pub(super) layer_norm_sg: bool,
  pub(super) conv_glu_ln_sg: bool,
}

impl Fast {
  pub(super) const fn has_tensor(&self) -> bool {
    matches!(self.metal_gemm, Some(MetalGemm::Tensor(_)))
  }
}

/// Metal passthrough GEMM replacing the 8×8 cooperative one on Apple GPUs.
pub(super) enum MetalGemm {
  /// The GEMM on the Metal 4 tensor API, in place of the 8×8 one at any size.
  Tensor(TensorGemm),
  /// `gemm_simd.metal` per weight type, in place of the 8×8 one on Apple GPUs without the tensor
  /// API (`None` for weight types not exported by `gemm_simd.metal`).
  Simd(ByWeight<Option<Pipeline>>),
}

/// `gemm_tensor.metal`: `cast` and per weight type the GEMM.
pub(super) struct TensorGemm {
  pub(super) cast_abi: Abi<kernels::gemm::Cast>,
  pub(super) cast: Pipeline,
  pub(super) gemm: ByWeight<Pipeline>,
}
