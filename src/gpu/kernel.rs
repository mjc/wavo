// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Single declaration per GPU interface and per kernel; the WGSL header, explicit bind-group
//! layout, immediate size checks, lazy pipeline slots, and tier selection derive from it.

use std::fmt::Write as _;
use std::marker::PhantomData;
use std::sync::OnceLock;

use bytemuck::Pod;

use super::tiers::{CompileResult, try_compile};
use super::{Buffer, KernelId, KernelRejection, Pipeline, RejectionReason};

/// Maximum immediate-data payload size requested on wgpu devices.
pub(super) const MAX_IMMEDIATES: usize = 32;

/// A 4-byte scalar shared by Rust `#[repr(C)]` immediate structs, WGSL, and MSL.
///
/// # Safety
/// The implementor must be a 4-byte plain value (or `#[repr(transparent)]` over one) with no
/// padding and no invalid bit patterns.
pub(super) unsafe trait Scalar: Copy + 'static {
  const WGSL: &'static str;
  const MSL: &'static str;
}

// SAFETY: `u32` is a 4-byte plain scalar with no padding or invalid bit patterns.
unsafe impl Scalar for u32 {
  const WGSL: &'static str = "u32";
  const MSL: &'static str = "uint";
}

// SAFETY: `f32` is a 4-byte plain scalar with no padding or invalid bit patterns.
unsafe impl Scalar for f32 {
  const WGSL: &'static str = "f32";
  const MSL: &'static str = "float";
}

/// Select a whole section at compile time. Scan past its end to catch duplicate names.
/// Keep indentation on the first line and whitespace inside the section.
pub(crate) const fn wgsl_section(src: &'static str, name: &'static str) -> &'static str {
  const MARKER: &[u8] = b"// @section ";
  let bytes = src.as_bytes();
  let mut offset = 0;
  let mut found = false;
  let mut inside = false;
  let mut start = 0;
  let mut end = 0;
  while offset < bytes.len() {
    let line = offset;
    while offset < bytes.len() && bytes[offset] != b'\n' {
      offset += 1;
    }
    let stop = if offset > line && bytes[offset - 1] == b'\r' { offset - 1 } else { offset };
    let mut i = 0;
    while i < MARKER.len() && line + i < stop && bytes[line + i] == MARKER[i] {
      i += 1;
    }
    if i == MARKER.len() {
      let at = line + i;
      inside = stop - at == name.len();
      let mut j = 0;
      while inside && j < name.len() {
        inside = bytes[at + j] == name.as_bytes()[j];
        j += 1;
      }
      if inside {
        assert!(!found, "duplicate WGSL section");
        found = true;
      }
    } else if inside {
      let mut first = line;
      while first < stop && bytes[first].is_ascii_whitespace() {
        first += 1;
      }
      if first == stop {
        offset += 1;
        continue;
      }
      if end == 0 {
        start = line;
      }
      end = stop;
    }
    offset += 1;
  }
  assert!(found, "missing WGSL section");
  // Both offsets fall on line boundaries, so these are UTF-8 boundaries too.
  src.split_at(end).0.split_at(start).1
}

/// Retain the original per-file license line in assembled shaders, including cache keys.
/// Inline fragments (packed accessors, aliases, etc.) have no file header.
#[derive(Clone, Copy)]
pub(super) struct Source {
  pub text: &'static str,
  header: &'static str,
  #[cfg(test)]
  pub section: Option<(&'static str, &'static str)>,
}

impl Source {
  pub const fn inline(text: &'static str) -> Self {
    Self {
      text,
      header: "",
      #[cfg(test)]
      section: None,
    }
  }

  pub const fn section(src: &'static str, _path: &'static str, name: &'static str) -> Self {
    let mut end = 0;
    while src.as_bytes()[end] != b'\n' {
      end += 1;
    }
    Self {
      text: wgsl_section(src, name),
      header: src.split_at(end + 1).0,
      #[cfg(test)]
      section: Some((_path, name)),
    }
  }

  fn append(self, out: &mut String) {
    out.push_str(self.header);
    out.push_str(self.text);
    if !self.text.ends_with('\n') {
      out.push('\n');
    }
  }
}

macro_rules! section {
  ($file:literal, $name:literal) => {
    const {
      crate::gpu::kernel::Source::section(
        include_str!(concat!("../", $file, ".wgsl")),
        concat!($file, ".wgsl"),
        $name,
      )
    }
  };
}
pub(super) use section;

/// A WGSL fragment and the fragments it depends on. Stored as a `static`, so its address is its
/// identity during deduplicated DAG assembly.
pub(super) struct Frag {
  pub src: Source,
  pub uses: &'static [&'static Frag],
}

/// One immediate-parameter field declared by [`interface!`].
pub(super) struct Field {
  pub name: &'static str,
  pub wgsl: &'static str,
  pub msl: &'static str,
}

/// One storage-buffer binding declared by [`interface!`].
pub(super) struct Binding {
  pub name: &'static str,
  pub access: &'static str,
  pub elem: &'static str,
}

/// Shared parameter layout and storage-buffer signature for one or more kernels.
pub(super) trait Interface: 'static {
  const NAME: &'static str;
  type Params: Pod;
  type Bind<'a>;
  const PARAMS: &'static [Field];
  const BINDS: &'static [Binding];
  fn with_buffers<R>(b: &Self::Bind<'_>, f: impl FnOnce(&[&Buffer]) -> R) -> R;
}

/// Compile-time specialization axis (for example weight type or batch cap).
pub(super) trait Axis: Copy + 'static {
  const COUNT: usize;
  fn index(self) -> usize;
  fn constants(index: usize, out: &mut Vec<(&'static str, f64)>);
}

impl Axis for () {
  const COUNT: usize = 1;

  fn index(self) -> usize {
    0
  }

  fn constants(_: usize, _: &mut Vec<(&'static str, f64)>) {}
}

impl<A: Axis, B: Axis> Axis for (A, B) {
  const COUNT: usize = A::COUNT * B::COUNT;

  fn index(self) -> usize {
    self.0.index() * B::COUNT + self.1.index()
  }

  fn constants(i: usize, out: &mut Vec<(&'static str, f64)>) {
    A::constants(i / B::COUNT, out);
    B::constants(i % B::COUNT, out);
  }
}

/// Adapter capabilities required by a declared kernel.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Caps(pub u8);

impl Caps {
  pub const PORTABLE: Self = Self(0);
  pub const SUBGROUP: Self = Self(1);
  pub const F16: Self = Self(2);
  pub const COOP: Self = Self(4);

  pub const fn has(self, needed: Self) -> bool {
    self.0 & needed.0 == needed.0
  }

  pub const fn or(self, other: Self) -> Self {
    Self(self.0 | other.0)
  }

  pub const fn missing(self, needed: Self) -> Self {
    Self(needed.0 & !self.0)
  }

  /// Human-readable comma-separated capability names (for `wavo debug`).
  pub fn describe(self) -> String {
    let mut names = Vec::new();
    if self.has(Self::SUBGROUP) {
      names.push("subgroup");
    }
    if self.has(Self::F16) {
      names.push("f16");
    }
    if self.has(Self::COOP) {
      names.push("coop");
    }
    if names.is_empty() { "portable".into() } else { names.join("+") }
  }

  pub fn from_features(features: wgpu::Features) -> Self {
    let mut bits = 0u8;
    if features.contains(wgpu::Features::SUBGROUP) {
      bits |= Self::SUBGROUP.0;
    }
    if features.contains(wgpu::Features::SHADER_F16) {
      bits |= Self::F16.0;
    }
    if features.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX) {
      bits |= Self::COOP.0;
    }
    Self(bits)
  }

  #[cfg(test)]
  pub fn to_naga(self) -> naga::valid::Capabilities {
    use naga::valid::Capabilities as N;
    let mut c = N::IMMEDIATES | N::SHADER_FLOAT16_IN_FLOAT32;
    if self.has(Self::SUBGROUP) {
      c |= N::SUBGROUP;
    }
    if self.has(Self::F16) {
      c |= N::SHADER_FLOAT16;
    }
    if self.has(Self::COOP) {
      c |= N::SUBGROUP_BARRIER | N::COOPERATIVE_MATRIX;
    }
    c
  }
}

/// Type-erased metadata for a declared kernel, consumed by the compiler and shader checks.
pub(super) struct Def {
  pub name: &'static str,
  pub body: Source,
  pub uses: &'static [&'static Frag],
  pub needs: Caps,
  pub wg: u32,
  pub params: &'static [Field],
  pub binds: &'static [Binding],
  pub variants: usize,
  pub constants: fn(usize, &mut Vec<(&'static str, f64)>),
}

impl std::fmt::Debug for Def {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.write_str(self.name)
  }
}

impl Def {
  /// Assembles the full WGSL module: required `enable` directives, `WG`, generated `Params`
  /// and `@binding` declarations, each transitively used [`Frag`] once in dependency order, and
  /// the kernel body.
  pub fn wgsl(&self) -> String {
    fn visit(frag: &'static Frag, seen: &mut Vec<&'static Frag>) {
      if seen.iter().any(|&s| std::ptr::eq(s, frag)) {
        return;
      }
      for &dep in frag.uses {
        visit(dep, seen);
      }
      seen.push(frag);
    }

    let mut frags = Vec::new();
    for &frag in self.uses {
      visit(frag, &mut frags);
    }

    let frag_bytes: usize = frags.iter().map(|f| f.src.header.len() + f.src.text.len() + 2).sum();
    let mut s = String::with_capacity(1024 + self.body.text.len() + frag_bytes);
    if self.needs.has(Caps::F16) {
      s += "enable f16;\n";
    }
    if self.needs.has(Caps::COOP) {
      s += "enable wgpu_cooperative_matrix;\n";
    }
    let _ = writeln!(s, "const WG: u32 = {}u;\n", self.wg);
    if !self.params.is_empty() {
      s += "struct Params {\n";
      for f in self.params {
        let _ = writeln!(s, "  {}: {},", f.name, f.wgsl);
      }
      s += "}\n\nvar<immediate> p: Params;\n\n";
    }
    for (i, b) in self.binds.iter().enumerate() {
      let _ = writeln!(
        s,
        "@group(0) @binding({i}) var<storage, {}> {}: array<{}>;",
        b.access, b.name, b.elem
      );
    }
    s.push('\n');
    for frag in frags {
      frag.src.append(&mut s);
      s.push('\n');
    }
    self.body.append(&mut s);
    s
  }
}

/// A typed kernel bound to one [`Interface`] and one specialization [`Axis`].
pub(super) trait Kernel: Copy + 'static {
  type Abi: Interface;
  type Axis: Axis;
  const DEF: &'static Def;
  fn grid(p: &<Self::Abi as Interface>::Params) -> [u32; 3];
}

/// Explicit bind-group and pipeline layout shared by every kernel implementing `I`.
pub(super) struct Abi<I: Interface> {
  pub bgl: wgpu::BindGroupLayout,
  pub layout: wgpu::PipelineLayout,
  _marker: PhantomData<I>,
}

impl<I: Interface> Clone for Abi<I> {
  fn clone(&self) -> Self {
    Self { bgl: self.bgl.clone(), layout: self.layout.clone(), _marker: PhantomData }
  }
}

impl<I: Interface> Abi<I> {
  pub fn new(device: &wgpu::Device) -> Self {
    let bindings: Vec<_> =
      I::BINDS.iter().map(|b| (b.access == "read", elem_bytes(b.elem))).collect();
    let (bgl, layout) = super::shared_pipeline_layout(
      device,
      I::NAME,
      &bindings,
      std::mem::size_of::<I::Params>() as u32,
    );
    Self { bgl, layout, _marker: PhantomData }
  }
}

/// Element byte size for `min_binding_size` validation at bind-group creation.
pub(super) fn elem_bytes(elem: &str) -> Option<u64> {
  match elem {
    "f16" => Some(2),
    "f32" | "u32" | "i32" | "vec2<f16>" | "atomic<u32>" => Some(4),
    "vec2<f32>" | "vec2<u32>" | "vec2<i32>" | "vec4<f16>" => Some(8),
    "vec4<f32>" | "vec4<u32>" | "vec4<i32>" => Some(16),
    _ => None,
  }
}

enum SlotStore {
  Single(OnceLock<CompileResult<Pipeline>>),
  Multi {
    module: OnceLock<CompileResult<wgpu::ShaderModule>>,
    pipes: Box<[OnceLock<CompileResult<Pipeline>>]>,
  },
}

/// Borrowed device and optional driver [`wgpu::PipelineCache`] threaded through every production
/// pipeline compilation path.
#[derive(Clone, Copy)]
pub(super) struct CompileCtx<'a> {
  pub device: &'a wgpu::Device,
  pub cache: Option<&'a wgpu::PipelineCache>,
}

impl<'a> CompileCtx<'a> {
  pub const fn new(device: &'a wgpu::Device, cache: Option<&'a wgpu::PipelineCache>) -> Self {
    Self { device, cache }
  }
}

/// Lazy per-variant pipeline cache for one kernel; compiles both the shader module and each
/// requested specialization once inside wgpu error scopes, keeping typed [`RejectionReason`]s.
/// Single-variant kernels store their pipeline inline and drop the temporary `ShaderModule`
/// immediately after pipeline creation.
pub(super) struct Slots<K: Kernel> {
  store: SlotStore,
  _marker: PhantomData<K>,
}

impl<K: Kernel> Slots<K> {
  pub fn new() -> Self {
    let store = if K::DEF.variants == 1 {
      SlotStore::Single(OnceLock::new())
    } else {
      SlotStore::Multi {
        module: OnceLock::new(),
        pipes: (0..K::DEF.variants).map(|_| OnceLock::new()).collect(),
      }
    };
    Self { store, _marker: PhantomData }
  }

  pub fn get(
    &self,
    ctx: CompileCtx<'_>,
    layout: &wgpu::PipelineLayout,
    variant: K::Axis,
  ) -> std::result::Result<&Pipeline, &RejectionReason> {
    self.get_tracked(ctx, layout, variant).map_err(|(reason, _)| reason)
  }

  /// Like [`Self::get`], also returning whether this call ran the initial compile attempt so
  /// callers can record compile failures once without duplicating entries.
  pub fn get_tracked(
    &self,
    ctx: CompileCtx<'_>,
    layout: &wgpu::PipelineLayout,
    variant: K::Axis,
  ) -> std::result::Result<&Pipeline, (&RejectionReason, bool)> {
    let i = variant.index();
    let mut freshly = false;
    let res = match &self.store {
      SlotStore::Single(slot) => {
        debug_assert_eq!(i, 0, "single-variant kernel index must be 0");
        slot.get_or_init(|| {
          freshly = true;
          compile_single(ctx, layout, K::DEF, i)
        })
      }
      SlotStore::Multi { module, pipes } => pipes[i].get_or_init(|| {
        freshly = true;
        compile_def_cached(ctx, layout, K::DEF, module, i)
      }),
    };
    match res {
      Ok(pipe) => Ok(pipe),
      Err(reason) => Err((reason, freshly)),
    }
  }

  #[cfg(test)]
  pub fn is_cached(&self, variant: K::Axis) -> bool {
    match &self.store {
      SlotStore::Single(slot) => {
        debug_assert_eq!(variant.index(), 0, "single-variant kernel index must be 0");
        slot.get().is_some()
      }
      SlotStore::Multi { pipes, .. } => pipes[variant.index()].get().is_some(),
    }
  }

  #[cfg(test)]
  pub fn compiled_count(&self) -> usize {
    match &self.store {
      SlotStore::Single(slot) => usize::from(matches!(slot.get(), Some(Ok(_)))),
      SlotStore::Multi { pipes, .. } => {
        pipes.iter().filter(|s| matches!(s.get(), Some(Ok(_)))).count()
      }
    }
  }
}

/// Shared explicit bind-group/pipeline layout paired with a lazy [`Slots`] cache for one kernel.
pub(super) struct OpSlot<K: Kernel> {
  pub abi: Abi<K::Abi>,
  pub slots: Slots<K>,
}

impl<K: Kernel> OpSlot<K> {
  pub fn new(device: &wgpu::Device) -> Self {
    Self::with_abi(Abi::new(device))
  }

  pub fn with_abi(abi: Abi<K::Abi>) -> Self {
    Self { abi, slots: Slots::new() }
  }

  pub fn get(
    &self,
    ctx: CompileCtx<'_>,
    variant: K::Axis,
  ) -> std::result::Result<&Pipeline, &RejectionReason> {
    self.slots.get(ctx, &self.abi.layout, variant)
  }

  #[cfg(test)]
  pub fn compiled_count(&self) -> usize {
    self.slots.compiled_count()
  }
}

/// Shared explicit layout and lazy pipeline caches for a portable/subgroup kernel pair.
pub(super) struct SgPair<P, S>
where
  P: Kernel,
  S: Kernel<Abi = P::Abi, Axis = P::Axis>,
{
  pub abi: Abi<P::Abi>,
  pub portable: Slots<P>,
  pub subgroup: Slots<S>,
}

impl<P, S> SgPair<P, S>
where
  P: Kernel,
  S: Kernel<Abi = P::Abi, Axis = P::Axis>,
{
  pub fn new(device: &wgpu::Device) -> Self {
    Self::with_abi(Abi::new(device))
  }

  pub fn with_abi(abi: Abi<P::Abi>) -> Self {
    Self { abi, portable: Slots::new(), subgroup: Slots::new() }
  }

  /// Resolves the subgroup variant when `use_sg` is true and it compiles cleanly; on subgroup
  /// compile failure calls `on_reject` once and falls back to the portable sibling sharing `abi`.
  pub fn resolve(
    &self,
    ctx: CompileCtx<'_>,
    use_sg: bool,
    variant: P::Axis,
    on_reject: impl FnOnce(KernelRejection),
  ) -> std::result::Result<&Pipeline, &RejectionReason> {
    if use_sg {
      match self.subgroup.get_tracked(ctx, &self.abi.layout, variant) {
        Ok(pipe) => return Ok(pipe),
        Err((reason, freshly)) => {
          if freshly {
            let detail = match reason {
              RejectionReason::Compile(msg) => {
                RejectionReason::Compile(format!("{}: {msg}", S::DEF.name))
              }
              other => other.clone(),
            };
            on_reject(KernelRejection::new(KernelId::OpsSg, detail));
          }
        }
      }
    }
    self.portable.get(ctx, &self.abi.layout, variant)
  }

  /// Resolves `variant`, falling back to portable on subgroup failure and panicking only if the
  /// portable fallback itself fails to compile.
  pub fn get_or_panic(
    &self,
    ctx: CompileCtx<'_>,
    use_sg: bool,
    variant: P::Axis,
    on_reject: impl FnOnce(KernelRejection),
  ) -> &Pipeline {
    self
      .resolve(ctx, use_sg, variant, on_reject)
      .unwrap_or_else(|e| panic!("portable {} failed: {e}", P::DEF.name))
  }

  #[cfg(test)]
  pub fn compiled_count(&self) -> usize {
    self.portable.compiled_count() + self.subgroup.compiled_count()
  }
}

fn compile_shader(device: &wgpu::Device, def: &Def) -> CompileResult<wgpu::ShaderModule> {
  try_compile(device, || {
    let desc = wgpu::ShaderModuleDescriptor {
      label: Some(def.name),
      source: wgpu::ShaderSource::Wgsl(def.wgsl().into()),
    };
    // SAFETY: the bundled kernels only index inside the buffers their callers size for them.
    unsafe { device.create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked()) }
  })
}

fn compile_variant(
  ctx: CompileCtx<'_>,
  layout: &wgpu::PipelineLayout,
  def: &Def,
  shader: &wgpu::ShaderModule,
  variant: usize,
) -> CompileResult<Pipeline> {
  let mut constants = Vec::new();
  (def.constants)(variant, &mut constants);
  try_compile(ctx.device, || {
    super::pipeline_with_layout(
      ctx.device,
      shader,
      def.name,
      "main",
      &constants,
      Some(layout),
      ctx.cache,
    )
  })
}

fn compile_single(
  ctx: CompileCtx<'_>,
  layout: &wgpu::PipelineLayout,
  def: &Def,
  variant: usize,
) -> CompileResult<Pipeline> {
  let shader = compile_shader(ctx.device, def)?;
  compile_variant(ctx, layout, def, &shader, variant)
}

pub(super) fn compile_def_cached(
  ctx: CompileCtx<'_>,
  layout: &wgpu::PipelineLayout,
  def: &Def,
  module: &OnceLock<CompileResult<wgpu::ShaderModule>>,
  variant: usize,
) -> CompileResult<Pipeline> {
  let compiled_module = module.get_or_init(|| compile_shader(ctx.device, def));
  let shader = compiled_module.as_ref().map_err(Clone::clone)?;
  compile_variant(ctx, layout, def, shader, variant)
}

/// Adapter capabilities and limits inspected by tier rules; built from a device or synthesized in
/// tests.
#[derive(Clone, Copy, Debug)]
pub(super) struct Facts {
  pub backend: wgpu::Backend,
  pub caps: Caps,
  pub min_subgroup: u32,
  pub max_subgroup: u32,
  pub max_lds: u32,
  /// Subgroup width proven by a probe dispatch, overriding conservative driver minimums such as
  /// `wgpu-hal` Metal's hardcoded `subgroup_min_size = 4`.
  pub probed_wave: Option<u32>,
}

impl Facts {
  pub fn from_device(
    backend: wgpu::Backend,
    device: &wgpu::Device,
    subgroups: [u32; 2],
    probed_wave: Option<u32>,
  ) -> Self {
    Self {
      backend,
      caps: Caps::from_features(device.features()),
      min_subgroup: subgroups[0],
      max_subgroup: subgroups[1],
      max_lds: device.limits().max_compute_workgroup_storage_size,
      probed_wave,
    }
  }

  /// Returns the probed subgroup width when available, otherwise the adapter's reported minimum.
  pub const fn effective_min_subgroup(&self) -> u32 {
    match self.probed_wave {
      Some(wave) => wave,
      None => self.min_subgroup,
    }
  }
}

/// Why an [`Op`] candidate was not kept on an adapter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Rejection {
  MissingCaps(Caps),
  DoesNotFit(&'static str),
  Compile { id: Option<KernelId>, reason: RejectionReason },
}

impl Rejection {
  /// Extracts a [`KernelRejection`] when compilation failed for a tracked [`KernelId`].
  pub fn kernel_rejection(&self) -> Option<KernelRejection> {
    match self {
      Self::Compile { id: Some(id), reason } => Some(KernelRejection::new(*id, reason.clone())),
      _ => None,
    }
  }
}

/// One implementation of an [`Interface`] and the load-time and per-dispatch rules guarding it.
pub(super) struct Candidate<I: Interface> {
  pub def: &'static Def,
  pub id: Option<KernelId>,
  pub grid: fn(&I::Params) -> [u32; 3],
  /// Decided once at load: `Err` states why the adapter cannot run this tier.
  pub fits: fn(&Facts) -> std::result::Result<(), &'static str>,
  /// Decided per dispatch for shapes a fast tier does not accept.
  pub takes: fn(&I::Params) -> bool,
}

impl<I: Interface> Candidate<I> {
  fn check(&self, facts: &Facts) -> Result<(), Rejection> {
    if !facts.caps.has(self.def.needs) {
      return Err(Rejection::MissingCaps(facts.caps.missing(self.def.needs)));
    }
    (self.fits)(facts).map_err(Rejection::DoesNotFit)
  }

  pub const fn of<K: Kernel<Abi = I>>(
    id: Option<KernelId>,
    fits: fn(&Facts) -> std::result::Result<(), &'static str>,
    takes: fn(&I::Params) -> bool,
  ) -> Self {
    Self { def: K::DEF, id, grid: K::grid, fits, takes }
  }
}

/// A compiled candidate kept by [`Op::choose`].
pub(super) struct Selected<I: Interface> {
  pub candidate: &'static Candidate<I>,
  pub pipeline: Pipeline,
}

/// Compiled tier chain and shared layout for one [`Op`].
pub(super) struct ActiveOp<I: Interface> {
  pub abi: Abi<I>,
  tiers: Box<[Selected<I>]>,
}

impl<I: Interface> ActiveOp<I> {
  /// First compiled tier whose `takes(params)` predicate accepts `params`, with its grid.
  pub fn pick(&self, params: &I::Params) -> Option<(&Selected<I>, [u32; 3])> {
    self.tiers.iter().find(|s| (s.candidate.takes)(params)).map(|s| (s, (s.candidate.grid)(params)))
  }

  /// Whether candidate `kernel` was compiled and kept in this active op.
  #[cfg(test)]
  pub fn has_compiled(&self, kernel: &str) -> bool {
    self.tiers.iter().any(|s| s.candidate.def.name == kernel)
  }
}

/// Outcome of evaluating one [`Op`] candidate against adapter facts (or live compilation/probing).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum TierOutcome {
  /// Passed capability and `fits` checks without compiling a shader or running a probe.
  Eligible,
  /// Compiled cleanly at runtime (not yet known to have passed a probe).
  #[cfg(test)]
  Compiled,
  /// Compiled and accepted by its runtime probe.
  #[cfg(test)]
  Selected,
  MissingCaps(Caps),
  DoesNotFit(&'static str),
  #[cfg(test)]
  Compile(String),
}

/// One row of a typed tier-selection report for `wavo debug` and tests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct TierEntry {
  pub op: &'static str,
  pub kernel: &'static str,
  pub outcome: TierOutcome,
}

impl std::fmt::Display for TierEntry {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match &self.outcome {
      TierOutcome::Eligible => write!(f, "{} -> {}: eligible", self.op, self.kernel),
      #[cfg(test)]
      TierOutcome::Compiled => write!(f, "{} -> {}: compiled", self.op, self.kernel),
      #[cfg(test)]
      TierOutcome::Selected => write!(f, "{} -> {}: selected", self.op, self.kernel),
      TierOutcome::MissingCaps(caps) => {
        write!(f, "{} -> {}: missing caps ({})", self.op, self.kernel, caps.describe())
      }
      TierOutcome::DoesNotFit(why) => {
        write!(f, "{} -> {}: does not fit ({why})", self.op, self.kernel)
      }
      #[cfg(test)]
      TierOutcome::Compile(err) => {
        let one_line = err.split_whitespace().collect::<Vec<_>>().join(" ");
        write!(f, "{} -> {}: compile error ({one_line})", self.op, self.kernel)
      }
    }
  }
}

/// Ordered candidate kernels for one op, fastest first with the portable tier last.
pub(super) struct Op<I: Interface>(pub &'static [Candidate<I>]);

impl<I: Interface> Op<I> {
  /// Evaluates each candidate's capability and `fits` checks without creating a device or
  /// compiling any shader, appending typed [`TierEntry`] rows to `out`.
  pub fn evaluate(&self, op_name: &'static str, facts: &Facts, out: &mut Vec<TierEntry>) {
    for c in self.0 {
      let outcome = if !facts.caps.has(c.def.needs) {
        TierOutcome::MissingCaps(facts.caps.missing(c.def.needs))
      } else if let Err(why) = (c.fits)(facts) {
        TierOutcome::DoesNotFit(why)
      } else {
        TierOutcome::Eligible
      };
      out.push(TierEntry { op: op_name, kernel: c.def.name, outcome });
    }
  }

  /// Whether any candidate fits `facts` and accepts `params`, without creating a layout or
  /// compiling any shader.
  pub fn supports_on(&self, facts: &Facts, params: &I::Params) -> bool {
    self
      .0
      .iter()
      .any(|c| facts.caps.has(c.def.needs) && (c.fits)(facts).is_ok() && (c.takes)(params))
  }

  /// Compiles every candidate allowed by `facts`, pushing each skipped or failed candidate and
  /// its typed [`Rejection`] into `rejected`. Returns `None` without allocating a layout when no
  /// candidate compiles.
  pub fn choose(
    &self,
    ctx: CompileCtx<'_>,
    facts: &Facts,
    rejected: &mut Vec<(&'static Def, Rejection)>,
  ) -> Option<ActiveOp<I>> {
    let mut abi = None;
    let mut tiers = Vec::with_capacity(self.0.len());
    for c in self.0 {
      if let Err(reason) = c.check(facts) {
        rejected.push((c.def, reason));
        continue;
      }
      let abi = abi.get_or_insert_with(|| Abi::<I>::new(ctx.device));
      match compile_def_cached(ctx, &abi.layout, c.def, &OnceLock::new(), 0) {
        Ok(pipeline) => tiers.push(Selected { candidate: c, pipeline }),
        Err(reason) => rejected.push((c.def, Rejection::Compile { id: c.id, reason })),
      }
    }
    (!tiers.is_empty()).then(|| ActiveOp {
      abi: abi.expect("non-empty tiers initializes abi"),
      tiers: tiers.into_boxed_slice(),
    })
  }
}

/// Lazy per-candidate pipeline cache for one [`Op`]: checks capabilities and `fits` without
/// creating a layout or compiling any shader until the first matching dispatch.
pub(super) struct LazyOp<I: Interface> {
  op: &'static Op<I>,
  abi: OnceLock<Abi<I>>,
  pipes: Box<[OnceLock<CompileResult<Pipeline>>]>,
}

impl<I: Interface> LazyOp<I> {
  pub fn new(op: &'static Op<I>) -> Self {
    Self { op, abi: OnceLock::new(), pipes: (0..op.0.len()).map(|_| OnceLock::new()).collect() }
  }

  /// Compile the sole candidate for a batched startup probe, before any shape is known.
  pub fn prepare(&mut self, ctx: CompileCtx<'_>, facts: &Facts) -> Result<(), Rejection> {
    let candidate = &self.op.0[0];
    candidate.check(facts)?;
    let abi = self.abi.get_or_init(|| Abi::new(ctx.device));
    let pipe = compile_def_cached(ctx, &abi.layout, candidate.def, &OnceLock::new(), 0)
      .map_err(|reason| Rejection::Compile { id: candidate.id, reason })?;
    self.pipes[0] = OnceLock::from(Ok(pipe));
    Ok(())
  }

  /// After a successful probe only the shape varies between dispatches.
  pub fn pick_prepared(
    &self,
    params: &I::Params,
  ) -> Option<(&Pipeline, &wgpu::BindGroupLayout, [u32; 3])> {
    let candidate = &self.op.0[0];
    if !(candidate.takes)(params) {
      return None;
    }
    let (pipe, bgl) = self.probe_target();
    Some((pipe, bgl, (candidate.grid)(params)))
  }

  pub fn share_abi(&mut self, abi: &Abi<I>) {
    self.abi = OnceLock::from(abi.clone());
  }

  pub fn probe_target(&self) -> (&Pipeline, &wgpu::BindGroupLayout) {
    let pipe = self.pipes[0].get().and_then(|res| res.as_ref().ok()).expect("precompiled probe");
    (pipe, &self.abi.get().expect("precompiled layout").bgl)
  }

  /// Whether any candidate fits `facts` and accepts `params`, without compiling any pipeline.
  pub fn supports(&self, facts: &Facts, params: &I::Params) -> bool {
    self.op.supports_on(facts, params)
  }

  /// Whether candidate `kernel` has compiled cleanly in this cache.
  #[cfg(test)]
  pub fn is_compiled(&self, kernel: &str) -> bool {
    self
      .op
      .0
      .iter()
      .zip(&self.pipes)
      .any(|(c, slot)| c.def.name == kernel && matches!(slot.get(), Some(Ok(_))))
  }

  /// Marks every candidate as having failed lazy compilation so tests can exercise fallbacks.
  #[cfg(test)]
  pub fn force_compile_failure(&self, msg: &str) {
    for slot in &self.pipes {
      let _ = slot.set(Err(RejectionReason::Compile(msg.to_owned())));
    }
  }

  /// First candidate that fits `facts`, accepts `params`, and compiles cleanly, with its shared
  /// bind-group layout and dispatch grid. Calls `on_reject` at most once per failing candidate.
  pub fn pick(
    &self,
    ctx: CompileCtx<'_>,
    facts: &Facts,
    params: &I::Params,
    mut on_reject: impl FnMut(KernelRejection),
  ) -> Option<(&Pipeline, &wgpu::BindGroupLayout, [u32; 3])> {
    for (i, c) in self.op.0.iter().enumerate() {
      if c.check(facts).is_err() || !(c.takes)(params) {
        continue;
      }
      let abi = self.abi.get_or_init(|| Abi::<I>::new(ctx.device));
      let mut freshly = false;
      let res = self.pipes[i].get_or_init(|| {
        freshly = true;
        compile_def_cached(ctx, &abi.layout, c.def, &OnceLock::new(), 0)
      });
      match res {
        Ok(pipeline) => return Some((pipeline, &abi.bgl, (c.grid)(params))),
        Err(reason) if freshly => {
          if let Some(id) = c.id {
            on_reject(KernelRejection::new(id, reason.clone()));
          }
        }
        Err(_) => {}
      }
    }
    None
  }
}

/// Renders an interface's `Params` struct for a `.metal` kernel.
pub(super) fn msl_params(fields: &[Field]) -> String {
  let body: String = fields.iter().map(|f| format!("  {} {};\n", f.msl, f.name)).collect();
  format!("struct Params {{\n{body}}};\n")
}

/// Declares an [`Interface`] with a `#[repr(C)]` `bytemuck::Pod` `Params` struct (checked at
/// compile time to be 4-byte-packed `Scalar`s totaling at most 32 bytes) and a typed `Bind<'a>`.
macro_rules! interface {
  ($(#[$doc:meta])* $vis:vis $abi:ident,
   $params:ident { $($(#[$fd:meta])* $f:ident: $ft:ty),+ $(,)? },
   $bind:ident { $($(#[$bd:meta])* $b:ident: $acc:ident $elem:ty),+ $(,)? } $(,)?) => {
    #[derive(Clone, Copy)]
    #[repr(C)]
    $vis struct $params { $($(#[$fd])* pub $f: $ft),+ }

    const _: () = {
      const fn assert_scalar<T: crate::gpu::kernel::Scalar>() {}
      $(assert_scalar::<$ft>();)+
      assert!(std::mem::size_of::<$params>() == 4 * [$(stringify!($f)),+].len());
      assert!(
        std::mem::size_of::<$params>() <= crate::gpu::kernel::MAX_IMMEDIATES,
        "Params exceed 32 bytes"
      );
    };

    // SAFETY: `repr(C)` over 4-byte `Scalar` fields only (asserted above), so no padding or
    // invalid bit patterns exist.
    unsafe impl bytemuck::Zeroable for $params {}
    // SAFETY: same as `Zeroable` above.
    unsafe impl bytemuck::Pod for $params {}

    crate::gpu::kernel::interface!(
      @emit $(#[$doc])* $vis $abi,
      params_ty: $params,
      params_meta: &[$(crate::gpu::kernel::Field {
        name: stringify!($f),
        wgsl: <$ft as crate::gpu::kernel::Scalar>::WGSL,
        msl: <$ft as crate::gpu::kernel::Scalar>::MSL,
      }),+],
      $bind { $($(#[$bd])* $b: $acc $elem),+ }
    );
  };
  ($(#[$doc:meta])* $vis:vis $abi:ident,
   no_params,
   $bind:ident { $($(#[$bd:meta])* $b:ident: $acc:ident $elem:ty),+ $(,)? } $(,)?) => {
    crate::gpu::kernel::interface!(
      @emit $(#[$doc])* $vis $abi,
      params_ty: (),
      params_meta: &[],
      $bind { $($(#[$bd])* $b: $acc $elem),+ }
    );
  };
  ($(#[$doc:meta])* $vis:vis $abi:ident,
   params: $base:ident,
   $bind:ident { $($(#[$bd:meta])* $b:ident: $acc:ident $elem:ty),+ $(,)? } $(,)?) => {
    crate::gpu::kernel::interface!(
      @emit $(#[$doc])* $vis $abi,
      params_ty: <$base as crate::gpu::kernel::Interface>::Params,
      params_meta: <$base as crate::gpu::kernel::Interface>::PARAMS,
      $bind { $($(#[$bd])* $b: $acc $elem),+ }
    );
  };
  (@emit $(#[$doc:meta])* $vis:vis $abi:ident,
   params_ty: $params_ty:ty,
   params_meta: $params_meta:expr,
   $bind:ident { $($(#[$bd:meta])* $b:ident: $acc:ident $elem:ty),+ $(,)? }) => {
    $(#[$doc])*
    #[derive(Clone, Copy)]
    $vis struct $abi;

    #[derive(Clone, Copy)]
    $vis struct $bind<'a> { $($(#[$bd])* pub $b: &'a crate::gpu::Buffer),+ }

    const _: () = {
      const fn assert_access(acc: &str) {
        match acc.as_bytes() {
          b"read" | b"read_write" => {}
          _ => panic!("binding access must be `read` or `read_write`"),
        }
      }
      $(assert_access(stringify!($acc));)+
      assert!([$(stringify!($b)),+].len() <= 8);
    };

    impl crate::gpu::kernel::Interface for $abi {
      const NAME: &'static str = stringify!($abi);
      type Params = $params_ty;
      type Bind<'a> = $bind<'a>;
      const PARAMS: &'static [crate::gpu::kernel::Field] = $params_meta;
      const BINDS: &'static [crate::gpu::kernel::Binding] = &[$(crate::gpu::kernel::Binding {
        name: stringify!($b),
        access: stringify!($acc),
        elem: stringify!($elem),
      }),+];

      fn with_buffers<R>(b: &Self::Bind<'_>, f: impl FnOnce(&[&crate::gpu::Buffer]) -> R) -> R {
        f(&[$(b.$b),+])
      }
    }
  };
}

/// Declare a family's lazy slots and constructor together. Constructor arguments after
/// the semicolon are stored as fields. An explicit initializer can share a sibling's ABI.
/// The kernel declarations themselves remain the sole source of the ALL inventory.
macro_rules! bundle {
  ($(#[$doc:meta])* $name:ident ($($device:ident)?; $($arg:ident: $ty:ty),* $(,)?) {
    $(@let $local:ident = $init:expr;)*
    $($field:ident: $slot:ident<$($kernel:ty),+> $(= $value:expr)? ,)+
  }) => {
    $(#[$doc])*
    pub(in crate::gpu) struct $name {
      $(pub(in crate::gpu) $arg: $ty,)*
      $(pub(in crate::gpu) $field: $slot<$($kernel),+>,)+
    }

    impl $name {
      pub(in crate::gpu) fn new($($device: &wgpu::Device,)? $($arg: $ty),*) -> Self {
        $(let device = $device;)?
        $(let $local = $init;)*
        Self {
          $($field: crate::gpu::kernel::bundle!(@init $slot, device $(, $value)?),)+
          $($arg,)*
        }
      }
    }
  };
  (@init Slots, $device:ident) => { Slots::new() };
  (@init $slot:ident, $device:ident) => { $slot::new($device) };
  (@init $slot:ident, $device:ident, $value:expr) => { $value };
}
pub(super) use bundle;

/// Declares typed [`Kernel`] marker structs (including paired portable/subgroup variants sharing
/// body, ABI, workgroup size, axis, and grid) and collects every [`Def`] into `ALL`.
macro_rules! kernels {
  // Inline interfaces reuse all of interface!'s packing, scalar and binding checks.
  (@abi $abi:ident, $params:ident $fields:tt, $bind:ident $bindings:tt) => {
    crate::gpu::kernel::interface!(pub(in crate::gpu) $abi, $params $fields, $bind $bindings);
  };
  (@abi $abi:ident, no_params, $bind:ident $bindings:tt) => {
    crate::gpu::kernel::interface!(pub(in crate::gpu) $abi, no_params, $bind $bindings);
  };
  (@abi $abi:ident, $base:ident, $bind:ident $bindings:tt) => {
    crate::gpu::kernel::interface!(pub(in crate::gpu) $abi, params: $base, $bind $bindings);
  };
  (@emit $all:ident; $($rest:tt)+) => {
    crate::gpu::kernel::kernels!(@munch $all; []; $($rest)+);
  };
  (@munch $all:ident; [$($acc:ident),*]; ) => {
    /// Every declared kernel in this module, so shader validation cannot skip one.
    #[cfg(test)]
    pub(super) const $all: &[&crate::gpu::kernel::Def] =
      &[$(<$acc as crate::gpu::kernel::Kernel>::DEF),*];
  };
  (@munch $all:ident; [$($acc:ident),*];
   $(#[$doc:meta])* pair $p_ty:ident = $p_name:literal / $s_ty:ident = $s_name:literal: $abi:ident {
     $(params: $params:ident $({$($fields:tt)*})?, binds: $bind:ident $bindings:tt,)?
     body: $body:expr,
     uses: [$($frag:ident),* $(,)?],
     portable: [$($p_frag:ident),* $(,)?],
     subgroup: [$($s_frag:ident),* $(,)?],
     wg: $wg:literal,
     axis: $axis:ty,
     grid: |$p:pat_param| $grid:expr $(,)?
   } $($rest:tt)*) => {
    $(crate::gpu::kernel::kernels!(@abi $abi, $params $({$($fields)*})?, $bind $bindings);)?
    crate::gpu::kernel::kernels!(@one $(#[$doc])* $p_ty = $p_name: $abi {
      body: $body,
      uses: [$($frag,)* $($p_frag),*],
      needs: crate::gpu::kernel::Caps::PORTABLE,
      wg: $wg,
      axis: $axis,
      grid: |$p| $grid,
    });
    crate::gpu::kernel::kernels!(@one $(#[$doc])* $s_ty = $s_name: $abi {
      body: $body,
      uses: [$($frag,)* $($s_frag),*],
      needs: crate::gpu::kernel::Caps::SUBGROUP,
      wg: $wg,
      axis: $axis,
      grid: |$p| $grid,
    });
    crate::gpu::kernel::kernels!(@munch $all; [$($acc,)* $p_ty, $s_ty]; $($rest)*);
  };
  (@munch $all:ident; [$($acc:ident),*];
   $(#[$doc:meta])* $ty:ident = $name:literal: $abi:ident {
     $(params: $params:ident $({$($fields:tt)*})?, binds: $bind:ident $bindings:tt,)?
     body: $body:expr,
     uses: [$($frag:ident),* $(,)?],
     needs: $needs:expr,
     wg: $wg:literal,
     axis: $axis:ty,
     grid: |$p:pat_param| $grid:expr $(,)?
   } $($rest:tt)*) => {
    $(crate::gpu::kernel::kernels!(@abi $abi, $params $({$($fields)*})?, $bind $bindings);)?
    crate::gpu::kernel::kernels!(@one $(#[$doc])* $ty = $name: $abi {
      body: $body,
      uses: [$($frag),*],
      needs: $needs,
      wg: $wg,
      axis: $axis,
      grid: |$p| $grid,
    });
    crate::gpu::kernel::kernels!(@munch $all; [$($acc,)* $ty]; $($rest)*);
  };
  (@one $(#[$doc:meta])* $ty:ident = $name:literal: $abi:ident {
    body: $body:expr, uses: [$($frag:ident),* $(,)?], needs: $needs:expr, wg: $wg:literal,
    axis: $axis:ty, grid: |$p:pat_param| $grid:expr $(,)?
  }) => {
    $(#[$doc])*
    #[derive(Clone, Copy)]
    pub(in crate::gpu) struct $ty;

    impl crate::gpu::kernel::Kernel for $ty {
      type Abi = $abi;
      type Axis = $axis;
      const DEF: &'static crate::gpu::kernel::Def = &crate::gpu::kernel::Def {
        name: $name,
        body: $body,
        uses: &[$(&$frag),*],
        needs: $needs,
        wg: $wg,
        params: <$abi as crate::gpu::kernel::Interface>::PARAMS,
        binds: <$abi as crate::gpu::kernel::Interface>::BINDS,
        variants: <$axis as crate::gpu::kernel::Axis>::COUNT,
        constants: <$axis as crate::gpu::kernel::Axis>::constants,
      };

      fn grid($p: &<$abi as crate::gpu::kernel::Interface>::Params) -> [u32; 3] {
        $grid
      }
    }
  };
  ($($rest:tt)+) => {
    crate::gpu::kernel::kernels!(@munch ALL; []; $($rest)+);
  };
}

/// Declares a checked bit-field `u32` newtype with WGSL accessor fragment `<prefix>_<field>`.
macro_rules! packed {
  ($(#[$doc:meta])* $vis:vis $t:ident($prefix:literal) = $wgsl:ident {
    $($f:ident: $at:literal .. $end:literal),+ $(,)?
  }) => {
    $(#[$doc])*
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(transparent)]
    $vis struct $t(u32);

    const _: () = {
      let mut used = 0u32;
      $(
        assert!($at < $end && $end <= 32, "packed field bounds out of 0..=32");
        let width: u32 = $end - $at;
        let mask = (if width == 32 { u32::MAX } else { (1u32 << width) - 1 }) << $at;
        assert!(used & mask == 0, "packed fields overlap");
        used |= mask;
      )+
      assert!(used != 0);
    };

    // SAFETY: `repr(transparent)` over a single `u32`.
    unsafe impl crate::gpu::kernel::Scalar for $t {
      const WGSL: &'static str = "u32";
      const MSL: &'static str = "uint";
    }

    impl $t {
      /// Returns `None` when any value does not fit in its bit field.
      $vis const fn new($($f: usize),+) -> Option<Self> {
        $(
          if ($f as u64) >> ($end - $at) != 0 {
            return None;
          }
        )+
        Some(Self(0 $(| (($f as u32) << $at))+))
      }
    }

    #[allow(dead_code)]
    impl $t {
      $(
        $vis const fn $f(self) -> u32 {
          let width: u32 = $end - $at;
          let mask = if width == 32 { u32::MAX } else { (1u32 << width) - 1 };
          (self.0 >> $at) & mask
        }
      )+
    }

    $vis static $wgsl: crate::gpu::kernel::Frag = crate::gpu::kernel::Frag {
      uses: &[],
      src: crate::gpu::kernel::Source::inline(concat!($(
        "fn ", $prefix, "_", stringify!($f),
        "(x: u32) -> u32 { return extractBits(x, ", $at, "u, ", $end, "u - ", $at, "u); }\n"
      ),+)),
    };
  };
}

pub(super) use interface;
pub(super) use kernels;
pub(super) use packed;
