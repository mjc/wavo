// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Device descriptions, kernel choices and probe diagnostics.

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
  /// Fast kernel tiers or pipelines rejected at load (compile or probe failures). Empty from
  /// [`devices`](crate::devices), which creates no device and compiles no shaders, and empty when
  /// every attempted kernel passed.
  pub rejected: Vec<KernelRejection>,
}

/// An IEEE 754 `f32` value captured from a GPU probe dispatch.
///
/// Equality and hashing compare the raw bit pattern ([`Self::to_bits`]), preserving `NaN`, `-0.0`,
/// and non-finite driver output without violating [`Eq`] or [`Hash`].
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct ProbeFloat(u32);

impl ProbeFloat {
  /// Wraps `value` using its IEEE 754 bit representation.
  pub const fn new(value: f32) -> Self {
    Self(value.to_bits())
  }

  /// Returns the wrapped `f32` value.
  pub const fn get(self) -> f32 {
    f32::from_bits(self.0)
  }

  /// Returns the raw IEEE 754 bit pattern.
  pub const fn to_bits(self) -> u32 {
    self.0
  }
}

impl From<f32> for ProbeFloat {
  fn from(value: f32) -> Self {
    Self::new(value)
  }
}

impl From<ProbeFloat> for f32 {
  fn from(value: ProbeFloat) -> Self {
    value.get()
  }
}

impl std::fmt::Debug for ProbeFloat {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    std::fmt::Debug::fmt(&self.get(), f)
  }
}

impl std::fmt::Display for ProbeFloat {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    std::fmt::Display::fmt(&self.get(), f)
  }
}

/// Subgroup layout `[subgroup_size, num_subgroups]` reported by a GPU probe dispatch.
///
/// Fields are stored as [`ProbeFloat`] so unexpected `NaN`, non-integer, or `-0.0` probe outputs
/// are preserved while keeping [`Device`] total for [`Eq`] and [`Hash`].
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct SubgroupLayout {
  /// Lanes per subgroup reported by the probe.
  pub size: ProbeFloat,
  /// Subgroups per workgroup reported by the probe.
  pub count: ProbeFloat,
}

impl SubgroupLayout {
  /// Creates a layout from `size` (lanes per subgroup) and `count` (subgroups per workgroup).
  pub const fn new(size: f32, count: f32) -> Self {
    Self { size: ProbeFloat::new(size), count: ProbeFloat::new(count) }
  }
}

impl From<[f32; 2]> for SubgroupLayout {
  fn from([size, count]: [f32; 2]) -> Self {
    Self::new(size, count)
  }
}

impl std::fmt::Debug for SubgroupLayout {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("SubgroupLayout")
      .field("size", &self.size.get())
      .field("count", &self.count.get())
      .finish()
  }
}

impl std::fmt::Display for SubgroupLayout {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    write!(f, "[{:?}, {:?}]", self.size.get(), self.count.get())
  }
}

/// Identifier for a GPU kernel, fast tier, or probe group tracked in [`Device::rejected`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum KernelId {
  /// Non-cooperative `gemm_f16.wgsl` kernel.
  GemmF16,
  /// Compact 16 KiB `gemm_f16_16k` kernel with exact overflow fallback.
  GemmF16Compact,
  /// Compact 16 KiB `relative_16k` attention kernel.
  Relative16k,
  /// Subgroup / packed-f16 `relative_f16` attention kernel.
  RelativeF16,
  /// Non-cooperative subgroup `flash_sg` attention kernel.
  FlashSg,
  /// 8×8 cooperative-matrix fast kernel bundle.
  FastMatrix8,
  /// 16×16 cooperative-matrix fast kernel bundle.
  FastMatrix16,
  /// Cooperative-matrix `gemm_fast.wgsl` kernel.
  GemmFast,
  /// Metal 4 tensor API `gemm_tensor.metal` kernel.
  GemmTensor,
  /// Metal simdgroup `gemm_simd.metal` kernel.
  GemmSimd,
  /// Cooperative-matrix `layer_norm` fast kernel.
  LayerNormFast,
  /// Cooperative-matrix `conv_glu` fast kernel.
  ConvGluFast,
  /// Cooperative-matrix `flash` attention fast kernel.
  FlashFast,
  /// Cooperative-matrix relative attention fast kernel.
  RelativeFast,
  /// Subgroup-reduction `ops` shader module.
  OpsSg,
  /// Subgroup-reduction `layer_norm` kernel.
  LayerNormSg,
  /// Subgroup-reduction LayerNorm-mode `conv_glu` kernel.
  ConvGluLnSg,
  /// Lazy subgroup `flash_causal` decoder attention kernel.
  FlashCausal,
  /// Lazy subgroup `layer_norm` decoder kernel.
  DecoderLayerNormSg,
  /// Combined non-cooperative probe submission.
  NonCoopProbe,
  /// Combined cooperative fast-kernel probe submission.
  FastProbe,
}

impl std::fmt::Display for KernelId {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    let name = match self {
      Self::GemmF16 => "gemm_f16",
      Self::GemmF16Compact => "gemm_f16_compact",
      Self::Relative16k => "relative_16k",
      Self::RelativeF16 => "relative_f16",
      Self::FlashSg => "flash_sg",
      Self::FastMatrix8 => "fast(matrix8)",
      Self::FastMatrix16 => "fast(matrix16)",
      Self::GemmFast => "gemm_fast",
      Self::GemmTensor => "gemm_tensor",
      Self::GemmSimd => "gemm_simd",
      Self::LayerNormFast => "layer_norm_fast",
      Self::ConvGluFast => "conv_glu_fast",
      Self::FlashFast => "flash_fast",
      Self::RelativeFast => "relative_fast",
      Self::OpsSg => "ops_sg",
      Self::LayerNormSg => "layer_norm_sg",
      Self::ConvGluLnSg => "conv_glu_ln_sg",
      Self::FlashCausal => "flash_causal",
      Self::DecoderLayerNormSg => "decoder.layer_norm_sg",
      Self::NonCoopProbe => "non_coop probe",
      Self::FastProbe => "fast probe",
    };
    f.write_str(name)
  }
}

/// Why a GPU kernel, fast tier, or probe was rejected at load or first use.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RejectionReason {
  /// Shader or pipeline compilation failed with the driver or validator message.
  Compile(String),
  /// A subgroup-layout probe reported an unexpected `[subgroup_size, num_subgroups]` pair.
  ///
  /// `expected` is `Some` when the kernel requires one exact layout and `None` when any
  /// row-aligned layout with at least 8 lanes is accepted.
  ProbeLayout {
    /// Layout returned by the probe dispatch.
    got: SubgroupLayout,
    /// Required layout, or `None` for row-aligned subgroup checks.
    expected: Option<SubgroupLayout>,
  },
  /// A two-element numeric probe returned unexpected output values (for example `gemm_f16`'s
  /// binary16 overflow check expecting `[65536.0, 2.0]`).
  ProbeValues {
    /// Values returned by the probe dispatch.
    got: [ProbeFloat; 2],
    /// Values required by the probe.
    expected: [ProbeFloat; 2],
  },
  /// A matrix-product probe produced output different from the expected result.
  ProbeOutputMismatch,
  /// Probe upload, submission, poll, map, or readback failed.
  DeviceError(String),
}

impl std::fmt::Display for RejectionReason {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Self::Compile(err) | Self::DeviceError(err) => f.write_str(err),
      Self::ProbeLayout { got, expected: Some(expected) } => {
        write!(f, "probe: got {got}, expected {expected}")
      }
      Self::ProbeLayout { got, expected: None } => {
        write!(f, "probe: subgroup layout {got}")
      }
      Self::ProbeValues { got, expected } => {
        write!(
          f,
          "probe: got [{:?}, {:?}], expected [{:?}, {:?}]",
          got[0], got[1], expected[0], expected[1]
        )
      }
      Self::ProbeOutputMismatch => f.write_str("probe output mismatch"),
    }
  }
}

/// A kernel, fast tier, or probe rejected during device initialization or lazy compilation.
///
/// `Display` formats as `<kernel>: <reason>`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct KernelRejection {
  /// The rejected kernel, tier, or probe group.
  pub kernel: KernelId,
  /// Why it was rejected.
  pub reason: RejectionReason,
}

impl KernelRejection {
  /// Creates a rejection record for `kernel` and `reason`.
  pub const fn new(kernel: KernelId, reason: RejectionReason) -> Self {
    Self { kernel, reason }
  }
}

impl std::fmt::Display for KernelRejection {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    write!(f, "{}: {}", self.kernel, self.reason)
  }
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

impl Device {
  /// The warning for a GPU emulated on the CPU, the one wavo's CLI prints; `None` for a real GPU.
  pub fn warning(&self) -> Option<String> {
    let fix =
      if cfg!(windows) { "install the GPU's driver" } else { "install the GPU's Vulkan driver" };
    let msg = "is a software GPU, emulated on the CPU: expect 10-50x slower transcription";
    (self.kind == DeviceKind::SoftwareGpu).then(|| format!("{} {msg}; {fix}", self.name))
  }

  /// The device of an adapter from `adapter()` or `devices()`.
  pub(super) fn new(info: &wgpu::AdapterInfo, kernels: Kernels) -> Self {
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
    Self { name: info.name.clone(), api, kind, driver, kernels, rejected: Vec::new() }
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
