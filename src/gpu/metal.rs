// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Metal passthrough compilation and GEMM value probe.

use super::tiers::{ByWeight, CompileResult, TensorGemm, try_compile};
use super::{
  Epilogue, GemmWeight, Gpu, Groups, Linear, LinearWeight, Pipeline, RejectionReason, kernel,
  kernels,
};

struct MslCompiled {
  cast: Option<(kernel::Abi<kernels::gemm::Cast>, Pipeline)>,
  gemm: ByWeight<Option<Pipeline>>,
}

/// Compiles `gemm_tensor.metal` from source; returns the error text if it fails.
pub(super) fn compile_tensor(
  device: &wgpu::Device,
  gemm_abi: &kernel::Abi<kernels::gemm::Gemm>,
  cache: Option<&wgpu::PipelineCache>,
) -> CompileResult<TensorGemm> {
  // One instantiation per weight type, generated from the registry.
  let source = kernels::gemm::gemm_tensor_source(&GemmWeight::ALL);
  let MslCompiled { cast, gemm } =
    compile_msl(device, gemm_abi, cache, &source, true, &GemmWeight::ALL)?;
  let (cast_abi, cast) =
    cast.ok_or_else(|| RejectionReason::Compile("missing cast pipeline".to_owned()))?;
  let gemm = gemm
    .unwrap_all()
    .ok_or_else(|| RejectionReason::Compile("missing tensor GEMM pipeline".to_owned()))?;
  Ok(TensorGemm { cast_abi, cast, gemm })
}

/// Weight types `gemm_simd.metal` instantiates: its F32, F16 and Q8_0 kernels. Other weight
/// formats fall back to the portable GEMM.
pub(super) const SIMD_WEIGHTS: [GemmWeight; 3] =
  [GemmWeight::F32, GemmWeight::F16, GemmWeight::Q8_0];

/// Compiles `gemm_simd.metal`'s three weight kernels; returns the error text if it fails.
pub(super) fn compile_simd(
  device: &wgpu::Device,
  gemm_abi: &kernel::Abi<kernels::gemm::Gemm>,
  cache: Option<&wgpu::PipelineCache>,
) -> CompileResult<ByWeight<Option<Pipeline>>> {
  let source = kernels::gemm::gemm_simd_source(&SIMD_WEIGHTS);
  compile_msl(device, gemm_abi, cache, &source, false, &SIMD_WEIGHTS).map(|c| c.gemm)
}

/// Compiles `source`'s GEMMs for `weights` (and `cast`, if `cast`) against the shared
/// `Abi<Gemm>` (and `Abi<Cast>`); returns the error text if it fails.
fn compile_msl(
  device: &wgpu::Device,
  gemm_abi: &kernel::Abi<kernels::gemm::Gemm>,
  cache: Option<&wgpu::PipelineCache>,
  source: &str,
  cast: bool,
  weights: &[GemmWeight],
) -> CompileResult<MslCompiled> {
  try_compile(device, || {
    let entry_points: Vec<_> = cast
      .then_some("cast")
      .into_iter()
      .chain(weights.iter().map(|w| w.tensor_entry()))
      .map(|n| wgpu::PassthroughShaderEntryPoint {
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
    let pipeline = |entry: &str, layout: &wgpu::PipelineLayout| {
      device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(layout),
        module: &module,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache,
      })
    };
    let cast = cast.then(|| {
      let cast_abi = kernel::Abi::<kernels::gemm::Cast>::new(device);
      let p = pipeline("cast", &cast_abi.layout);
      (cast_abi, p)
    });
    // Weight types the source doesn't export stay `None`: only exported entries compile once.
    let gemm =
      ByWeight::new(|w| weights.contains(&w).then(|| pipeline(w.tensor_entry(), &gemm_abi.layout)));
    MslCompiled { cast, gemm }
  })
}

impl Gpu {
  /// Whether the Metal GEMM in use (tensor or simdgroup) computes a small product right, over
  /// tiles of rows the last of them partial: c[r][j] = j % 32 + r % 32, with a[r][x] = x + r % 32
  /// and W[j][x] = 1 where x = j % 32, else 0.
  pub(super) fn probe_msl(&self) -> CompileResult<()> {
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
      return Err(RejectionReason::DeviceError("probe upload failed".into()));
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
    let got = self
      .run(&mut Groups::new(), &c, &read, m * n, |p| p.gemm(&a, &l, &c, m, Epilogue::Bias))
      .map_err(|e| RejectionReason::DeviceError(format!("probe run failed: {e}")))?;
    let want = (0..m * n).map(|i| (i % n % 32 + i / n % 32) as f32);
    if got.into_iter().eq(want) { Ok(()) } else { Err(RejectionReason::ProbeOutputMismatch) }
  }
}

#[cfg(test)]
mod metal_simd_tests {
  use super::{GemmWeight, SIMD_WEIGHTS};

  /// Every entry point `gemm_simd.metal` exports has a pipeline, and no others: compile picks
  /// exactly [`SIMD_WEIGHTS`].
  #[test]
  fn simd_weights_match_the_metal_exports() {
    let source = super::kernels::gemm::gemm_simd_source(&SIMD_WEIGHTS);
    let exports: Vec<&str> = source
      .split("host_name(\"")
      .skip(1)
      .map(|rest| &rest[..rest.find('"').expect("host_name closes its quote")])
      .collect();
    assert_eq!(exports, SIMD_WEIGHTS.map(GemmWeight::tensor_entry));
  }
}
