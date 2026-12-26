// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Tier selection, fallbacks and dispatch validation with wgpu noop.

use std::sync::PoisonError;

use crate::gpu::device::{AdapterFacts, COOP, Driver, KernelPlan, Metal8Gemm, Silicon, Vendor};
use crate::gpu::tiers::{
  FastGemm, FastTier, Matrix16, Portable, PortableTile, RowTiling, compile_fast, try_compile,
  wide_tile,
};
use crate::gpu::{
  GemmWeight, Gpu, KernelId, RejectionReason, compile_simd, compile_tensor, module, pipeline,
};

fn coop_matrix(n: u32, scalar: wgpu::CooperativeScalarType) -> wgpu::CooperativeMatrixProperties {
  wgpu::CooperativeMatrixProperties {
    m_size: n,
    n_size: n,
    k_size: n,
    ab_type: scalar,
    cr_type: wgpu::CooperativeScalarType::F32,
    saturating_accumulation: false,
  }
}

fn noop_limits(max_lds: u32, max_inter_stage: u32) -> wgpu::Limits {
  wgpu::Limits {
    max_immediate_size: 32,
    max_compute_workgroup_storage_size: max_lds,
    max_inter_stage_shader_variables: max_inter_stage,
    ..wgpu::Limits::default()
  }
}

fn noop_adapter(
  features: wgpu::Features,
  limits: wgpu::Limits,
  device_type: wgpu::DeviceType,
  subgroups: [u32; 2],
) -> wgpu::Adapter {
  let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
    backends: wgpu::Backends::NOOP,
    backend_options: wgpu::BackendOptions {
      noop: wgpu::NoopBackendOptions {
        enable: true,
        limits: Some(limits),
        features: Some(features),
        device_type: Some(device_type),
        subgroup_min_size: Some(subgroups[0]),
        subgroup_max_size: Some(subgroups[1]),
      },
      ..Default::default()
    },
    ..wgpu::InstanceDescriptor::new_without_display_handle()
  });
  pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
    .expect("noop adapter")
}

struct NoopTierProfile {
  name: &'static str,
  backend: wgpu::Backend,
  driver: Driver,
  vendor: Vendor,
  silicon: Silicon,
  device_type: wgpu::DeviceType,
  features: wgpu::Features,
  subgroups: [u32; 2],
  matrices: Vec<wgpu::CooperativeMatrixProperties>,
  limits: wgpu::Limits,
  fast: bool,
  expected: KernelPlan,
  compact_lds: bool,
}

fn assert_no_failure(label: &str, gpu: &Gpu) {
  let err = gpu.failure.lock().unwrap_or_else(PoisonError::into_inner).clone();
  assert!(err.is_none(), "{label}: unexpected wgpu error: {err:?}");
}

fn check_lazy_gemm(
  ctx: crate::gpu::kernel::CompileCtx<'_>,
  layout: &wgpu::PipelineLayout,
  tier: FastTier,
  name: &str,
) {
  let fg = FastGemm::new(tier);
  assert_eq!(fg.compiled_count(), 0, "{name}: FastGemm must start empty");
  for (idx, ty) in GemmWeight::ALL.into_iter().enumerate() {
    let init = || {
      let shader = fg
        .module_for(ctx.device, ty, |label, err| panic!("{name}: {label} failed: {err}"))
        .unwrap();
      Some(
        fg.compile_pair(ctx, layout, shader, ty)
          .unwrap_or_else(|e| panic!("{name}: gemm_fast({ty:?}) failed: {e}")),
      )
    };
    assert!(fg.get_or_init(ty, init).is_some(), "{name}: gemm_fast({ty:?}) missing");
    assert_eq!(fg.compiled_count(), (idx + 1) * 2, "{name}: unexpected lazy pipeline count");
    // Second lookup must reuse the cached slot without invoking the initializer.
    assert!(
      fg.get_or_init(ty, || panic!("{name}: gemm_fast({ty:?}) recompiled")).is_some(),
      "{name}: cached gemm_fast({ty:?}) missing"
    );
  }
}

pub(crate) fn noop_tier_plans_construct_cleanly() {
  use wgpu::{Backend, CooperativeScalarType as Scalar, DeviceType, Features};

  let m8 = vec![coop_matrix(8, Scalar::F32), coop_matrix(8, Scalar::F16)];
  let m16 = vec![coop_matrix(16, Scalar::F16)];
  let navi_features =
    Features::IMMEDIATES | Features::SHADER_F16 | Features::SUBGROUP | Features::SUBGROUP_BARRIER;
  let profiles = [
    NoopTierProfile {
      name: "AMD Radeon RX 5700 XT (RADV NAVI10)",
      backend: Backend::Vulkan,
      driver: Driver::Radv,
      vendor: Vendor::Amd,
      silicon: Silicon::Generic,
      device_type: DeviceType::DiscreteGpu,
      features: navi_features,
      subgroups: [32, 64],
      matrices: vec![],
      limits: noop_limits(65536, 16),
      fast: true,
      expected: KernelPlan::NonCoop { f16_gemm: true, subgroup_attention: true },
      compact_lds: false,
    },
    NoopTierProfile {
      name: "PowerVR BXM-8-256",
      backend: Backend::Vulkan,
      driver: Driver::Other,
      vendor: Vendor::Other(0x1010),
      silicon: Silicon::Generic,
      device_type: DeviceType::IntegratedGpu,
      features: Features::IMMEDIATES | Features::SHADER_F16,
      subgroups: [128, 128],
      matrices: vec![],
      limits: noop_limits(16384, 8),
      fast: true,
      expected: KernelPlan::NonCoop { f16_gemm: true, subgroup_attention: false },
      compact_lds: true,
    },
    NoopTierProfile {
      name: "AMD Radeon 760M (RADV PHOENIX)",
      backend: Backend::Vulkan,
      driver: Driver::Radv,
      vendor: Vendor::Amd,
      silicon: Silicon::AmdPhoenix,
      device_type: DeviceType::IntegratedGpu,
      features: Features::IMMEDIATES | COOP,
      subgroups: [32, 64],
      matrices: m16.clone(),
      limits: noop_limits(65536, 16),
      fast: true,
      expected: KernelPlan::Matrix16(Matrix16::Wave64(RowTiling::Paired)),
      compact_lds: false,
    },
    NoopTierProfile {
      name: "AMD RDNA3 Wave64 (RADV)",
      backend: Backend::Vulkan,
      driver: Driver::Radv,
      vendor: Vendor::Amd,
      silicon: Silicon::Generic,
      device_type: DeviceType::DiscreteGpu,
      features: Features::IMMEDIATES | COOP,
      subgroups: [32, 64],
      matrices: m16.clone(),
      limits: noop_limits(65536, 16),
      fast: true,
      expected: KernelPlan::Matrix16(Matrix16::Wave64(RowTiling::Single)),
      compact_lds: false,
    },
    NoopTierProfile {
      name: "NVIDIA GeForce RTX 4060",
      backend: Backend::Vulkan,
      driver: Driver::Nvidia,
      vendor: Vendor::Nvidia,
      silicon: Silicon::Generic,
      device_type: DeviceType::DiscreteGpu,
      features: Features::IMMEDIATES | COOP,
      subgroups: [32, 32],
      matrices: m16,
      limits: noop_limits(49152, 16),
      fast: true,
      expected: KernelPlan::Matrix16(Matrix16::Wave32),
      compact_lds: false,
    },
    NoopTierProfile {
      name: "Apple M1",
      backend: Backend::Metal,
      driver: Driver::Metal,
      vendor: Vendor::Other(0),
      silicon: Silicon::Generic,
      device_type: DeviceType::IntegratedGpu,
      features: Features::IMMEDIATES | COOP,
      subgroups: [4, 64],
      matrices: m8.clone(),
      limits: noop_limits(32768, 16),
      fast: true,
      expected: KernelPlan::Matrix8(Metal8Gemm::Coop),
      compact_lds: false,
    },
    NoopTierProfile {
      name: "Apple M2",
      backend: Backend::Metal,
      driver: Driver::Metal,
      vendor: Vendor::Other(0),
      silicon: Silicon::Generic,
      device_type: DeviceType::IntegratedGpu,
      features: Features::IMMEDIATES | COOP | Features::PASSTHROUGH_SHADERS,
      subgroups: [4, 64],
      matrices: m8.clone(),
      limits: noop_limits(32768, 16),
      fast: true,
      expected: KernelPlan::Matrix8(Metal8Gemm::Simd),
      compact_lds: false,
    },
    NoopTierProfile {
      name: "Apple M5",
      backend: Backend::Metal,
      driver: Driver::Metal,
      vendor: Vendor::Other(0),
      silicon: Silicon::AppleM5OrNewer,
      device_type: DeviceType::IntegratedGpu,
      features: Features::IMMEDIATES | COOP | Features::PASSTHROUGH_SHADERS,
      subgroups: [4, 64],
      matrices: m8,
      limits: noop_limits(32768, 16),
      fast: true,
      expected: KernelPlan::Matrix8(Metal8Gemm::Tensor),
      compact_lds: false,
    },
    NoopTierProfile {
      name: "DX12 portable fallback",
      backend: Backend::Dx12,
      driver: Driver::Dx12,
      vendor: Vendor::Intel,
      silicon: Silicon::Generic,
      device_type: DeviceType::IntegratedGpu,
      features: Features::IMMEDIATES,
      subgroups: [32, 32],
      matrices: vec![],
      limits: noop_limits(32768, 16),
      fast: true,
      expected: KernelPlan::NonCoop { f16_gemm: false, subgroup_attention: false },
      compact_lds: false,
    },
    NoopTierProfile {
      name: "DX12 portable forced",
      backend: Backend::Dx12,
      driver: Driver::Dx12,
      vendor: Vendor::Intel,
      silicon: Silicon::Generic,
      device_type: DeviceType::IntegratedGpu,
      features: Features::IMMEDIATES,
      subgroups: [32, 32],
      matrices: vec![],
      limits: noop_limits(32768, 16),
      fast: false,
      expected: KernelPlan::Portable(PortableTile::Rows64),
      compact_lds: false,
    },
    NoopTierProfile {
      name: "llvmpipe CPU",
      backend: Backend::Vulkan,
      driver: Driver::Llvmpipe,
      vendor: Vendor::Llvmpipe,
      silicon: Silicon::Generic,
      device_type: DeviceType::Cpu,
      features: Features::IMMEDIATES | Features::SHADER_F16 | Features::SUBGROUP,
      subgroups: [8, 8],
      matrices: vec![],
      limits: noop_limits(32768, 16),
      fast: true,
      expected: KernelPlan::Portable(PortableTile::Cpu),
      compact_lds: false,
    },
  ];

  for profile in profiles {
    let adapter = noop_adapter(
      profile.features,
      profile.limits.clone(),
      profile.device_type,
      profile.subgroups,
    );
    let info = wgpu::AdapterInfo {
      name: profile.name.into(),
      backend: profile.backend,
      device_type: profile.device_type,
      subgroup_min_size: profile.subgroups[0],
      subgroup_max_size: profile.subgroups[1],
      ..wgpu::AdapterInfo::new(profile.device_type, profile.backend)
    };
    let facts = AdapterFacts {
      backend: profile.backend,
      driver: profile.driver,
      vendor: profile.vendor,
      silicon: profile.silicon,
      device_type: profile.device_type,
      features: profile.features,
      subgroups: profile.subgroups,
      matrices: profile.matrices,
    };
    let plan = KernelPlan::resolve(profile.fast, None, &facts, profile.name)
      .unwrap_or_else(|e| panic!("{}: resolve failed: {e}", profile.name));
    assert_eq!(plan, profile.expected, "{}: unexpected plan", profile.name);

    let gpu = Gpu::from_plan(&adapter, &info, &facts, plan)
      .unwrap_or_else(|e| panic!("{}: Gpu::from_plan failed: {e}", profile.name));
    assert_no_failure(profile.name, &gpu);
    assert_eq!(
      gpu.fast_gemm_pipeline_count(),
      0,
      "{}: fast GEMMs must not compile upfront",
      profile.name
    );

    // Lazy decoder module, lazy ops_test module, and explicit GemvCache bind-group layout.
    let _ = gpu.decoder();
    let _ = gpu.kernels.ops_test(&gpu.device);
    assert!(
      gpu.kernels.softmax.get(gpu.compile_ctx(), ()).is_ok(),
      "{}: softmax slot missing",
      profile.name
    );
    assert_no_failure(profile.name, &gpu);
    assert!(
      !gpu
        .rejected()
        .iter()
        .any(|r| matches!(r.kernel, KernelId::FlashCausal | KernelId::DecoderLayerNormSg)),
      "{}: unexpected lazy decoder rejection: {:?}",
      profile.name,
      gpu.rejected()
    );

    // Re-check fast / compact compilation directly so silent `try_compile` fallbacks cannot hide.
    match plan {
      KernelPlan::NonCoop { f16_gemm, subgroup_attention } => {
        if f16_gemm {
          let f16 = Portable::compile_f16_gemm(gpu.compile_ctx())
            .unwrap_or_else(|e| panic!("{}: compile_f16_gemm failed: {e}", profile.name));
          assert_eq!(f16.is_compact(), profile.compact_lds, "{}: compact mismatch", profile.name);
        }
        if profile.compact_lds {
          assert!(gpu.compact_ovf.is_some(), "{}: missing compact overflow guard", profile.name);
          let op_facts = gpu.op_facts();
          assert!(
            gpu.kernels.portable_flash_supports(&op_facts, 64, true),
            "{}: missing relative_16k",
            profile.name
          );
          assert!(
            !gpu.kernels.portable_flash_supports(&op_facts, 64, false),
            "{}: 16 KiB LDS cannot hold flash",
            profile.name
          );
          let (cols, rows) =
            wide_tile(PortableTile::Rows64, gpu.device.limits().max_compute_workgroup_storage_size);
          assert_eq!((cols, rows), (64, 32), "{}: expected compact wide tile", profile.name);
          let _ = module(
            &gpu.device,
            &<crate::gpu::kernels::gemm::GemmWideKernel as crate::gpu::kernel::Kernel>::DEF.wgsl(),
          );
        }
        if subgroup_attention {
          let op_facts = gpu.op_facts();
          let ctx = gpu.compile_ctx();
          let mut sk = Vec::new();
          assert!(
            crate::gpu::kernels::attention::RELATIVE_F16.choose(ctx, &op_facts, &mut sk).is_some(),
            "{}: relative_f16 failed: {sk:?}",
            profile.name
          );
          sk.clear();
          assert!(
            crate::gpu::kernels::attention::FLASH_SG.choose(ctx, &op_facts, &mut sk).is_some(),
            "{}: flash_sg failed: {sk:?}",
            profile.name
          );
          let mut skipped = Vec::new();
          let fc = crate::gpu::kernels::FLASH_CAUSAL.choose(ctx, &op_facts, &mut skipped);
          assert!(fc.is_some(), "{}: flash_causal rejected: {skipped:?}", profile.name);
        }
      }
      KernelPlan::Matrix8(gemm) => {
        let op_facts = gpu.op_facts();
        let ctx = gpu.compile_ctx();
        compile_fast(ctx, FastTier::Matrix8, &op_facts, &gpu.kernels.ops)
          .unwrap_or_else(|e| panic!("{}: Matrix8 compile_fast failed: {e}", profile.name));
        let mut sk = Vec::new();
        assert!(
          crate::gpu::kernels::attention::ATTENTION_FAST.choose(ctx, &op_facts, &mut sk).is_some(),
          "{}: attention_fast failed: {sk:?}",
          profile.name
        );
        assert!(
          crate::gpu::kernel::compile_single(
            ctx,
            &gpu.kernels.ops.conv_glu.abi.layout,
            <crate::gpu::kernels::ConvGluFastKernel as crate::gpu::kernel::Kernel>::DEF,
          )
          .is_ok(),
          "{}: conv_glu_fast failed",
          profile.name
        );
        check_lazy_gemm(ctx, &gpu.gemm_abi.layout, FastTier::Matrix8, profile.name);
        match gemm {
          Metal8Gemm::Coop => {}
          // `wgpu-core` rejects `create_shader_module_passthrough` on `Backend::Noop` with
          // `NotCompiledForBackend`; `compile_simd`/`compile_tensor` must fail cleanly with error
          // text recorded on `Device::rejected` without panicking or leaking an uncaptured error.
          Metal8Gemm::Simd => {
            let err = compile_simd(&gpu.device, &gpu.gemm_abi, None)
              .err()
              .unwrap_or_else(|| panic!("{}: noop unexpectedly accepted MSL", profile.name));
            assert!(
              matches!(&err, RejectionReason::Compile(msg) if !msg.is_empty()),
              "{}: unexpected compile_simd error: {err:?}",
              profile.name
            );
            assert!(
              gpu.info().rejected.iter().any(|r| {
                r.kernel == KernelId::GemmSimd
                  && matches!(&r.reason, RejectionReason::Compile(msg) if !msg.is_empty())
              }),
              "{}: missing gemm_simd rejection in {:?}",
              profile.name,
              gpu.info().rejected
            );
          }
          Metal8Gemm::Tensor => {
            let err = compile_tensor(&gpu.device, &gpu.gemm_abi, None)
              .err()
              .unwrap_or_else(|| panic!("{}: noop unexpectedly accepted MSL", profile.name));
            assert!(
              matches!(&err, RejectionReason::Compile(msg) if !msg.is_empty()),
              "{}: unexpected compile_tensor error: {err:?}",
              profile.name
            );
            assert!(
              gpu.info().rejected.iter().any(|r| {
                r.kernel == KernelId::GemmTensor
                  && matches!(&r.reason, RejectionReason::Compile(msg) if !msg.is_empty())
              }),
              "{}: missing gemm_tensor rejection in {:?}",
              profile.name,
              gpu.info().rejected
            );
          }
        }
      }
      KernelPlan::Matrix16(m16) => {
        let op_facts = gpu.op_facts();
        let ctx = gpu.compile_ctx();
        compile_fast(ctx, FastTier::Matrix16(m16), &op_facts, &gpu.kernels.ops)
          .unwrap_or_else(|e| panic!("{}: Matrix16 compile_fast failed: {e}", profile.name));
        let mut sk = Vec::new();
        assert!(
          crate::gpu::kernels::attention::RELATIVE_F16.choose(ctx, &op_facts, &mut sk).is_some(),
          "{}: relative_f16 failed: {sk:?}",
          profile.name
        );
        check_lazy_gemm(ctx, &gpu.gemm_abi.layout, FastTier::Matrix16(m16), profile.name);
      }
      KernelPlan::Portable(_) => {}
    }
    assert_no_failure(profile.name, &gpu);
  }

  // Pipeline creation preserves wgpu error text.
  let adapter = noop_adapter(
    Features::IMMEDIATES | Features::SUBGROUP,
    noop_limits(32768, 16),
    DeviceType::IntegratedGpu,
    [32, 32],
  );
  let info = wgpu::AdapterInfo::new(DeviceType::IntegratedGpu, Backend::Vulkan);
  let facts = AdapterFacts::from_adapter(&adapter, &info);
  let plan = KernelPlan::NonCoop { f16_gemm: false, subgroup_attention: true };
  let gpu = Gpu::from_plan(&adapter, &info, &facts, plan).expect("noop subgroup device");

  let ln_sg = module(
    &gpu.device,
    &<crate::gpu::kernels::LayerNormSgKernel as crate::gpu::kernel::Kernel>::DEF.wgsl(),
  );
  let pipe_err = try_compile(&gpu.device, || pipeline(&gpu.device, &ln_sg, "missing_entry", &[]))
    .expect_err("missing entry point must fail inside try_compile");
  assert!(
    matches!(&pipe_err, RejectionReason::Compile(msg) if msg.contains("missing_entry")),
    "expected entry-point error text, got: {pipe_err:?}"
  );
  assert_no_failure("try_compile error preservation", &gpu);
}

/// Noop returns zeros. A supported dispatch compiles, then fails the layout check.
/// Repeating it must not retry the probe or log another rejection.
fn rejected_probes(gpu: &Gpu) {
  use crate::gpu::SubgroupLayout;
  use crate::gpu::kernel::TierOutcome;
  use crate::gpu::kernels::attention::{RELATIVE_F16, probe_flash_params};
  use crate::gpu::tiers::ProbedOp;

  for id in [KernelId::RelativeF16, KernelId::RelativeFast] {
    let before = gpu.rejected().len();
    let op = ProbedOp::new(&RELATIVE_F16, id, None);
    assert!(op.pick(gpu, &probe_flash_params(132)).is_none());
    assert_eq!(op.runtime_state("relative_f16"), None);
    assert_eq!(gpu.rejected().len(), before);
    for _ in 0..2 {
      assert!(op.pick(gpu, &probe_flash_params(64)).is_none());
      assert_eq!(op.runtime_state("relative_f16"), Some(TierOutcome::Compiled));
    }
    let rejected = gpu.rejected();
    assert_eq!(rejected.len(), before + 1);
    assert_eq!(rejected[before].kernel, id);
    assert_eq!(
      rejected[before].reason,
      RejectionReason::ProbeLayout { got: SubgroupLayout::new(0.0, 0.0), expected: None }
    );
  }
}

pub(crate) fn kernel_op_tiers_and_slots_on_noop() {
  use wgpu::{Backend, DeviceType, Features};

  use crate::gpu::kernel::{Abi, Candidate, Caps, Def, Facts, Interface, Op, Rejection, Slots};
  use crate::gpu::kernels::{
    FLASH_CAUSAL, FlashCausalBind, FlashCausalParams, Shape, Softmax, SoftmaxBind, SoftmaxKernel,
    SoftmaxParams,
  };
  use crate::gpu::pass::Pass;

  let features = Features::IMMEDIATES | Features::SUBGROUP | Features::SHADER_F16;
  let adapter = noop_adapter(features, noop_limits(32768, 16), DeviceType::IntegratedGpu, [32, 32]);
  let info = wgpu::AdapterInfo {
    name: "noop subgroup".into(),
    backend: Backend::Vulkan,
    device_type: DeviceType::IntegratedGpu,
    subgroup_min_size: 32,
    subgroup_max_size: 32,
    ..wgpu::AdapterInfo::new(DeviceType::IntegratedGpu, Backend::Vulkan)
  };
  let facts = AdapterFacts::from_adapter(&adapter, &info);
  let plan = KernelPlan::NonCoop { f16_gemm: true, subgroup_attention: true };
  let gpu = Gpu::from_plan(&adapter, &info, &facts, plan).expect("noop subgroup device");

  rejected_probes(&gpu);

  #[derive(Clone, Copy)]
  struct BrokenKernel;
  impl crate::gpu::kernel::Kernel for BrokenKernel {
    type Abi = Softmax;
    type Axis = ();
    const DEF: &'static Def = &Def {
      name: "broken_softmax",
      body: crate::gpu::kernel::Source::inline(
        "@compute @workgroup_size(1) fn main() { let x: u32 = true; }",
      ),
      uses: &[],
      needs: Caps::PORTABLE,
      wg: 1,
      params: <Softmax as Interface>::PARAMS,
      binds: <Softmax as Interface>::BINDS,
      variants: 1,
      constants: |_, _| {},
    };

    fn grid(p: &SoftmaxParams) -> [u32; 3] {
      [p.t, p.heads, 1]
    }
  }

  static SOFTMAX_TIERS: Op<Softmax> = Op(&[
    Candidate::of::<BrokenKernel>(Some(KernelId::FlashCausal), |_| Ok(()), |_| true),
    Candidate::of::<SoftmaxKernel>(
      None,
      |f| {
        if f.caps.has(Caps::SUBGROUP) && f.min_subgroup >= 32 {
          Ok(())
        } else {
          Err("subgroups under 32 lanes")
        }
      },
      |p| p.t >= 32,
    ),
    Candidate::of::<SoftmaxKernel>(None, |_| Ok(()), |_| true),
  ]);

  let sg32 = Facts {
    backend: Backend::Vulkan,
    caps: Caps::SUBGROUP,
    min_subgroup: 32,
    max_subgroup: 32,
    max_lds: 32768,
    probed_wave: None,
  };
  let sg8 = Facts {
    backend: Backend::Vulkan,
    caps: Caps::SUBGROUP,
    min_subgroup: 8,
    max_subgroup: 8,
    max_lds: 32768,
    probed_wave: None,
  };
  let portable = Facts {
    backend: Backend::Vulkan,
    caps: Caps::PORTABLE,
    min_subgroup: 0,
    max_subgroup: 0,
    max_lds: 16384,
    probed_wave: None,
  };

  // Tier-chain compile error preserves `KernelRejection`, then falls back to the portable tier.
  let ctx = gpu.compile_ctx();
  let mut skipped = Vec::new();
  let active = SOFTMAX_TIERS.choose(ctx, &sg32, &mut skipped).expect("fallback kept");
  assert_eq!(skipped.len(), 1);
  assert_eq!(skipped[0].0.name, "broken_softmax");
  let kr = skipped[0].1.kernel_rejection().expect("tracked compile error yields KernelRejection");
  assert_eq!(kr.kernel, KernelId::FlashCausal);
  assert!(matches!(kr.reason, RejectionReason::Compile(ref msg) if !msg.is_empty()));

  // `SgPair::resolve` records a subgroup compile failure once and falls back to its portable
  // sibling.
  let sg_pair = crate::gpu::kernel::SgPair::<SoftmaxKernel, BrokenKernel>::new(&gpu.device);
  let mut sg_rejections = Vec::new();
  let p_first = sg_pair.resolve(ctx, true, (), |r| sg_rejections.push(r)).expect("fallback");
  let p_second =
    sg_pair.resolve(ctx, true, (), |r| sg_rejections.push(r)).expect("cached fallback");
  let p_port = sg_pair.portable.get(ctx, &sg_pair.abi.layout, ()).expect("portable");
  assert!(std::ptr::eq(p_first, p_port));
  assert!(std::ptr::eq(p_second, p_port));
  assert_eq!(sg_rejections.len(), 1, "subgroup rejection must be recorded once");
  assert_eq!(sg_rejections[0].kernel, KernelId::OpsSg);
  assert!(
    matches!(sg_rejections[0].reason, RejectionReason::Compile(ref msg) if msg.contains("broken_softmax"))
  );
  let pick64 = active.pick(&SoftmaxParams { t: 64, heads: 2 }).expect("t=64 picked");
  assert!(std::ptr::eq(pick64.0.candidate, &SOFTMAX_TIERS.0[1]));
  assert_eq!(pick64.1, [64, 2, 1]);
  let pick8 = active.pick(&SoftmaxParams { t: 8, heads: 2 }).expect("t=8 picked");
  assert!(std::ptr::eq(pick8.0.candidate, &SOFTMAX_TIERS.0[2]));
  assert_eq!(pick8.1, [8, 2, 1]);

  // `DoesNotFit` and `MissingCaps` stay distinct typed rejections without polluting
  // `KernelRejection`.
  let mut skipped_sg8 = Vec::new();
  assert!(FLASH_CAUSAL.choose(ctx, &sg8, &mut skipped_sg8).is_some());
  assert!(skipped_sg8.is_empty(), "8-lane aligned subgroups fit flash_causal");

  let mut skipped_sg4 = Vec::new();
  let sg4 = Facts {
    backend: Backend::Vulkan,
    caps: Caps::SUBGROUP,
    min_subgroup: 4,
    max_subgroup: 32,
    max_lds: 32768,
    probed_wave: None,
  };
  assert!(FLASH_CAUSAL.choose(ctx, &sg4, &mut skipped_sg4).is_none());
  assert!(matches!(skipped_sg4.as_slice(), [(_, Rejection::DoesNotFit(_))]));
  assert!(skipped_sg4[0].1.kernel_rejection().is_none());

  // Metal reports `subgroup_min_size = 4` even when probes prove 32-lane SIMD groups.
  let mut skipped_sg4_probed = Vec::new();
  let sg4_probed = Facts { probed_wave: Some(32), ..sg4 };
  assert_eq!(sg4.effective_min_subgroup(), 4);
  assert_eq!(sg4_probed.effective_min_subgroup(), 32);
  assert!(FLASH_CAUSAL.choose(ctx, &sg4_probed, &mut skipped_sg4_probed).is_some());
  assert!(skipped_sg4_probed.is_empty());

  let mut skipped_port = Vec::new();
  assert!(FLASH_CAUSAL.choose(ctx, &portable, &mut skipped_port).is_none());
  assert!(matches!(skipped_port.as_slice(), [(_, Rejection::MissingCaps(Caps::SUBGROUP))]));
  assert!(skipped_port[0].1.kernel_rejection().is_none());

  // Lazy `Slots<K>` caches failures without leaking uncaptured errors.
  let broken_abi = Abi::<Softmax>::new(&gpu.device);
  let broken_slots = Slots::<BrokenKernel>::new();
  let err1 = broken_slots.get(ctx, &broken_abi.layout, ()).expect_err("broken fails");
  let err2 = broken_slots.get(ctx, &broken_abi.layout, ()).expect_err("cached failure");
  assert_eq!(err1, err2);
  assert!(matches!(err1, RejectionReason::Compile(msg) if !msg.is_empty()));
  let report = gpu.tier_report();
  assert!(report.iter().any(
    |e| e.kernel == "flash_portable" && e.outcome == crate::gpu::kernel::TierOutcome::Eligible
  ));
  assert!(
    report
      .iter()
      .all(|e| e.outcome != crate::gpu::kernel::TierOutcome::Selected || e.kernel == "flash_sg"),
    "unprobed candidates must not report Selected: {report:?}"
  );

  // Finding 1: `use_subgroup(RED8_MIN_SUBGROUP)` vs `use_subgroup(32)` across widths and probes.
  for (min_sg, probed, want_red8, want_32) in [
    (4, None, false, false),
    (8, None, true, false),
    (16, None, true, false),
    (32, None, true, true),
    (4, Some(32), true, true),
    (32, Some(4), false, false),
  ] {
    let mut g_check = Gpu::from_plan(&adapter, &info, &facts, plan).expect("noop check gpu");
    g_check.facts.min_subgroup = min_sg;
    g_check.facts.max_subgroup = 32;
    g_check.facts.probed_wave = probed;
    assert_eq!(
      g_check.use_subgroup(crate::gpu::kernels::RED8_MIN_SUBGROUP),
      want_red8,
      "min={min_sg} probed={probed:?}"
    );
    assert_eq!(g_check.use_subgroup(32), want_32, "min={min_sg} probed={probed:?}");
  }

  // Typed `Pass::run_op` and `Pass::run_typed` execute cleanly on noop.
  let (q, kv, o, s) = (gpu.buffer(4096), gpu.buffer(4096), gpu.buffer(4096), gpu.buffer(4096));
  let mut fc_skipped = Vec::new();
  let fc = FLASH_CAUSAL.choose(ctx, &sg32, &mut fc_skipped).expect("flash_causal compiles");
  assert!(fc_skipped.is_empty());
  let mut groups = crate::gpu::Groups::new();
  let mut pass = Pass::new(&gpu, &mut groups, 1);
  let shape = Shape::new(8, 1, 128).expect("valid shape");
  assert!(pass.run_op(
    &fc,
    &FlashCausalBind { q: &q, kv: &kv, o: &o },
    &FlashCausalParams { rows: 32, pos: 0, cols: 128, stride: 1024, shape, scale: 0.1, kv_off: 0 },
  ));
  assert!(!pass.run_op(
    &fc,
    &FlashCausalBind { q: &q, kv: &kv, o: &o },
    &FlashCausalParams { rows: 8, pos: 0, cols: 128, stride: 1024, shape, scale: 0.1, kv_off: 0 },
  ));
  pass.run_op_slot(
    &gpu.kernels.softmax,
    &SoftmaxBind { s: &s },
    &SoftmaxParams { t: 16, heads: 2 },
  );

  // Exercise all migrated ops and spatial kernels through their lazy `Slots` and shared `Abi`s.
  let ops = &gpu.kernels.ops;
  let (dw_b, n_b, y) = (gpu.buffer(4096), gpu.buffer(4096), gpu.buffer(4096));
  let dw = crate::gpu::Channels { w: dw_b.clone(), b: dw_b.clone() };
  let norm = crate::gpu::Channels { w: n_b.clone(), b: n_b.clone() };
  assert!(
    gpu.fast.layer_norm_sg || !gpu.rejected().iter().any(|r| r.kernel == KernelId::LayerNormSg)
  );
  assert!(
    gpu.fast.conv_glu_ln_sg || !gpu.rejected().iter().any(|r| r.kernel == KernelId::ConvGluLnSg)
  );
  pass.layer_norm(&q, &norm, &y, 4, 64, None);
  pass.layer_norm_row(&q, &norm, &y, 64);
  pass.im2col(&q, &y, 8, 16, [3, 2, 1]);
  pass.conv_glu(
    &q,
    &dw,
    &norm,
    &y,
    crate::gpu::pass::ConvGluArgs {
      kernel: 3,
      norm: crate::gpu::ConvNorm::LayerNorm,
      t: 4,
      ch: 32,
    },
  );
  pass.rope(&q, &y, 2, 0, [2, 16, 8], true);
  pass.group_norm(&y, &norm, 2, 16, 1e-5);
  pass.swiglu(&y, 16);
  pass.relu(&y, 32);
  pass.argmax(&q, (&o, 0), 64);
  pass.argmax(&q, (&o, 0), 5000);
  pass.copy_cols(
    &q,
    &y,
    crate::gpu::pass::CopyColsArgs {
      src_stride: 32,
      dst_stride: 32,
      dst_off: 0,
      cols: 16,
      rows: 2,
    },
  );
  pass.depthwise(
    &q,
    None,
    &dw,
    &y,
    crate::gpu::pass::DepthwiseArgs { image: [8, 8, 16], t0: 0, rows: 4 },
  );
  pass.depthwise(
    &q,
    Some((&dw, true)),
    &dw,
    &y,
    crate::gpu::pass::DepthwiseArgs { image: [8, 8, 16], t0: 0, rows: 4 },
  );
  pass.flatten(&q, (&y, 0), 4, 4, 8);
  pass.mark(&y);
  assert!(ops.layer_norm.subgroup.get(ctx, &ops.layer_norm.abi.layout, ()).is_ok());
  assert!(ops.conv_glu.subgroup.get(ctx, &ops.conv_glu.abi.layout, ()).is_ok());

  // Attention Op<I> tier-chain `fits` / `takes` selection on wgpu/noop.
  use crate::gpu::kernels::attention::{
    ATTENTION_FAST, FLASH_COOP8, FLASH_F16, FLASH_PORTABLE, FLASH_SG, RELATIVE_F16,
    RELATIVE_PORTABLE, probe_flash_params,
  };
  let mut sk = Vec::new();
  let port_32k = Facts {
    backend: Backend::Vulkan,
    caps: Caps::PORTABLE,
    min_subgroup: 0,
    max_subgroup: 0,
    max_lds: 32768,
    probed_wave: None,
  };
  let f16_16k = Facts {
    backend: Backend::Vulkan,
    caps: Caps::F16,
    min_subgroup: 0,
    max_subgroup: 0,
    max_lds: 16384,
    probed_wave: None,
  };
  let f16_1k = Facts {
    backend: Backend::Vulkan,
    caps: Caps::F16,
    min_subgroup: 0,
    max_subgroup: 0,
    max_lds: 1024,
    probed_wave: None,
  };

  // Portable flash: fits on 32 KiB, rejected on 16 KiB; accepts hd <= 64 divisible by 4.
  let fp = FLASH_PORTABLE.choose(ctx, &port_32k, &mut sk).expect("flash_portable kept");
  assert!(sk.is_empty());
  assert!(fp.pick(&probe_flash_params(64)).is_some());
  assert!(fp.pick(&probe_flash_params(68)).is_none());
  assert!(fp.pick(&probe_flash_params(0)).is_none());
  assert!(fp.pick(&probe_flash_params(6)).is_none());
  sk.clear();
  assert!(FLASH_PORTABLE.choose(ctx, &f16_16k, &mut sk).is_none());
  assert!(matches!(sk.as_slice(), [(_, Rejection::DoesNotFit(_))]));

  // Portable relative: picks `relative_portable` on 32 KiB (q_tile 32), `relative_16k` on 16 KiB
  // f16 (q_tile 16), and rejects both on 1 KiB.
  sk.clear();
  let rp = RELATIVE_PORTABLE.choose(ctx, &port_32k, &mut sk).expect("relative_portable");
  let (_, grid_32) = rp.pick(&probe_flash_params(128)).expect("hd=128 accepted");
  assert_eq!(grid_32, [1, 1, 1]);
  let mut p65 = probe_flash_params(64);
  p65.t = 65;
  assert_eq!(rp.pick(&p65).unwrap().1[0], 3, "relative_portable tiles by 32 queries");
  assert!(rp.pick(&probe_flash_params(132)).is_none());

  sk.clear();
  let r16 = RELATIVE_PORTABLE.choose(ctx, &f16_16k, &mut sk).expect("relative_16k");
  assert_eq!(r16.pick(&p65).unwrap().1[0], 5, "relative_16k tiles by 16 queries");
  assert!(matches!(sk.as_slice(), [(_, Rejection::DoesNotFit(_))]));

  sk.clear();
  assert!(RELATIVE_PORTABLE.choose(ctx, &f16_1k, &mut sk).is_none());
  assert_eq!(sk.len(), 2);

  // Subgroup flash/relative reject < 8-lane unprobed subgroups and < LDS floor, but accept
  // `probed_wave = Some(32)`.
  let sg4_attn = Facts {
    backend: Backend::Vulkan,
    caps: Caps::SUBGROUP,
    min_subgroup: 4,
    max_subgroup: 32,
    max_lds: 32768,
    probed_wave: None,
  };
  let sg4_attn_probed = Facts { probed_wave: Some(32), ..sg4_attn };
  sk.clear();
  assert!(FLASH_SG.choose(ctx, &sg4_attn, &mut sk).is_none());
  assert!(matches!(sk.as_slice(), [(_, Rejection::DoesNotFit(_))]));
  sk.clear();
  assert!(FLASH_SG.choose(ctx, &sg4_attn_probed, &mut sk).is_some());
  sk.clear();
  assert!(RELATIVE_F16.choose(ctx, &sg4_attn, &mut sk).is_none());
  assert!(matches!(sk.as_slice(), [(_, Rejection::DoesNotFit(_))]));
  sk.clear();
  assert!(RELATIVE_F16.choose(ctx, &sg4_attn_probed, &mut sk).is_some());
  sk.clear();
  let fsg = FLASH_SG.choose(ctx, &sg32, &mut sk).expect("flash_sg compiles");
  assert!(fsg.pick(&probe_flash_params(64)).is_some());
  assert!(fsg.pick(&probe_flash_params(68)).is_none());
  sk.clear();
  let rf16 = RELATIVE_F16.choose(ctx, &sg32, &mut sk).expect("relative_f16 compiles");
  assert!(rf16.pick(&probe_flash_params(128)).is_some());
  assert!(rf16.pick(&probe_flash_params(132)).is_none());

  // Coop tier chains reject missing COOP/F16 cleanly.
  sk.clear();
  assert!(FLASH_COOP8.choose(ctx, &sg32, &mut sk).is_none());
  assert!(matches!(sk.as_slice(), [(_, Rejection::MissingCaps(_))]));
  sk.clear();
  assert!(FLASH_F16.choose(ctx, &sg32, &mut sk).is_none());
  assert!(sk.iter().all(|(_, r)| matches!(r, Rejection::MissingCaps(_))));
  sk.clear();
  assert!(ATTENTION_FAST.choose(ctx, &sg32, &mut sk).is_none());
  assert!(matches!(sk.as_slice(), [(_, Rejection::MissingCaps(_))]));

  // Coop tier chains compile and filter head_dim on a coop-capable noop adapter.
  let coop_adapter = noop_adapter(
    Features::IMMEDIATES | COOP,
    noop_limits(32768, 16),
    DeviceType::IntegratedGpu,
    [32, 32],
  );
  let (coop_device, _coop_queue) =
    pollster::block_on(coop_adapter.request_device(&wgpu::DeviceDescriptor {
      required_features: Features::IMMEDIATES | COOP,
      required_limits: noop_limits(32768, 16),
      // SAFETY: noop test device only validates shader modules without running a real GPU.
      experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
      ..Default::default()
    }))
    .expect("noop coop device");
  let coop_ctx = crate::gpu::kernel::CompileCtx::new(&coop_device, None);
  let coop_facts = Facts {
    backend: Backend::Metal,
    caps: Caps::SUBGROUP.or(Caps::COOP).or(Caps::F16),
    min_subgroup: 32,
    max_subgroup: 32,
    max_lds: 32768,
    probed_wave: None,
  };
  let coop_vulkan = Facts { backend: Backend::Vulkan, ..coop_facts };
  sk.clear();
  let fc8 = FLASH_COOP8.choose(coop_ctx, &coop_facts, &mut sk).expect("flash_coop8 compiles");
  assert!(fc8.pick(&probe_flash_params(32)).is_some());
  assert!(fc8.pick(&probe_flash_params(40)).is_some());
  assert!(fc8.pick(&probe_flash_params(96)).is_some());
  assert!(fc8.pick(&probe_flash_params(28)).is_none());
  assert!(fc8.pick(&probe_flash_params(68)).is_none());
  sk.clear();
  let ff16 = FLASH_F16.choose(coop_ctx, &coop_facts, &mut sk).expect("flash_f16 compiles");
  assert!(ff16.pick(&probe_flash_params(64)).is_some());
  assert!(ff16.pick(&probe_flash_params(68)).is_none());
  sk.clear();
  assert!(ATTENTION_FAST.choose(coop_ctx, &coop_vulkan, &mut sk).is_none());
  assert!(
    matches!(sk.as_slice(), [(_, Rejection::DoesNotFit("attention_fast is Metal-only"))]),
    "attention_fast must reject non-Metal backends: {sk:?}"
  );
  sk.clear();
  let af = ATTENTION_FAST.choose(coop_ctx, &coop_facts, &mut sk).expect("attention_fast");
  assert!(af.pick(&probe_flash_params(128)).is_some());
  assert!(af.pick(&probe_flash_params(4)).is_none());
  assert!(af.pick(&probe_flash_params(136)).is_none());

  // Exercise portable `Pass::attention` (flash, relative, and scores+softmax+values fallback).
  let s_big = gpu.buffer(16384);
  pass.attention(
    &q,
    crate::gpu::pass::AttentionInput::Split(&y),
    &s_big,
    &o,
    crate::gpu::pass::AttentionArgs { t: 8, heads: 2, head_dim: 32 },
  );
  pass.attention(
    &q,
    crate::gpu::pass::AttentionInput::Relative(&y),
    &s_big,
    &o,
    crate::gpu::pass::AttentionArgs { t: 8, heads: 2, head_dim: 32 },
  );
  pass.attention(
    &q,
    crate::gpu::pass::AttentionInput::Split(&y),
    &s_big,
    &o,
    crate::gpu::pass::AttentionArgs { t: 8, heads: 1, head_dim: 96 },
  );

  // Lazy GemvKernels `SgPair`/`OpSlot` caching on noop: starts empty, compiles once per (op,
  // weight, cap).
  let dec = gpu.decoder();
  assert_eq!(gpu.decoder_pipeline_count(), 0, "GemvKernels must start empty");
  let noop_rej = |r| panic!("unexpected subgroup rejection on noop: {r:?}");
  let p1 = dec.gemvs.get_pair(ctx, &dec.gemvs.plain, GemmWeight::Q8_0, noop_rej)
    as *const crate::gpu::Pipeline;
  assert_eq!(gpu.decoder_pipeline_count(), 1);
  let p2 = dec.gemvs.get_pair(ctx, &dec.gemvs.plain, GemmWeight::Q8_0, noop_rej)
    as *const crate::gpu::Pipeline;
  assert_eq!(p1, p2);
  assert_eq!(gpu.decoder_pipeline_count(), 1);
  let _ = dec.gemvs.get_pair(
    ctx,
    &dec.gemvs.b8,
    (GemmWeight::Q8_0, crate::gpu::kernels::gemm::BatchCap::M2),
    noop_rej,
  );
  assert_eq!(gpu.decoder_pipeline_count(), 2);
  let _ = dec.gemvs.get_pair(
    ctx,
    &dec.gemvs.b8,
    (GemmWeight::Q8_0, crate::gpu::kernels::gemm::BatchCap::M2),
    noop_rej,
  );
  assert_eq!(gpu.decoder_pipeline_count(), 2);
  let _ = dec.gemvs.get_pair(
    ctx,
    &dec.gemvs.b8,
    (GemmWeight::Q8_0, crate::gpu::kernels::gemm::BatchCap::M4),
    noop_rej,
  );
  assert_eq!(gpu.decoder_pipeline_count(), 3);
  let _ = dec.gemvs.embed.get(ctx, GemmWeight::Q8_0).expect("embed compiles");
  assert_eq!(gpu.decoder_pipeline_count(), 4);

  // Lazy model families stay uninitialized until first dispatch and execute cleanly on noop.
  assert!(gpu.kernels.cohere.get().is_none());
  assert!(gpu.kernels.gemma3.get().is_none());
  assert!(gpu.kernels.gemma4.get().is_none());
  assert!(gpu.kernels.zap.get().is_none());
  assert!(gpu.kernels.qwen35.get().is_none());
  assert!(gpu.kernels.qwen3_batch.get().is_none());
  assert!(gpu.kernels.tiger.get().is_none());

  let (w_b, t_b, aux_b, kv_b, part_b, pos_b) = (
    gpu.buffer(4096),
    gpu.buffer(4096),
    gpu.buffer(4096),
    gpu.buffer(8192),
    gpu.buffer(8192),
    gpu.buffer(64),
  );
  let ch = crate::gpu::Channels { w: w_b.clone(), b: w_b.clone() };

  // Decode (`decode.rs`) single-row and multi-row pack, single-part and split-part attend/combine.
  pass.pack(&q, &kv_b, crate::gpu::pass::PackArgs { src: [0, 64], rows: 1, d: 32, cache: [32, 0] });
  pass.pack(&q, &kv_b, crate::gpu::pass::PackArgs { src: [0, 64], rows: 4, d: 32, cache: [32, 0] });
  pass.attend(
    &q,
    &kv_b,
    &part_b,
    &o,
    crate::gpu::pass::AttendArgs { cache: [16, 32], heads: [2, 16, 1] },
  );
  pass.attend_rows(
    &q,
    &kv_b,
    (&part_b, 8192),
    &o,
    [2, 32],
    crate::gpu::pass::AttendArgs { cache: [300, 320], heads: [2, 16, 1] },
  );

  // Cohere (`cohere.rs`).
  pass.qk_norm(&y, &w_b, 2, [64, 2, 2, 16], 1e-5, Some((&t_b, 0)));
  pass.rope_heads(&y, 2, [64, 0, 2, 16], (&t_b, 0));
  pass.qkv_norm_pack_order(
    &y,
    &w_b,
    &t_b,
    &kv_b,
    crate::gpu::pass::QkvNormPackArgs { dims: [2, 1, 16], eps: 1e-5, pos_cols: [32, 0] },
    true,
  );
  pass.qkv_rope_pack_order(&y, &t_b, &kv_b, [2, 1, 16], [32, 0]);
  pass.swiglu_rows_layout(&q, &y, 2, 32, false);
  pass.swiglu_rows_layout(&q, &y, 2, 32, true);
  assert!(gpu.kernels.cohere.get().is_some());

  // Gemma 3 (`gemma3.rs`).
  pass.g3_geglu(&q, &t_b, &y, 2, 32);
  pass.g3_scale(&y, 0, 32, 0.5);
  pass.g3_rms_add(
    &y,
    &t_b,
    &ch,
    crate::gpu::pass::G3RmsAddArgs { rows: 2, cols: 32, offset: 0, eps: 1e-6 },
  );
  pass.g3_kv_pack(
    &q,
    &t_b,
    &kv_b,
    crate::gpu::pass::G3KvPackArgs { rows: 2, pos: 0, kv_heads: 1, hd: 16, cols: 32 },
  );
  pass.g3_attend(
    &q,
    &kv_b,
    (&part_b, 8192),
    &o,
    crate::gpu::pass::G3AttendArgs {
      keys: [300, 320],
      query: [2, 32],
      heads: [2, 16, 2],
      window: 64,
    },
  );
  assert!(gpu.kernels.gemma3.get().is_some());

  // Gemma 4 (`gemma4.rs`).
  pass.g4_gelu_mul(&q, &t_b, &y, (2, 32), (32, 0));
  pass.g4_ple(&q, &t_b, &y, 64, (2.0, 0.5));
  pass.g4_rms_add_scale(
    &q,
    &ch,
    &t_b,
    &y,
    crate::gpu::pass::G4RmsAddArgs { rows: 2, cols: 32, eps: 1e-6, scale: 1.0 },
  );
  pass.g4_pack(&q, &kv_b, 32, 2, 0);
  pass.g4_pack_rows(&q, &kv_b, &pos_b, 32, 2, 16);
  pass.g4_head_norm_rows(
    &y,
    &w_b,
    &t_b,
    &pos_b,
    crate::gpu::pass::G4HeadNormArgs { rows: 2, dims: [64, 0, 2, 16], eps: 1e-6 },
  );
  pass.g4_attend(
    &q,
    &kv_b,
    &part_b,
    &o,
    0,
    crate::gpu::pass::G4AttendArgs { dims: [2, 1, 16], cols: 16, window: 0, rows: 2 },
  );
  pass.g4_attend_pos(
    &q,
    &kv_b,
    &part_b,
    &o,
    &pos_b,
    crate::gpu::pass::G4AttendArgs { dims: [2, 1, 16], cols: 16, window: 8, rows: 2 },
  );
  assert!(gpu.kernels.gemma4.get().is_some());

  // Zapformer (`zap.rs`).
  pass.im2col2d(
    &q,
    &y,
    crate::gpu::pass::Im2col2dArgs {
      shape: [4, 4, 2, 4],
      stride: 1,
      pads: [1, 1, 1],
      images: [0, 1],
      transposed: true,
    },
  );
  pass.dw2d(&q, &ch, &y, [2, 4, 8]);
  pass.rms_norm(&q, &ch, &y, None, crate::gpu::pass::RmsNormArgs { rows: 2, cols: 32, eps: 1e-6 });
  pass.rms_norm(
    &q,
    &ch,
    &y,
    Some(&aux_b),
    crate::gpu::pass::RmsNormArgs { rows: 2, cols: 32, eps: 1e-6 },
  );
  pass.mix_norm(
    &y,
    &q,
    &ch,
    &aux_b,
    crate::gpu::pass::MixNormArgs { alpha: 0.5, rows: 2, cols: 32 },
  );
  pass.gate((&q, 0), (&t_b, 0), &y, [32, 32, 32], 2, 32);
  pass.col_mean(&q, &ch, &y, 4, 32, 32);
  pass.zap_conv(
    &q,
    &ch,
    &t_b,
    &y,
    crate::gpu::pass::ZapConvArgs { t: 4, ch: 16, kernel: 3, act: 1 },
  );
  pass.scale2(&y, &aux_b, 64, 0.5, 2.0);
  pass.zero(&y, 0, 64);
  pass.rope_pairs(&t_b, &y, 2, 64, 2, 16);
  assert!(gpu.kernels.zap.get().is_some());

  // Qwen3.5 (`qwen35.rs`).
  let (st_b, ba_b, sc_b) = (gpu.buffer(8192), gpu.buffer(1024), gpu.buffer(4096));
  pass.q35_conv_silu(
    &q,
    &w_b,
    &st_b,
    &y,
    crate::gpu::pass::Q35ConvArgs { rows: 2, conv_dim: 32, conv_k: 4, in_stride: 32 },
  );
  pass.q35_gdn_prep_at(&y, &ba_b, &w_b, 2, [32, 2, 8, 2, 8, 0], 1e-6);
  pass.q35_gdn_recur_at(
    &y,
    &ba_b,
    &st_b,
    &o,
    crate::gpu::pass::Q35GdnArgs { rows: 2, dims: [32, 2, 8, 2, 8, 0] },
    crate::gpu::pass::Q35GdnAt { start_row: 0, lane: 0, reset: true },
  );
  pass.q35_norm_gated(&o, &y, &w_b, 2, [2, 8, 32, 16], 1e-6);
  pass.q35_attn_prep(
    &y,
    &w_b,
    &t_b,
    &kv_b,
    0,
    crate::gpu::pass::Q35AttnPrepArgs { rows: 2, dims: [2, 1, 16, 8, 32, 96], eps: 1e-6 },
  );
  pass.q35_attend_gated(
    &y,
    &kv_b,
    (&part_b, 8192),
    &o,
    crate::gpu::pass::Q35AttendArgs { cache: [300, 320, 96], heads: [2, 16, 2], rows: 2 },
  );
  pass.q35_copy_u32(&kv_b, 0, &part_b, 0, 64);
  pass.q35_conv_silu_b(
    &q,
    &w_b,
    &st_b,
    &y,
    crate::gpu::pass::Q35ConvArgs { rows: 2, conv_dim: 32, conv_k: 4, in_stride: 32 },
    crate::gpu::pass::Q35LaneMask { active_mask: 0b11, lane_map: 0b11 },
  );
  pass.q35_gdn_recur_b(
    &y,
    &ba_b,
    &st_b,
    &o,
    crate::gpu::pass::Q35GdnArgs { rows: 2, dims: [32, 2, 8, 2, 8, 0] },
    crate::gpu::pass::Q35LaneMask { active_mask: 0b11, lane_map: 0b11 },
  );
  let q35_lanes =
    crate::gpu::pass::Q35BatchLanes { pos_buf: &pos_b, active_mask: 0b11, lane_map: 0b11 };
  pass.q35_attn_prep_b(
    &y,
    &w_b,
    &t_b,
    &kv_b,
    q35_lanes,
    crate::gpu::pass::Q35AttnPrepArgs { rows: 2, dims: [2, 1, 16, 8, 32, 96], eps: 1e-6 },
  );
  pass.q35_attend_gated_b(
    &y,
    &kv_b,
    &part_b,
    &o,
    q35_lanes,
    crate::gpu::pass::Q35AttendArgs { cache: [300, 320, 96], heads: [2, 16, 2], rows: 2 },
  );
  pass.q35_argmax_b(
    &y,
    &st_b,
    &pos_b,
    crate::gpu::pass::Q35ArgmaxArgs { batch: 2, n: 64, stride: 64, out_off: 0, active_mask: 0b11 },
  );
  pass.q35_inc_pos(&pos_b, 2, 0b11);
  assert!(gpu.kernels.qwen35.get().is_some());

  // Qwen3Batch (`qwen3_batch.rs`): F16 and Q8_0 KV paths, including split-part combine.
  let q3b_qkv = crate::gpu::pass::Q3bQkvArgs {
    batch: 2,
    dims: [2, 1, 32, 32],
    eps: 1e-6,
    cache: [32, 128],
    rope_first: false,
    no_norm: false,
    lane_map: 0b11,
  };
  pass.q3b_qkv_norm_pack(&y, &w_b, &t_b, crate::gpu::pass::KvCacheRef::F16(&kv_b), &pos_b, q3b_qkv);
  pass.q3b_qkv_norm_pack(
    &y,
    &w_b,
    &t_b,
    crate::gpu::pass::KvCacheRef::Q8 { data: &kv_b, scales: &sc_b },
    &pos_b,
    q3b_qkv,
  );
  let q3b_att = crate::gpu::pass::Q3bAttendArgs {
    batch: 2,
    max_n: 300,
    dims: [320, 2, 1, 32, 128],
    lane_map: 0b11,
  };
  pass.q3b_attend(&y, crate::gpu::pass::KvCacheRef::F16(&kv_b), &part_b, &o, &pos_b, q3b_att);
  pass.q3b_attend(
    &y,
    crate::gpu::pass::KvCacheRef::Q8 { data: &kv_b, scales: &sc_b },
    &part_b,
    &o,
    &pos_b,
    q3b_att,
  );
  pass.q3b_pack_q8(
    &y,
    &kv_b,
    &sc_b,
    crate::gpu::pass::Q3bPackQ8Args {
      src: [0, 64],
      lane: 0,
      rows: 2,
      cache: [32, 0],
      dims: [1, 32],
    },
  );
  assert!(gpu.kernels.qwen3_batch.get().is_some());

  // Tiger (`tiger.rs`): lazy init and all 20 portable FXC-safe kernels + `tiger_linear_view`.
  let tg_w = gpu.buffer(4096);
  let tg_b = gpu.buffer(4096);
  let _ = crate::gpu::pass::tiger_linear_view(&tg_w, &tg_b, 64, 64);
  let tg_glob =
    crate::gpu::pass::TigerGlobLnArgs { other: 2, len: 8, c: 16, eps: 1e-8, prelu: Some(0.1) };
  pass.tiger_glob_ln(&y, &tg_w, &tg_b, tg_glob);
  pass.tiger_glob_ln_to_h(&y, &tg_w, &tg_b, &aux_b, tg_glob);
  let tg_dw = crate::gpu::pass::TigerDwConvArgs {
    other: 2,
    in_len: 8,
    c: 16,
    kernel: 5,
    stride: 1,
    sigmoid: false,
    relu: true,
  };
  pass.tiger_dw_conv_norm(&q, &tg_w, Some(&tg_b), None, &y, tg_dw);
  pass.tiger_dw_conv_norm_h(&q, &tg_w, Some(&tg_b), (&tg_w, &tg_b), &y, tg_dw);
  let tg_conv = crate::gpu::pass::TigerConvDims { other: 2, in_len: 8, c: 16, kernel: 5 };
  pass.tiger_dw_conv_norm_pair(&q, &tg_w, &aux_b, tg_conv);
  pass.tiger_dw_conv_norm_pair_h(&q, &tg_w, &aux_b, tg_conv);
  let tg_ims =
    crate::gpu::pass::TigerImsArgs { other: 2, local_len: 8, global_len: 4, c: 16, kernel: 5 };
  pass.tiger_dw_conv_norm_ims_h(&q, &tg_w, (&tg_w, &tg_b), &aux_b, &y, tg_ims, false);
  pass.tiger_dw_conv_norm_ims_h(&q, &tg_w, (&tg_w, &tg_b), &aux_b, &y, tg_ims, true);
  pass.tiger_avg_pool5_h([&q, &q, &q, &q, &q], [8, 4, 2, 1, 1], &y, 2, 16, 4);
  pass.tiger_avg_pool_add_h(
    &q,
    &y,
    crate::gpu::pass::TigerAvgPoolArgs { other: 2, c: 16, src_len: 8, dst_len: 4, overwrite: true },
  );
  let tg_tr = crate::gpu::pass::TigerTransposeDims { d0: 2, d1: 4, d: 16, d_k: 32 };
  pass.tiger_concat_transpose(&q, &y, Some((&tg_w, &tg_b, 0.1)), &o, tg_tr);
  let tg_pk = crate::gpu::pass::TigerPackDims { rows: 4, d: 16, d_n: 32, d_k: 32 };
  pass.tiger_add_pack_res(&q, &y, &o, tg_pk);
  let tg_qkv_tiled = crate::gpu::pass::TigerQkvPostArgs {
    seq_len: 8,
    other_len: 2,
    hc: 8,
    vh: 8,
    qkv_all_n: 32,
    qk_dim_p: 32,
    seq_len_k: 32,
    head_idx: 0,
  };
  pass.tiger_qkv_post(&q, &tg_w, &y, &o, &aux_b, tg_qkv_tiled);
  let tg_qkv_gen = crate::gpu::pass::TigerQkvPostArgs { hc: 24, vh: 24, ..tg_qkv_tiled };
  pass.tiger_qkv_post(&q, &tg_w, &y, &o, &aux_b, tg_qkv_gen);
  pass.tiger_softmax_rows(&y, 8, 32, 32, 0.25);
  pass.tiger_scatter_ctx(
    &q,
    &y,
    crate::gpu::pass::TigerScatterCtxArgs {
      seq_len: 8,
      other_len: 2,
      vh: 8,
      v_dim_n: 32,
      d: 16,
      d_k: 32,
      head_idx: 0,
      is_last: true,
    },
  );
  pass.tiger_out_proj_post(&q, &tg_w, &tg_b, &y, tg_pk, 0.1);
  pass.tiger_ln_add_res_transpose(&q, &y, &tg_w, &tg_b, &o, tg_tr);
  let tg_ln = crate::gpu::pass::TigerLnResDims { rows: 4, d: 16, d_k: 32 };
  pass.tiger_ln_add_res_inplace(&q, &tg_w, &tg_b, &y, tg_ln);
  pass.tiger_ln_add_res_pack(&q, &y, &tg_w, &tg_b, &o, tg_ln);
  assert!(gpu.kernels.tiger.get().is_some());

  drop(pass.into_encoder().finish());
  assert_no_failure("kernel_op_tiers_and_slots_on_noop", &gpu);

  // Real fast & F16/compact dispatches through `Pass` + `wgpu-core` validation on `Backend::Noop`
  // using the test-only probe-accept path.
  let mk_linear = |g: &Gpu, ty: GemmWeight| {
    let n = 128;
    let k = 64;
    let (weight, fits_f16) = match ty {
      GemmWeight::F32 => (crate::gpu::LinearWeight::F32(g.buffer(n * k)), true),
      GemmWeight::F16 => (crate::gpu::LinearWeight::F16(g.buffer(n * k / 2)), true),
      GemmWeight::Q8_0 => (
        crate::gpu::LinearWeight::Q8_0 { data: g.buffer(n * k / 4), scales: g.buffer(n * k / 64) },
        true,
      ),
      _ => unreachable!("test uses F32/F16/Q8_0"),
    };
    crate::gpu::Linear { n, cols: n, k, src_k: 0, dual: 0, fits_f16, weight, bias: g.buffer(n) }
  };
  let dispatch_fast_suite = |label: &str, g: &Gpu, do_gemm: bool, do_ln_cg: bool| {
    let (x, y, s, o) = (g.buffer(16384), g.buffer(16384), g.buffer(16384), g.buffer(16384));
    let ch = crate::gpu::Channels { w: g.buffer(4096), b: g.buffer(4096) };
    let mut gs = crate::gpu::Groups::new();
    let mut p = Pass::new(g, &mut gs, 1);
    if do_gemm {
      for ty in [GemmWeight::F32, GemmWeight::F16, GemmWeight::Q8_0] {
        let lin = mk_linear(g, ty);
        p.gemm(&x, &lin, &o, 64, crate::gpu::Epilogue::Bias);
      }
    }
    if do_ln_cg {
      p.layer_norm(&x, &ch, &y, 8, 64, None);
      p.conv_glu(
        &x,
        &ch,
        &ch,
        &y,
        crate::gpu::pass::ConvGluArgs {
          kernel: 3,
          norm: crate::gpu::ConvNorm::LayerNorm,
          t: 8,
          ch: 32,
        },
      );
    }
    p.attention(
      &x,
      crate::gpu::pass::AttentionInput::Split(&y),
      &s,
      &o,
      crate::gpu::pass::AttentionArgs { t: 64, heads: 2, head_dim: 64 },
    );
    p.attention(
      &x,
      crate::gpu::pass::AttentionInput::Relative(&y),
      &s,
      &o,
      crate::gpu::pass::AttentionArgs { t: 64, heads: 2, head_dim: 64 },
    );
    drop(p.into_encoder().finish());
    assert_no_failure(label, g);
  };

  // 1. NonCoop F16Gemm + FlashSg + RelativeF16 + LayerNormSg + ConvGluLnSg.
  {
    let features = Features::IMMEDIATES | Features::SHADER_F16 | Features::SUBGROUP;
    let adapter = noop_adapter(features, noop_limits(65536, 16), DeviceType::DiscreteGpu, [32, 64]);
    let info = wgpu::AdapterInfo {
      name: "noop non-coop f16+sg".into(),
      backend: Backend::Vulkan,
      device_type: DeviceType::DiscreteGpu,
      subgroup_min_size: 32,
      subgroup_max_size: 64,
      ..wgpu::AdapterInfo::new(DeviceType::DiscreteGpu, Backend::Vulkan)
    };
    let facts = AdapterFacts::from_adapter(&adapter, &info);
    let plan = KernelPlan::NonCoop { f16_gemm: true, subgroup_attention: true };
    let g = Gpu::from_plan_noop_accepted(&adapter, &info, &facts, plan, None).expect("non-coop");
    assert!(matches!(g.kernels.gemm, crate::gpu::PortableGemm::F16(_)));
    assert!(g.fast.attention.is_some() && g.fast.relative.is_some());
    assert!(g.fast.layer_norm_sg && g.fast.conv_glu_ln_sg);
    let before = g.tier_report();
    assert!(before.iter().any(|e| {
      e.kernel == "flash_sg" && e.outcome == crate::gpu::kernel::TierOutcome::Selected
    }));
    assert!(before.iter().any(|e| {
      e.kernel == "relative_f16" && e.outcome == crate::gpu::kernel::TierOutcome::Eligible
    }));
    dispatch_fast_suite("noop non-coop f16+sg", &g, true, true);
    let after = g.tier_report();
    assert!(after.iter().any(|e| {
      e.kernel == "relative_f16" && e.outcome == crate::gpu::kernel::TierOutcome::Selected
    }));

    // Finding 3: `fits_f16 == false` routes NonCoop F16Gemm to `gemm_wide`.
    let mut ovf = mk_linear(&g, GemmWeight::F32);
    ovf.fits_f16 = false;
    let (x, o) = (g.buffer(16384), g.buffer(16384));
    let mut gs = crate::gpu::Groups::new();
    let mut p = Pass::new(&g, &mut gs, 2);
    p.gemm(&x, &ovf, &o, 64, crate::gpu::Epilogue::Bias);
    drop(p.into_encoder().finish());
    let wide_tile = crate::gpu::kernels::gemm::GemmTile::from_dims(128, 64);
    assert!(
      g.kernels.gemm_wide.is_cached((GemmWeight::F32, wide_tile)),
      "overflow F32 must dispatch gemm_wide"
    );
    assert_no_failure("noop non-coop overflow", &g);
  }

  // 2. Compact 16 KiB F16CompactGemm + `run_guarded` + Relative16k.
  {
    let features = Features::IMMEDIATES | Features::SHADER_F16;
    let adapter =
      noop_adapter(features, noop_limits(65536, 16), DeviceType::IntegratedGpu, [32, 32]);
    let info = wgpu::AdapterInfo {
      name: "noop compact 16k".into(),
      backend: Backend::Vulkan,
      device_type: DeviceType::IntegratedGpu,
      subgroup_min_size: 32,
      subgroup_max_size: 32,
      ..wgpu::AdapterInfo::new(DeviceType::IntegratedGpu, Backend::Vulkan)
    };
    let facts = AdapterFacts::from_adapter(&adapter, &info);
    let plan = KernelPlan::NonCoop { f16_gemm: true, subgroup_attention: false };
    let g = Gpu::from_plan_noop_accepted(&adapter, &info, &facts, plan, Some(16384))
      .expect("compact 16k");
    assert_eq!(g.device.limits().max_compute_workgroup_storage_size, 16384);
    let crate::gpu::PortableGemm::F16Compact(ref gc) = g.kernels.gemm else {
      panic!("expected F16CompactGemm");
    };
    assert!(g.compact_ovf.is_some());
    let op_facts = g.op_facts();
    assert!(!g.kernels.portable_flash_supports(&op_facts, 64, false));
    assert!(g.kernels.portable_flash_supports(&op_facts, 64, true));
    // Bug B: both compact F32 pipelines must compile AND be selected (not silently demoted).
    assert!(gc.get_or_init(g.compile_ctx(), GemmWeight::F32).is_some(), "compact F32 must compile");
    assert!(
      gc.exact.get_or_init(g.compile_ctx(), GemmWeight::F32).is_some(),
      "compact exact F32 must compile"
    );
    assert!(gc.f32.is_cached(()));
    assert!(gc.exact.f32.is_cached(()));
    dispatch_fast_suite("noop compact 16k", &g, true, false);
    assert!(
      g.tier_report().iter().any(|e| {
        e.kernel == "relative_16k" && e.outcome == crate::gpu::kernel::TierOutcome::Compiled
      }),
      "lazy relative_16k should transition Eligible -> Compiled after dispatch"
    );

    // Bug C: `run_guarded` must not panic when `Groups` hits its 2,048-entry rollover boundary.
    let mut gs = crate::gpu::Groups::new();
    let dummy = g.buffer(64);
    let bgl = &g.kernels.softmax.abi.bgl;
    for _ in 0..2046 {
      let buf = g.buffer(64);
      let bg = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: bgl,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() }],
      });
      gs.insert(bgl.clone(), &[&buf], bg);
    }
    let lin_f32 = mk_linear(&g, GemmWeight::F32);
    let mut p = Pass::new(&g, &mut gs, 2);
    p.gemm(&dummy, &lin_f32, &g.buffer(16384), 64, crate::gpu::Epilogue::Bias);
    drop(p.into_encoder().finish());
    assert_no_failure("noop compact rollover", &g);

    // Bug A: if lazy flash fails after `scores_len` returned `1`, `Pass::attention` must grow
    // `scores_fallback` instead of writing into a 1-float buffer.
    let g_fb = Gpu::from_plan_noop_accepted(&adapter, &info, &facts, plan, Some(16384))
      .expect("compact fallback gpu");
    g_fb.kernels.relative.as_ref().expect("relative lazy op").force_compile_failure("simulated");
    let (qk_fb, pos_fb, o_fb) = (g_fb.buffer(16384), g_fb.buffer(16384), g_fb.buffer(16384));
    let s1 = g_fb.buffer(g_fb.scores_len(8, 2, 64, true));
    assert_eq!(s1.size(), 4, "scores_len predicted flash path (1 float)");
    assert_eq!(g_fb.scores_fallback_bytes(), 0);
    let mut gs_fb = crate::gpu::Groups::new();
    let mut p_fb = Pass::new(&g_fb, &mut gs_fb, 1);
    p_fb.attention(
      &qk_fb,
      crate::gpu::pass::AttentionInput::Relative(&pos_fb),
      &s1,
      &o_fb,
      crate::gpu::pass::AttentionArgs { t: 8, heads: 2, head_dim: 64 },
    );
    drop(p_fb.into_encoder().finish());
    assert_eq!(
      g_fb.scores_fallback_bytes(),
      (2 * 8 * 8 * 4) as u64,
      "Pass::attention must allocate quadratic fallback scratch on lazy flash failure"
    );
    assert_no_failure("noop attention lazy fallback", &g_fb);
    g_fb.kernels.flash.force_compile_failure("simulated");
    let mut p_fb2 = Pass::new(&g_fb, &mut gs_fb, 2);
    p_fb2.attention(
      &qk_fb,
      crate::gpu::pass::AttentionInput::Split(&pos_fb),
      &s1,
      &o_fb,
      crate::gpu::pass::AttentionArgs { t: 16, heads: 2, head_dim: 64 },
    );
    drop(p_fb2.into_encoder().finish());
    assert_eq!(g_fb.scores_fallback_bytes(), (2 * 16 * 16 * 4) as u64);
    assert_no_failure("noop split attention lazy fallback", &g_fb);
  }

  // 3. Matrix8 (Apple Metal `subgroups: [4, 64]` -> `probed_wave = Some(32)`): FastGemm +
  //    FlashCoop8 + AttentionFast + LayerNormFast + ConvGluFast + FlashCausal.
  {
    let features = Features::IMMEDIATES | COOP;
    let adapter =
      noop_adapter(features, noop_limits(32768, 16), DeviceType::IntegratedGpu, [4, 64]);
    let info = wgpu::AdapterInfo {
      name: "Apple M1 noop".into(),
      backend: Backend::Metal,
      device_type: DeviceType::IntegratedGpu,
      subgroup_min_size: 4,
      subgroup_max_size: 64,
      ..wgpu::AdapterInfo::new(DeviceType::IntegratedGpu, Backend::Metal)
    };
    let facts = AdapterFacts::from_adapter(&adapter, &info);
    let plan = KernelPlan::Matrix8(Metal8Gemm::Coop);
    let g = Gpu::from_plan_noop_accepted(&adapter, &info, &facts, plan, None).expect("matrix8");
    assert_eq!(g.facts.probed_wave, Some(32), "Matrix8 probe must record probed_wave = 32");
    assert!(g.use_subgroup(32), "probed_wave = 32 overrides Metal min_subgroup = 4");
    assert!(g.decoder().flash_causal.is_some(), "flash_causal must activate on probed Metal");
    assert!(g.fast.layer_norm.is_some() && g.fast.conv_glu.is_some());
    assert!(g.fast.attention.is_some() && g.fast.relative.is_some());
    let conv = g.fast.conv_glu.as_ref().unwrap();
    assert_eq!(conv.runtime_state("conv_glu_fast"), None);
    dispatch_fast_suite("noop matrix8", &g, true, true);
    assert_eq!(
      conv.runtime_state("conv_glu_fast"),
      Some(crate::gpu::kernel::TierOutcome::Selected)
    );
    let mut ovf = mk_linear(&g, GemmWeight::F32);
    ovf.fits_f16 = false;
    assert!(g.fast_gemm(&ovf, 64).is_none(), "Matrix8 fast_gemm must gate on fits_f16");
    let mut gs = crate::gpu::Groups::new();
    let mut p = Pass::new(&g, &mut gs, 2);
    p.gemm(&g.buffer(16384), &ovf, &g.buffer(16384), 64, crate::gpu::Epilogue::Bias);
    drop(p.into_encoder().finish());
    let crate::gpu::PortableGemm::F32(ref gk) = g.kernels.gemm else {
      panic!("Matrix8 fallback should be PortableGemm::F32");
    };
    assert!(
      gk.f32_staged
        .is_cached((GemmWeight::F32, crate::gpu::kernels::gemm::GemmTile::from_dims(128, 64))),
      "Matrix8 overflow F32 must dispatch f32_staged"
    );
    assert_no_failure("noop matrix8 overflow", &g);
  }

  // 4. Matrix16 Wave32 and Wave64(Paired): FastGemm + FlashF16 + RelativeF16.
  for (name, m16, subgroups) in [
    ("noop matrix16 w32", Matrix16::Wave32, [32, 32]),
    ("noop matrix16 w64 paired", Matrix16::Wave64(RowTiling::Paired), [32, 64]),
  ] {
    let features = Features::IMMEDIATES | COOP;
    let adapter =
      noop_adapter(features, noop_limits(65536, 16), DeviceType::DiscreteGpu, subgroups);
    let info = wgpu::AdapterInfo {
      name: name.into(),
      backend: Backend::Vulkan,
      device_type: DeviceType::DiscreteGpu,
      subgroup_min_size: subgroups[0],
      subgroup_max_size: subgroups[1],
      ..wgpu::AdapterInfo::new(DeviceType::DiscreteGpu, Backend::Vulkan)
    };
    let facts = AdapterFacts::from_adapter(&adapter, &info);
    let plan = KernelPlan::Matrix16(m16);
    let g = Gpu::from_plan_noop_accepted(&adapter, &info, &facts, plan, None).expect(name);
    assert_eq!(g.facts.probed_wave, Some(u32::from(FastTier::Matrix16(m16).wave())));
    assert!(g.fast.attention.is_some() && g.fast.relative.is_some());
    dispatch_fast_suite(name, &g, true, false);
    let mut ovf = mk_linear(&g, GemmWeight::F32);
    ovf.fits_f16 = false;
    assert!(g.fast_gemm(&ovf, 64).is_none(), "{name}: fast_gemm must gate on fits_f16");
    let mut gs = crate::gpu::Groups::new();
    let mut p = Pass::new(&g, &mut gs, 2);
    p.gemm(&g.buffer(16384), &ovf, &g.buffer(16384), 64, crate::gpu::Epilogue::Bias);
    drop(p.into_encoder().finish());
    let crate::gpu::PortableGemm::F32(ref gk) = g.kernels.gemm else {
      panic!("{name}: fallback should be PortableGemm::F32");
    };
    assert!(
      gk.f32_staged
        .is_cached((GemmWeight::F32, crate::gpu::kernels::gemm::GemmTile::from_dims(128, 32))),
      "{name}: overflow F32 must dispatch f32_staged"
    );
    assert_no_failure(name, &g);
  }
}

pub(crate) fn shader_error_locations() {
  use crate::gpu::kernel::{Caps, Def, Frag, Source, compile_shader};

  const FILE: &str = "// license\r\n// @section helper\r\n\r\nfn helper() {\r\n  missing();\r\n}\r\n\
// @section entry\n@compute @workgroup_size(1) fn main() {\n  missing();\n}";
  static HELPER: Frag =
    Frag { src: Source::section(FILE, "kernels/test.wgsl", "helper"), uses: &[] };
  static SHARED: Frag = Frag { src: Source::inline("const N = 1u;"), uses: &[] };
  let (device, _) = wgpu::Device::noop(&Default::default());
  let mut def = Def {
    name: "broken",
    body: Source::section(FILE, "kernels/test.wgsl", "entry"),
    uses: const { &[&SHARED, &SHARED] },
    needs: Caps::PORTABLE,
    wg: 1,
    params: &[],
    binds: &[],
    variants: 1,
    constants: |_, _| {},
  };
  let check = |def: &Def, expected: &str| {
    let err = compile_shader(&device, def).expect_err("invalid WGSL must fail");
    let RejectionReason::Compile(msg) = err else { panic!("{err:?}") };
    assert!(msg.starts_with(expected) && msg.contains("missing"), "{msg}");
  };
  check(&def, "broken at src/gpu/kernels/test.wgsl:9:3 [entry]");
  def.uses = const { &[&SHARED, &HELPER] };
  check(&def, "broken at src/gpu/kernels/test.wgsl:5:3 [helper]");
  def.uses = &[];
  def.body = Source::inline("fn f() { missing(); }");
  check(&def, "broken: ");
  assert_eq!(def.diagnostic(None, "driver".into()), "broken: driver");
}
