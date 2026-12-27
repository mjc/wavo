// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Batched layout and arithmetic probes for fast pipelines.

use std::sync::{PoisonError, mpsc};

use super::tiers::{
  CompileResult, Fast, FastGemm, FastPipelines, FastTier, Flash, GemmPair, Portable, PortableGemm,
  PortableTile, ProbeSpec, ProbedOp, Relative,
};
use super::{
  Buffer, Gpu, Groups, KernelId, KernelRejection, MappedGuard, Pass, ProbeFloat, RejectionReason,
  SubgroupLayout, kernels, pass,
};
#[cfg(any(test, feature = "cli"))]
use super::{Pipeline, kernel};

impl Gpu {
  /// Submits `encoder`, maps `read`, waits for completion, and returns its contents as `[f32; 2]`
  /// pairs, or a [`RejectionReason::DeviceError`] on a device, poll, map, or readback error.
  fn submit_read(
    &self,
    encoder: wgpu::CommandEncoder,
    read: &Buffer,
  ) -> CompileResult<Vec<[f32; 2]>> {
    self.queue.submit([encoder.finish()]);
    let (tx, rx) = mpsc::channel();
    read.slice(..).map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    let _unmap = MappedGuard(read);
    if let Err(e) = self.device.poll(wgpu::PollType::wait_indefinitely()) {
      return Err(RejectionReason::DeviceError(format!("device poll failed: {e}")));
    }
    if let Err(e) = rx.recv().unwrap() {
      return Err(RejectionReason::DeviceError(format!("readback map failed: {e}")));
    }
    if let Some(err) = self.failure.lock().unwrap_or_else(PoisonError::into_inner).take() {
      return Err(RejectionReason::DeviceError(err));
    }
    let range = read
      .slice(..)
      .get_mapped_range()
      .map_err(|e| RejectionReason::DeviceError(format!("mapped range failed: {e}")))?;
    Ok(bytemuck::cast_slice::<u8, [f32; 2]>(&range).to_vec())
  }

  /// Dispatches each present probe in one submission with zeroed params and reads back a
  /// [`SubgroupLayout`] per entry. Returns [`RejectionReason::DeviceError`] on a device or
  /// readback error.
  pub(super) fn run_probes_raw(
    &self,
    probes: &[ProbeSpec<'_>],
  ) -> CompileResult<Vec<SubgroupLayout>> {
    let read = self.readback(2 * probes.len());
    let mut groups = Groups::new();
    let mut p = Pass::new(self, &mut groups, 0);
    let outs: Vec<Buffer> = probes
      .iter()
      .map(|spec| {
        let mut buffers: Vec<Buffer> = (0..spec.bindings).map(|_| self.buffer(16)).collect();
        if let Some((k, bgl)) = spec.target {
          let bufs: Vec<_> = buffers.iter().collect();
          let zeros = [0u32; 8];
          p.run_with_bytes(k, bgl, &bufs, bytemuck::cast_slice(&zeros[..spec.params]), [1, 1, 1]);
        }
        buffers.swap_remove(spec.output)
      })
      .collect();
    let mut encoder = p.into_encoder();
    for (i, out) in outs.iter().enumerate() {
      encoder.copy_buffer_to_buffer(out, 0, &read, 8 * i as u64, 8);
    }
    Ok(self.submit_read(encoder, &read)?.into_iter().map(SubgroupLayout::from).collect())
  }

  /// Whether a 128-thread subgroup attention probe reported a row-aligned layout of >= 8 lanes.
  pub(super) fn subgroup_aligned(got: SubgroupLayout) -> bool {
    const VALID_LAYOUTS: [SubgroupLayout; 5] = [
      SubgroupLayout::new(8.0, 16.0),
      SubgroupLayout::new(16.0, 8.0),
      SubgroupLayout::new(32.0, 4.0),
      SubgroupLayout::new(64.0, 2.0),
      SubgroupLayout::new(128.0, 1.0),
    ];
    VALID_LAYOUTS.contains(&got)
  }

  /// Keeps `gemm_f16_*` and `flash_sg` on a non-cooperative adapter in one submission:
  /// the `flash_sg` probe checks for a row-aligned >= 8-lane subgroup layout, and the `gemm_f16`
  /// probe checks that binary16 activation overflow (`>= 65520`) yields `±inf` and triggers the
  /// exact fallback (`65520 → 65536`, and `inf * 0 + 1 * 2 = 2`). `relative_f16` compiles and
  /// probes lazily on first relative attention dispatch.
  fn probe_non_coop(
    &self,
    flash: Option<Flash>,
    rejected: &mut Vec<KernelRejection>,
  ) -> (bool, Option<Flash>, Option<u32>) {
    let (f16_pipe, f16_exact) = match &self.kernels.gemm {
      PortableGemm::F16Compact(g) => (g.probe_pipe(self.compile_ctx()), Some(&g.exact)),
      PortableGemm::F16(g) => (g.probe_pipe(self.compile_ctx()), None),
      PortableGemm::F32(_) => (None, None),
    };
    let read = self.readback(4);
    let mut groups = Groups::new();
    let mut p = Pass::new(self, &mut groups, 0);
    let fl_bufs = [self.buffer(16), self.buffer(16), self.buffer(16)];
    if let Some(fl) = flash.as_ref() {
      let (pipe, bgl) = fl.probe_target();
      p.run_probe::<kernels::attention::FlashVec4>(
        pipe,
        bgl,
        &kernels::attention::FlashVec4Bind {
          fl_qk: &fl_bufs[0],
          fl_v: &fl_bufs[1],
          fl_o: &fl_bufs[2],
        },
      );
    }
    let fl_out = &fl_bufs[2];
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
        rejected.push(KernelRejection::new(
          KernelId::NonCoopProbe,
          RejectionReason::DeviceError("upload failed".into()),
        ));
        return (false, None, None);
      };
      let bias = self.buffer(64);
      let c = self.buffer(64);
      let probe_params =
        kernels::gemm::GemmCompactParams { m: 1, n: 64, k: 32, mode: 0, alpha: 0.0, dual: 0 };
      if let (PortableGemm::F16Compact(g), Some(ex), Some(guard)) =
        (&self.kernels.gemm, f16_exact, &self.compact_ovf)
        && let Some(ex_pipe) = ex.probe_pipe(self.compile_ctx())
      {
        p.run_guarded(pass::OverflowDispatch {
          main: pipe,
          main_bgl: &g.ovf_abi.bgl,
          exact: ex_pipe,
          exact_bgl: &ex.abi.bgl,
          buffers: [&a, &bias, &c, &w, &bias],
          guard,
          params: &probe_params,
          grid: [1, 1, 1],
        });
      } else if let PortableGemm::F16(g) = &self.kernels.gemm {
        let bind = kernels::gemm::GemmF16F16Bind { a4: &a, bias: &bias, c: &c, wf16: &w };
        p.dispatch_typed_shared::<kernels::gemm::GemmF16F16>(
          pipe,
          &g.f16_abi.bgl,
          &bind,
          &probe_params,
          [1, 1, 1],
        );
      }
      Some(c)
    } else {
      None
    };
    let mut encoder = p.into_encoder();
    encoder.copy_buffer_to_buffer(fl_out, 0, &read, 0, 8);
    if let Some(c) = &f16_out {
      encoder.copy_buffer_to_buffer(c, 0, &read, 8, 8);
    }
    let got = match self.submit_read(encoder, &read) {
      Ok(got) => got,
      Err(reason) => {
        rejected.push(KernelRejection::new(KernelId::NonCoopProbe, reason));
        return (false, None, None);
      }
    };
    #[cfg(test)]
    if self.accept_noop_probes {
      let wave = flash.as_ref().map(|op| {
        op.accept(SubgroupLayout::new(32.0, 4.0), rejected);
        32
      });
      return (f16_pipe.is_some(), flash, wave);
    }
    let [fl, f16] = *got.as_slice() else {
      rejected.push(KernelRejection::new(
        KernelId::NonCoopProbe,
        RejectionReason::DeviceError(format!("unexpected readback length {}", got.len())),
      ));
      return (false, None, None);
    };
    let f16_expected = [65536.0, 2.0];
    let f16_ok = f16_pipe.is_some() && f16 == f16_expected;
    if f16_pipe.is_some() && !f16_ok {
      let kernel = if f16_exact.is_some() { KernelId::GemmF16Compact } else { KernelId::GemmF16 };
      rejected.push(KernelRejection::new(
        kernel,
        RejectionReason::ProbeValues {
          got: f16.map(ProbeFloat::new),
          expected: f16_expected.map(ProbeFloat::new),
        },
      ));
    }
    let fl_layout = SubgroupLayout::from(fl);
    let fl_ok = flash.as_ref().is_some_and(|op| op.accept(fl_layout, rejected));
    let probed_wave = fl_ok.then_some(fl_layout.size.get() as u32);
    (f16_ok, flash.filter(|_| fl_ok), probed_wave)
  }

  /// Keeps the non-cooperative F16 GEMM (falling back to the F32 one when it fails its probe)
  /// and `flash_sg` when they pass theirs; enables lazy `relative_f16` when planned.
  pub(super) fn probe_non_coop_fast(
    &mut self,
    flash: Option<Flash>,
    enable_relative: bool,
    rejected: &mut Vec<KernelRejection>,
  ) {
    let has_f16 = self.kernels.gemm.is_f16();
    if has_f16 || flash.is_some() {
      let (f16_ok, fl, probed_wave) = self.probe_non_coop(flash, rejected);
      if has_f16 && !f16_ok {
        self.kernels.gemm = Portable::compile_f32_gemm(&self.gemm_abi, PortableTile::Rows64);
      }
      self.fast.attention = fl;
      self.facts.probed_wave = probed_wave;
    }
    if enable_relative {
      self.fast.relative = Some(Relative::f16(KernelId::RelativeF16));
    }
  }

  /// Keeps each fast kernel whose probe reports its subgroup layout. With all params zero a
  /// kernel sees an empty problem and writes its layout, `subgroups` of `tier.wave()` lanes, to
  /// its output. The probes run in one submission; a device error turns them all off.
  #[cfg(test)]
  pub(super) fn probe(&self, tier: FastTier, compiled: FastPipelines) -> Fast {
    self.probe_into(tier, compiled, &mut Vec::new())
  }

  pub(super) fn probe_into(
    &self,
    tier: FastTier,
    compiled: FastPipelines,
    rejected: &mut Vec<KernelRejection>,
  ) -> Fast {
    let wave = f32::from(tier.wave());
    let FastPipelines { layer_norm, attention } = compiled;
    let ops = &self.kernels.ops;
    let flash_target = attention.as_ref().map(Flash::probe_target);
    let flash_spec = match tier {
      FastTier::Matrix8 => ProbeSpec::of_interface::<kernels::attention::FlashCoop8>(flash_target),
      FastTier::Matrix16(_) => {
        ProbeSpec::of_interface::<kernels::attention::FlashF16>(flash_target)
      }
    };
    let specs = [
      ProbeSpec::of_interface_out::<kernels::LayerNorm>(
        layer_norm.as_ref().map(|p| (p, &ops.layer_norm.abi.bgl)),
        3,
      ),
      flash_spec,
    ];
    let got = match self.run_probes_raw(&specs) {
      Ok(got) => got,
      Err(reason) => {
        rejected.push(KernelRejection::new(KernelId::FastProbe, reason));
        return Fast::default();
      }
    };
    #[cfg(test)]
    let got = if self.accept_noop_probes { vec![SubgroupLayout::new(wave, 4.0); 2] } else { got };
    let &[ln, attn] = got.as_slice() else {
      rejected.push(KernelRejection::new(
        KernelId::FastProbe,
        RejectionReason::DeviceError(format!("unexpected readback length {}", got.len())),
      ));
      return Fast::default();
    };
    let expected = SubgroupLayout::new(wave, 4.0);
    let ln_ok = ln == expected;
    if layer_norm.is_some() && !ln_ok {
      rejected.push(KernelRejection::new(
        KernelId::LayerNormFast,
        RejectionReason::ProbeLayout { got: ln, expected: Some(expected) },
      ));
    }
    let attn_ok = attention.as_ref().is_some_and(|op| op.accept(attn, rejected));
    let (conv_glu, relative) = match tier {
      FastTier::Matrix8 => {
        (attn_ok.then(|| ProbedOp::conv_glu(&ops.conv_glu.abi)), attn_ok.then(Relative::matrix8))
      }
      FastTier::Matrix16(_) => (None, attn_ok.then(|| Relative::f16(KernelId::RelativeFast))),
    };
    Fast {
      tier: attn_ok.then_some(tier),
      gemm: attn_ok.then(|| FastGemm::new(tier)),
      layer_norm: layer_norm.filter(|_| ln_ok),
      conv_glu,
      attention: attention.filter(|_| attn_ok),
      relative,
      metal_gemm: None,
      #[cfg(any(test, feature = "cli"))]
      rel_attn_stream: None,
      layer_norm_sg: false,
      conv_glu_ln_sg: false,
    }
  }

  /// Probes one lazy fast GEMM `(short, tall)` pair for `[tier.wave(), 4.0]`.
  pub(super) fn probe_gemm_pair(
    &self,
    tier: FastTier,
    pair: GemmPair,
    rejected: &mut Vec<KernelRejection>,
  ) -> Option<GemmPair> {
    let expected = SubgroupLayout::new(f32::from(tier.wave()), 4.0);
    let specs = [
      ProbeSpec::of_interface::<kernels::gemm::Gemm>(Some((&pair.short, &self.gemm_abi.bgl))),
      ProbeSpec::of_interface::<kernels::gemm::Gemm>(Some((&pair.tall, &self.gemm_abi.bgl))),
    ];
    let got = match self.run_probes_raw(&specs) {
      Ok(got) => got,
      Err(reason) => {
        rejected.push(KernelRejection::new(KernelId::GemmFast, reason));
        return None;
      }
    };
    #[cfg(test)]
    if self.accept_noop_probes {
      return Some(pair);
    }
    if got.len() != 2 {
      rejected.push(KernelRejection::new(
        KernelId::GemmFast,
        RejectionReason::DeviceError(format!("unexpected readback length {}", got.len())),
      ));
      return None;
    }
    if let Some(&bad) = got.iter().find(|&&g| g != expected) {
      rejected.push(KernelRejection::new(
        KernelId::GemmFast,
        RejectionReason::ProbeLayout { got: bad, expected: Some(expected) },
      ));
      return None;
    }
    Some(pair)
  }

  #[cfg(any(test, feature = "cli"))]
  pub(super) fn probe_rel_attn_stream(
    &self,
  ) -> Option<(kernel::Abi<kernels::ops_test::RelAttnStreamSg>, Pipeline)> {
    let abi = kernel::Abi::<kernels::ops_test::RelAttnStreamSg>::new(&self.device);
    let pipe = kernel::compile_single(
      self.compile_ctx(),
      &abi.layout,
      <kernels::ops_test::RelAttnStreamSgKernel as kernel::Kernel>::DEF,
    )
    .ok()?;
    let spec =
      ProbeSpec::of_interface::<kernels::ops_test::RelAttnStreamSg>(Some((&pipe, &abi.bgl)));
    let got = self.run_probes_raw(&[spec]).ok()?;
    #[cfg(test)]
    if self.accept_noop_probes {
      return Some((abi, pipe));
    }
    let [res] = *got.as_slice() else {
      return None;
    };
    const VALID: [SubgroupLayout; 2] =
      [SubgroupLayout::new(32.0, 2.0), SubgroupLayout::new(64.0, 1.0)];
    VALID.contains(&res).then_some((abi, pipe))
  }
}
