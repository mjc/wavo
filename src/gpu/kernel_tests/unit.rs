// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Typed kernel declarations, shader assembly and Metal instantiations.

use naga::valid::{ValidationFlags, Validator};

use crate::gpu::GemmWeight;
use crate::gpu::kernels::gemm::{gemm_simd_source, gemm_tensor_source};
pub(crate) fn metal_sources_share_helpers_without_duplicates() {
  use crate::gpu::kernel::{Interface, msl_params};
  use crate::gpu::kernels::gemm::Gemm;
  let tensor = gemm_tensor_source(&GemmWeight::ALL);
  let simd = gemm_simd_source(&crate::gpu::metal::SIMD_WEIGHTS);
  let want_params = msl_params(Gemm::PARAMS);
  for (label, src) in [("gemm_tensor", &tensor), ("gemm_simd", &simd)] {
    for sig in [
      "static float gelu(",
      "static float swish_r(",
      "static float swish_l(",
      "static inline half4 load_dense_w4(",
      "static inline void epilogue(",
      "struct Params {",
    ] {
      assert_eq!(src.matches(sig).count(), 1, "{label}: expected 1 `{sig}`");
    }
    assert!(src.contains("#include <metal_stdlib>"), "{label}: missing metal_stdlib include");
    assert!(
      src.contains(&want_params),
      "{label}: Params struct drifted from kernel::msl_params(Gemm::PARAMS)"
    );
  }
  for w in GemmWeight::ALL {
    let tag = format!("host_name(\"{}\")", w.tensor_entry());
    assert_eq!(tensor.matches(&tag).count(), 1, "gemm_tensor missing {tag}");
    let decl = format!("constant constexpr int {} = {};", w.msl_const(), w as u8);
    assert_eq!(tensor.matches(&decl).count(), 1, "gemm_tensor missing `{decl}`");
    let want_simd = usize::from(crate::gpu::metal::SIMD_WEIGHTS.contains(&w));
    assert_eq!(simd.matches(&decl).count(), want_simd, "gemm_simd `{decl}` count mismatch");
  }
  // Verify Metal WTYPE discriminants and epilogue mode cases match Rust/WGSL.
  for (w, id) in [
    (GemmWeight::F32, 0),
    (GemmWeight::F16, 1),
    (GemmWeight::Q8_0, 2),
    (GemmWeight::Q5_0, 3),
    (GemmWeight::Q4_0, 4),
    (GemmWeight::Q4_1, 5),
    (GemmWeight::Q5_1, 6),
    (GemmWeight::Q4_K, 7),
    (GemmWeight::Q6_K, 8),
    (GemmWeight::Q5_K, 9),
  ] {
    assert_eq!(w as u8, id, "GemmWeight::{w:?} discriminant drifted");
    if id >= 3 {
      let pat = format!("if (WTYPE == {})", w.msl_const());
      if id != 9 {
        assert!(tensor.contains(&pat), "gemm_tensor missing `{pat}` for {w:?}");
      }
    }
  }
  for &(name, mode) in &crate::gpu::Epilogue::MSL_MODES {
    let decl = format!("constant constexpr uint {name} = {mode}u;");
    if mode != 0 {
      assert_eq!(tensor.matches(&decl).count(), 1, "gemm_tensor missing `{decl}`");
      assert_eq!(simd.matches(&decl).count(), 1, "gemm_simd missing `{decl}`");
      assert!(
        simd.contains(&format!("case {name}:")) && tensor.contains(&format!("case {name}:")),
        "Metal epilogue missing case {name}"
      );
      assert!(
        crate::gpu::kernels::gemm::GEMM_EPILOGUE.src.text.contains(&format!("case {mode}u:")),
        "WGSL epilogue missing case {mode}u"
      );
    } else {
      assert_eq!(tensor.matches(&decl).count(), 0, "gemm_tensor should not emit unused `{decl}`");
      assert_eq!(simd.matches(&decl).count(), 0, "gemm_simd should not emit unused `{decl}`");
    }
  }
}

pub(crate) fn kernel_frag_dedup_packed_and_interface() {
  use crate::gpu::kernel::{Caps, Def, Frag, Interface, Kernel, Source, msl_params};
  use crate::gpu::kernels::attention::{
    AttentionFast, AttentionFastKernel, FlashCoop8, FlashCoop8Kernel, FlashF16, FlashF16W32Kernel,
    FlashF16W64Kernel, FlashParams, FlashPortableKernel, FlashSgKernel, FlashVec4,
    Relative16kKernel, RelativeF16, RelativeF16Kernel, RelativePortableKernel, RelativeVec4,
    ScoresParams, ValuesParams,
  };
  use crate::gpu::kernels::ops_test::{
    CausalConv2dParams, CausalConvGluParams, FddtParams, RelAttnStreamParams, RelAttnStreamSg,
    RelAttnStreamSgKernel, ShiftKvCacheParams,
  };
  use crate::gpu::kernels::{
    ArgmaxMergeParams, ArgmaxParams, ArgmaxRowsParams, ConvGlu, ConvGluFastKernel, ConvGluKernel,
    ConvGluParams, ConvGluSgKernel, CopyColsParams, DepthwiseParams, FirstDepthwiseParams,
    FlashCausal, FlashCausalKernel, FlashCausalParams, FlattenParams, GroupNormParams,
    Im2colParams, LayerNorm, LayerNormFastKernel, LayerNormKernel, LayerNormParams,
    LayerNormSgKernel, MarkParams, ReluParams, RotaryParams, Shape, SoftmaxParams, SwigluParams,
  };

  // Diamond DAG: shared leaf `A` is referenced via both `B` and `C`, emitted once before both.
  static A: Frag = Frag { src: Source::inline("fn leaf_a() -> u32 { return 1u; }"), uses: &[] };
  static B: Frag =
    Frag { src: Source::inline("fn mid_b() -> u32 { return leaf_a(); }"), uses: &[&A] };
  static C: Frag =
    Frag { src: Source::inline("fn mid_c() -> u32 { return leaf_a(); }"), uses: &[&A] };
  static DIAMOND: Def = Def {
    name: "diamond",
    body: Source::inline("@compute @workgroup_size(WG) fn main() { let _ = mid_b() + mid_c(); }"),
    uses: &[&B, &C],
    needs: Caps::PORTABLE,
    wg: 1,
    params: &[],
    binds: &[],
    variants: 1,
    constants: |_, _| {},
  };
  let wgsl = DIAMOND.wgsl();
  assert_eq!(wgsl.matches("fn leaf_a(").count(), 1, "diamond leaf duplicated:\n{wgsl}");
  let pos_a = wgsl.find("fn leaf_a(").unwrap();
  let pos_b = wgsl.find("fn mid_b(").unwrap();
  let pos_c = wgsl.find("fn mid_c(").unwrap();
  assert!(pos_a < pos_b && pos_a < pos_c, "diamond dependency order wrong:\n{wgsl}");

  // Checked bit-field packing: valid extremes round-trip, any overflow yields `None`.
  let s = Shape::new(8, 2, 128).expect("valid shape");
  assert_eq!((s.heads(), s.group(), s.hd()), (8, 2, 128));
  let max = Shape::new(0xffff, 0xff, 0xff).expect("max shape");
  assert_eq!((max.heads(), max.group(), max.hd()), (0xffff, 0xff, 0xff));
  assert!(Shape::new(0x1_0000, 1, 64).is_none());
  assert!(Shape::new(8, 0x100, 64).is_none());
  assert!(Shape::new(8, 1, 0x100).is_none());

  // Immediate layout sizes and MSL struct generation.
  assert_eq!(std::mem::size_of::<FlashCausalParams>(), 28);
  assert_eq!(std::mem::size_of::<SoftmaxParams>(), 8);
  for (name, size) in [
    ("LayerNormParams", std::mem::size_of::<LayerNormParams>()),
    ("Im2colParams", std::mem::size_of::<Im2colParams>()),
    ("ConvGluParams", std::mem::size_of::<ConvGluParams>()),
    ("RotaryParams", std::mem::size_of::<RotaryParams>()),
    ("GroupNormParams", std::mem::size_of::<GroupNormParams>()),
    ("SwigluParams", std::mem::size_of::<SwigluParams>()),
    ("ReluParams", std::mem::size_of::<ReluParams>()),
    ("ArgmaxParams", std::mem::size_of::<ArgmaxParams>()),
    ("ArgmaxMergeParams", std::mem::size_of::<ArgmaxMergeParams>()),
    ("MarkParams", std::mem::size_of::<MarkParams>()),
    ("CopyColsParams", std::mem::size_of::<CopyColsParams>()),
    ("DepthwiseParams", std::mem::size_of::<DepthwiseParams>()),
    ("FirstDepthwiseParams", std::mem::size_of::<FirstDepthwiseParams>()),
    ("FlattenParams", std::mem::size_of::<FlattenParams>()),
    ("ScoresParams", std::mem::size_of::<ScoresParams>()),
    ("ValuesParams", std::mem::size_of::<ValuesParams>()),
    ("FlashParams", std::mem::size_of::<FlashParams>()),
    ("ArgmaxRowsParams", std::mem::size_of::<ArgmaxRowsParams>()),
    ("FddtParams", std::mem::size_of::<FddtParams>()),
    ("CausalConv2dParams", std::mem::size_of::<CausalConv2dParams>()),
    ("CausalConvGluParams", std::mem::size_of::<CausalConvGluParams>()),
    ("RelAttnStreamParams", std::mem::size_of::<RelAttnStreamParams>()),
    ("ShiftKvCacheParams", std::mem::size_of::<ShiftKvCacheParams>()),
  ] {
    assert!(size > 0 && size <= crate::gpu::kernel::MAX_IMMEDIATES, "{name}: {size} B");
    assert_eq!(size % 4, 0, "{name}: {size} B not 4-byte aligned");
  }
  assert_eq!(std::mem::size_of::<ScoresParams>(), 24);
  assert_eq!(std::mem::size_of::<ValuesParams>(), 20);
  assert_eq!(std::mem::size_of::<FlashParams>(), 28);
  assert_eq!(
    msl_params(FlashCausal::PARAMS),
    "struct Params {\n  uint rows;\n  uint pos;\n  uint cols;\n  uint stride;\n  uint shape;\n  float scale;\n  uint kv_off;\n};\n"
  );

  // Attention and GEMM ProbeSpecs derive bindings, output index, and immediate counts from
  // `Interface`.
  use crate::gpu::kernels::gemm::{Gemm, GemmCompactParams, GemmParams};
  use crate::gpu::tiers::ProbeSpec;
  let check_probe = |spec: ProbeSpec<'_>, bindings: usize, output: usize, params: usize| {
    assert_eq!((spec.bindings, spec.output, spec.params), (bindings, output, params));
  };
  check_probe(ProbeSpec::of_interface::<Gemm>(None), 5, 2, 8);
  assert_eq!(std::mem::size_of::<GemmParams>(), 32);
  assert_eq!(std::mem::size_of::<GemmCompactParams>(), 24);
  check_probe(ProbeSpec::of_interface::<FlashVec4>(None), 3, 2, 7);
  check_probe(ProbeSpec::of_interface::<FlashF16>(None), 3, 2, 7);
  check_probe(ProbeSpec::of_interface::<FlashCoop8>(None), 3, 2, 7);
  check_probe(ProbeSpec::of_interface::<RelativeVec4>(None), 3, 2, 7);
  check_probe(ProbeSpec::of_interface::<RelativeF16>(None), 4, 3, 7);
  check_probe(ProbeSpec::of_interface::<AttentionFast>(None), 4, 3, 7);
  check_probe(ProbeSpec::of_interface_out::<LayerNorm>(None, 3), 6, 3, 4);
  check_probe(ProbeSpec::of_interface::<ConvGlu>(None), 6, 5, 4);
  check_probe(ProbeSpec::of_interface::<RelAttnStreamSg>(None), 5, 4, 6);

  // `ops` / `spatial` shared helper dedup and subgroup capability gates.
  for def in [LayerNormKernel::DEF, LayerNormSgKernel::DEF, LayerNormFastKernel::DEF] {
    let wgsl = def.wgsl();
    assert!(wgsl.matches("fn reduce(").count() <= 1, "{}: duplicate reduce", def.name);
    assert_eq!(wgsl.matches("fn normalized(").count(), 1, "{}: duplicate normalized", def.name);
    assert_eq!(wgsl.matches("fn rope_rot(").count(), 1, "{}: duplicate rope_rot", def.name);
  }
  for def in [ConvGluKernel::DEF, ConvGluSgKernel::DEF, ConvGluFastKernel::DEF] {
    let wgsl = def.wgsl();
    assert!(wgsl.matches("fn reduce(").count() <= 1, "{}: duplicate reduce", def.name);
    assert_eq!(wgsl.matches("fn conv_glu_acc(").count(), 1, "{}: duplicate conv_glu_acc", def.name);
    assert_eq!(wgsl.matches("fn silu(").count(), 1, "{}: duplicate silu", def.name);
  }
  for def in [
    LayerNormSgKernel::DEF,
    LayerNormFastKernel::DEF,
    ConvGluSgKernel::DEF,
    ConvGluFastKernel::DEF,
    RelAttnStreamSgKernel::DEF,
  ] {
    let m = naga::front::wgsl::parse_str(&def.wgsl()).expect("subgroup op parses");
    assert!(
      Validator::new(ValidationFlags::all(), Caps::PORTABLE.to_naga()).validate(&m).is_err(),
      "{} unexpectedly validated without SUBGROUP",
      def.name
    );
  }

  assert_eq!(
    crate::gpu::kernels::PV_ACC_FK.src.text.matches("for (var j = 0u; j < n_keys; j++)").count(),
    1,
    "PV_ACC_FK loop"
  );

  // Attention Frag DAG dedup: shared helpers appear once per module.
  for def in [
    FlashPortableKernel::DEF,
    RelativePortableKernel::DEF,
    Relative16kKernel::DEF,
    FlashSgKernel::DEF,
    RelativeF16Kernel::DEF,
    FlashCoop8Kernel::DEF,
    FlashF16W32Kernel::DEF,
    FlashF16W64Kernel::DEF,
    AttentionFastKernel::DEF,
  ] {
    let src = def.wgsl();
    for helper in [
      "fn pack4(",
      "fn unpack4(",
      "fn store_fp(",
      "fn max_lanes(",
      "fn sum_lanes(",
      "fn online_softmax_fx(",
      "fn online_softmax_exp2(",
      "fn pv_acc_fk(",
      "fn pv_load_v(",
      "alias AM =",
    ] {
      assert!(src.matches(helper).count() <= 1, "{}: duplicated `{helper}`", def.name);
    }
  }

  // Strict capability gate rejects subgroup/coop/f16 attention kernels when declared portable.
  let fc_src = FlashCausalKernel::DEF.wgsl();
  let module = naga::front::wgsl::parse_str(&fc_src).expect("flash_causal parses");
  assert!(
    Validator::new(ValidationFlags::all(), Caps::PORTABLE.to_naga()).validate(&module).is_err(),
    "flash_causal unexpectedly validated without SUBGROUP"
  );
  Validator::new(ValidationFlags::all(), Caps::SUBGROUP.to_naga())
    .validate(&module)
    .expect("flash_causal validates with SUBGROUP");
  for def in [
    FlashSgKernel::DEF,
    RelativeF16Kernel::DEF,
    FlashCoop8Kernel::DEF,
    FlashF16W32Kernel::DEF,
    AttentionFastKernel::DEF,
  ] {
    let m = naga::front::wgsl::parse_str(&def.wgsl()).expect("attention kernel parses");
    assert!(
      Validator::new(ValidationFlags::all(), Caps::PORTABLE.to_naga()).validate(&m).is_err(),
      "{} unexpectedly validated as PORTABLE",
      def.name
    );
  }

  // F32-staged gemm_wide keeps zero `pack2x16float` calls; F16-staged gemm keeps overflow guard.
  let wide_src = crate::gpu::kernels::gemm::GemmWideKernel::DEF.wgsl();
  let wide_code: String = wide_src.lines().filter(|l| !l.trim_start().starts_with("//")).collect();
  assert!(wide_code.contains("var<workgroup> at: array<vec4<f32>, AT>;"));
  assert!(wide_code.contains("var<workgroup> wt: array<vec4<f32>, WT>;"));
  assert!(!wide_code.contains("at16") && !wide_code.contains("wt16"));
  assert!(!wide_code.contains("(pack2x16float("));
  let gemm_src = crate::gpu::kernels::gemm::GemmKernel::DEF.wgsl();
  let gemm_code: String = gemm_src.lines().filter(|l| !l.trim_start().starts_with("//")).collect();
  assert!(gemm_code.contains("var<workgroup> at16: array<vec2<u32>, AT>;"));
  assert!(gemm_code.contains("var<workgroup> wt16: array<vec2<u32>, WT>;"));
  assert!(gemm_code.contains(">= vec4(0x477ff000u)"));
  assert!(gemm_code.contains("fn exact_dot("));

  // GEMM/GEMV Frag DAG dedup: shared helpers appear at most once per module.
  for def in crate::gpu::kernels::ALL {
    if def.name.starts_with("gemm") || def.name.starts_with("gemv") || def.name == "embed" {
      let src = def.wgsl();
      for helper in [
        "fn w_words(",
        "fn w_floats(",
        "fn dot8(",
        "fn load_w8(",
        "fn group_sum(",
        "fn sum64(",
        "fn epilogue(",
        "fn to_half(",
        "fn pack4(",
        "fn unpack4(",
        "fn store_row_strided(",
      ] {
        assert!(src.matches(helper).count() <= 1, "{}: duplicated `{helper}`", def.name);
      }
    }
  }

  // Migrated small model/decoder kernels: packed flags, Params sizes, Frag drift, DAG dedup, and
  // subgroup capability gates.
  use crate::gpu::kernels::cohere::{
    CohereHeadNormParams, CohereHeadNormSgKernel, CohereQkvNormPackParams,
    CohereQkvNormPackSgKernel, CohereSwigluRowsParams,
  };
  use crate::gpu::kernels::decode::{
    DecodeAttendParams, DecodeAttendSgKernel, DecodeCombineSgKernel, DecodePackParams,
  };
  use crate::gpu::kernels::gemma3::{
    G3AttendParams, G3GegluParams, G3KvPackParams, G3RmsAddParams, G3ScaleParams,
  };
  use crate::gpu::kernels::gemma4::{
    G4AttendParams, G4AttendRowsPosSgKernel, G4AttendRowsSgKernel, G4GeluMulParams,
    G4HeadNormRowsParams, G4HeadNormRowsSgKernel, G4PackParams, G4PleParams, G4RmsAddScaleParams,
    G4RmsAddScaleSgKernel,
  };
  use crate::gpu::kernels::qwen3_batch::{
    Q3bAttendParams, Q3bAttendQ8SgKernel, Q3bAttendSgKernel, Q3bCombineSgKernel, Q3bHeadsTpw,
    Q3bPackQ8AtSgKernel, Q3bPackQ8Params, Q3bQkvNormPackQ8SgKernel, Q3bQkvNormPackSgKernel,
    Q3bQkvParams, Q3bRopeSpec,
  };
  use crate::gpu::kernels::qwen35::{
    Q35ArgmaxBMergeParams, Q35ArgmaxBPartParams, Q35AttendBParams, Q35AttendGatedBSgKernel,
    Q35AttendGatedSgKernel, Q35AttendParams, Q35AttnPrepBParams, Q35AttnPrepBSgKernel,
    Q35AttnPrepParams, Q35AttnPrepSgKernel, Q35BaLayout, Q35CombineGatedBSgKernel,
    Q35CombineGatedSgKernel, Q35ConvBParams, Q35ConvParams, Q35CopyU32Params, Q35GdnPrepParams,
    Q35GdnPrepSgKernel, Q35GdnRecurBParams, Q35GdnRecurBSgKernel, Q35GdnRecurParams,
    Q35GdnRecurSgKernel, Q35HeadCounts, Q35HeadLane, Q35HeadRope, Q35IncPosParams,
    Q35NormGatedParams, Q35NormGatedSgKernel, Q35RowsReset,
  };
  use crate::gpu::kernels::tiger::{
    TigerAddPackResParams, TigerAvgPool5HParams, TigerAvgPoolAddHParams,
    TigerConcatTransposeParams, TigerDwConvFlags, TigerDwConvParams, TigerDwImsParams,
    TigerDwPairParams, TigerGlobLnParams, TigerLnAddResTransposeParams, TigerLnResParams,
    TigerOutProjPostParams, TigerQkvPostParams, TigerScatterCtxParams, TigerScatterFlag,
    TigerSoftmaxRowsParams,
  };
  use crate::gpu::kernels::zap::{
    Im2col2dFlags, ZapColMeanParams, ZapConvParams, ZapDw2dParams, ZapGateParams,
    ZapIm2col2dParams, ZapMixNormParams, ZapMixNormSgKernel, ZapRmsNormParams,
    ZapRmsNormRowSgKernel, ZapRmsNormSgKernel, ZapRopePairsParams, ZapScale2Params, ZapZeroParams,
  };
  let tdw = TigerDwConvFlags::new(2, 5, 1, 1, 0, 1).expect("valid tiger dw flags");
  assert_eq!(
    (tdw.stride(), tdw.kernel(), tdw.has_bias(), tdw.do_sig(), tdw.do_relu(), tdw.skip_norm()),
    (2, 5, 1, 1, 0, 1)
  );
  assert!(TigerDwConvFlags::new(16, 5, 0, 0, 0, 0).is_none());
  assert!(TigerDwConvFlags::new(1, 16, 0, 0, 0, 0).is_none());
  assert!(TigerDwConvFlags::new(1, 5, 2, 0, 0, 0).is_none());
  let tsc = TigerScatterFlag::new(128, 1).expect("valid tiger scatter flag");
  assert_eq!((tsc.h_off(), tsc.is_last()), (128, 1));
  assert!(TigerScatterFlag::new(1 << 16, 0).is_none());
  assert!(TigerScatterFlag::new(0, 2).is_none());
  let rr = Q35RowsReset::new(1234, 1).expect("valid rows_reset");
  assert_eq!((rr.rows(), rr.reset()), (1234, 1));
  assert!(Q35RowsReset::new(1 << 31, 0).is_none());
  assert!(Q35RowsReset::new(0, 2).is_none());
  let hl = Q35HeadLane::new(32, 7).expect("valid head_lane");
  assert_eq!((hl.num_v_heads(), hl.lane()), (32, 7));
  assert!(Q35HeadLane::new(1 << 16, 0).is_none());
  let ba = Q35BaLayout::new(64, 48).expect("valid ba_layout");
  assert_eq!((ba.stride(), ba.off()), (64, 48));
  assert!(Q35BaLayout::new(0, 1 << 16).is_none());
  let hc = Q35HeadCounts::new(16, 4).expect("valid head_counts");
  assert_eq!((hc.heads(), hc.kv_heads()), (16, 4));
  let hr = Q35HeadRope::new(128, 64).expect("valid head_rope");
  assert_eq!((hr.hd(), hr.rope_dim()), (128, 64));
  let rs = Q3bRopeSpec::new(128, 1, 0).expect("valid rope_spec");
  assert_eq!((rs.rope_dim(), rs.no_norm(), rs.rope_first()), (128, 1, 0));
  assert!(Q3bRopeSpec::new(1 << 30, 0, 0).is_none());
  assert!(Q3bRopeSpec::new(64, 2, 0).is_none());
  assert!(Q3bRopeSpec::new(64, 0, 2).is_none());
  let ht = Q3bHeadsTpw::new(16, 4).expect("valid heads_tpw");
  assert_eq!((ht.heads(), ht.tpw()), (16, 4));
  assert!(Q3bHeadsTpw::new(1 << 16, 1).is_none());
  let flags = Im2col2dFlags::new(2, 1, 1, 3).expect("valid im2col2d flags");
  assert_eq!((flags.pt(), flags.pf(), flags.transposed(), flags.first()), (2, 1, 1, 3));
  let max_flags = Im2col2dFlags::new(0xff, 0x7f, 1, 0xffff).expect("max im2col2d flags");
  assert_eq!(
    (max_flags.pt(), max_flags.pf(), max_flags.transposed(), max_flags.first()),
    (0xff, 0x7f, 1, 0xffff)
  );
  assert!(Im2col2dFlags::new(0x100, 0, 0, 0).is_none());
  assert!(Im2col2dFlags::new(0, 0x80, 0, 0).is_none());
  assert!(Im2col2dFlags::new(0, 0, 2, 0).is_none());
  assert!(Im2col2dFlags::new(0, 0, 0, 0x1_0000).is_none());

  for (name, size, expected) in [
    ("CohereHeadNormParams", std::mem::size_of::<CohereHeadNormParams>(), 32),
    ("CohereQkvNormPackParams", std::mem::size_of::<CohereQkvNormPackParams>(), 32),
    ("CohereSwigluRowsParams", std::mem::size_of::<CohereSwigluRowsParams>(), 8),
    ("G3GegluParams", std::mem::size_of::<G3GegluParams>(), 4),
    ("G3ScaleParams", std::mem::size_of::<G3ScaleParams>(), 12),
    ("G3KvPackParams", std::mem::size_of::<G3KvPackParams>(), 20),
    ("G3AttendParams", std::mem::size_of::<G3AttendParams>(), 32),
    ("G3RmsAddParams", std::mem::size_of::<G3RmsAddParams>(), 12),
    ("G4GeluMulParams", std::mem::size_of::<G4GeluMulParams>(), 12),
    ("G4PleParams", std::mem::size_of::<G4PleParams>(), 12),
    ("G4RmsAddScaleParams", std::mem::size_of::<G4RmsAddScaleParams>(), 12),
    ("G4PackParams", std::mem::size_of::<G4PackParams>(), 12),
    ("G4HeadNormRowsParams", std::mem::size_of::<G4HeadNormRowsParams>(), 20),
    ("G4AttendParams", std::mem::size_of::<G4AttendParams>(), 24),
    ("ZapIm2col2dParams", std::mem::size_of::<ZapIm2col2dParams>(), 32),
    ("ZapDw2dParams", std::mem::size_of::<ZapDw2dParams>(), 12),
    ("ZapRmsNormParams", std::mem::size_of::<ZapRmsNormParams>(), 12),
    ("ZapMixNormParams", std::mem::size_of::<ZapMixNormParams>(), 8),
    ("ZapGateParams", std::mem::size_of::<ZapGateParams>(), 24),
    ("ZapColMeanParams", std::mem::size_of::<ZapColMeanParams>(), 12),
    ("ZapConvParams", std::mem::size_of::<ZapConvParams>(), 16),
    ("ZapScale2Params", std::mem::size_of::<ZapScale2Params>(), 12),
    ("ZapZeroParams", std::mem::size_of::<ZapZeroParams>(), 8),
    ("ZapRopePairsParams", std::mem::size_of::<ZapRopePairsParams>(), 12),
    ("DecodeAttendParams", std::mem::size_of::<DecodeAttendParams>(), 32),
    ("DecodePackParams", std::mem::size_of::<DecodePackParams>(), 28),
    ("Q35ConvParams", std::mem::size_of::<Q35ConvParams>(), 28),
    ("Q35GdnPrepParams", std::mem::size_of::<Q35GdnPrepParams>(), 28),
    ("Q35GdnRecurParams", std::mem::size_of::<Q35GdnRecurParams>(), 32),
    ("Q35NormGatedParams", std::mem::size_of::<Q35NormGatedParams>(), 20),
    ("Q35AttnPrepParams", std::mem::size_of::<Q35AttnPrepParams>(), 32),
    ("Q35AttendParams", std::mem::size_of::<Q35AttendParams>(), 32),
    ("Q35CopyU32Params", std::mem::size_of::<Q35CopyU32Params>(), 12),
    ("Q35ConvBParams", std::mem::size_of::<Q35ConvBParams>(), 20),
    ("Q35GdnRecurBParams", std::mem::size_of::<Q35GdnRecurBParams>(), 32),
    ("Q35AttnPrepBParams", std::mem::size_of::<Q35AttnPrepBParams>(), 28),
    ("Q35AttendBParams", std::mem::size_of::<Q35AttendBParams>(), 32),
    ("Q35ArgmaxBPartParams", std::mem::size_of::<Q35ArgmaxBPartParams>(), 16),
    ("Q35ArgmaxBMergeParams", std::mem::size_of::<Q35ArgmaxBMergeParams>(), 12),
    ("Q35IncPosParams", std::mem::size_of::<Q35IncPosParams>(), 8),
    ("Q3bQkvParams", std::mem::size_of::<Q3bQkvParams>(), 32),
    ("Q3bAttendParams", std::mem::size_of::<Q3bAttendParams>(), 32),
    ("Q3bPackQ8Params", std::mem::size_of::<Q3bPackQ8Params>(), 32),
    ("TigerGlobLnParams", std::mem::size_of::<TigerGlobLnParams>(), 24),
    ("TigerAvgPool5HParams", std::mem::size_of::<TigerAvgPool5HParams>(), 32),
    ("TigerAvgPoolAddHParams", std::mem::size_of::<TigerAvgPoolAddHParams>(), 20),
    ("TigerConcatTransposeParams", std::mem::size_of::<TigerConcatTransposeParams>(), 28),
    ("TigerAddPackResParams", std::mem::size_of::<TigerAddPackResParams>(), 16),
    ("TigerQkvPostParams", std::mem::size_of::<TigerQkvPostParams>(), 32),
    ("TigerSoftmaxRowsParams", std::mem::size_of::<TigerSoftmaxRowsParams>(), 16),
    ("TigerScatterCtxParams", std::mem::size_of::<TigerScatterCtxParams>(), 28),
    ("TigerDwConvParams", std::mem::size_of::<TigerDwConvParams>(), 20),
    ("TigerDwPairParams", std::mem::size_of::<TigerDwPairParams>(), 20),
    ("TigerDwImsParams", std::mem::size_of::<TigerDwImsParams>(), 24),
    ("TigerOutProjPostParams", std::mem::size_of::<TigerOutProjPostParams>(), 20),
    ("TigerLnAddResTransposeParams", std::mem::size_of::<TigerLnAddResTransposeParams>(), 16),
    ("TigerLnResParams", std::mem::size_of::<TigerLnResParams>(), 12),
  ] {
    assert_eq!(size, expected, "{name} byte size drifted");
    assert!(size <= crate::gpu::kernel::MAX_IMMEDIATES, "{name} exceeds 32 B");
    assert_eq!(size % 4, 0, "{name} not 4-byte aligned");
  }

  for def in crate::gpu::kernels::ALL {
    let is_model = ["cohere_", "g3_", "g4_", "zap_", "decode_", "q35_", "q3b_", "tiger_"]
      .iter()
      .any(|prefix| def.name.starts_with(prefix));
    if is_model {
      let src = def.wgsl();
      for helper in [
        "var<workgroup> red:",
        "var<workgroup> red2:",
        "var<workgroup> red_n:",
        "var<workgroup> red_m:",
        "var<workgroup> red_v:",
        "var<workgroup> red_m2:",
        "var<workgroup> red_v2:",
        "fn sum64(",
        "fn max64(",
        "fn max32(",
        "fn group_sum(",
        "fn reduce(",
        "fn reduce128(",
        "fn reduce256_pair(",
        "fn rope_rot(",
        "fn norm_rotate_pair(",
        "fn g4_attend_row(",
        "fn kv_dot_k(",
        "fn kv_dot_k_pair(",
        "fn kv_v_acc(",
        "fn kv_v_acc_pair(",
        "fn lane_phys(",
        "fn gdn_step_128(",
        "fn attn_prep_impl(",
        "fn attend_gated_impl(",
        "fn combine_gated_row(",
        "fn qnp_norm_rope(",
        "fn q8_quantize_pair(",
        "fn silu(",
        "fn sigmoid(",
        "fn gelu_tanh(",
        "fn to_half(",
        "fn pack_half2(",
        "fn chan_merge(",
        "fn moments_eq(",
        "fn moments(",
        "fn moments_pair_eq(",
        "fn avg_pool_bounds(",
        "fn zero_qkv_pad(",
        "fn ln_stats64(",
        "fn dw_h_stats(",
        "fn dw_h_apply(",
        "fn ims_store(",
      ] {
        assert!(src.matches(helper).count() <= 1, "{}: duplicated `{helper}`", def.name);
      }
    }
  }
  for def in [
    CohereHeadNormSgKernel::DEF,
    CohereQkvNormPackSgKernel::DEF,
    G4RmsAddScaleSgKernel::DEF,
    G4HeadNormRowsSgKernel::DEF,
    G4AttendRowsSgKernel::DEF,
    G4AttendRowsPosSgKernel::DEF,
    ZapRmsNormSgKernel::DEF,
    ZapRmsNormRowSgKernel::DEF,
    ZapMixNormSgKernel::DEF,
    DecodeAttendSgKernel::DEF,
    DecodeCombineSgKernel::DEF,
    Q35GdnPrepSgKernel::DEF,
    Q35GdnRecurSgKernel::DEF,
    Q35NormGatedSgKernel::DEF,
    Q35AttnPrepSgKernel::DEF,
    Q35AttendGatedSgKernel::DEF,
    Q35CombineGatedSgKernel::DEF,
    Q35GdnRecurBSgKernel::DEF,
    Q35AttnPrepBSgKernel::DEF,
    Q35AttendGatedBSgKernel::DEF,
    Q35CombineGatedBSgKernel::DEF,
    Q3bQkvNormPackSgKernel::DEF,
    Q3bQkvNormPackQ8SgKernel::DEF,
    Q3bAttendSgKernel::DEF,
    Q3bAttendQ8SgKernel::DEF,
    Q3bCombineSgKernel::DEF,
    Q3bPackQ8AtSgKernel::DEF,
  ] {
    let m = naga::front::wgsl::parse_str(&def.wgsl()).expect("subgroup model kernel parses");
    assert!(
      Validator::new(ValidationFlags::all(), Caps::PORTABLE.to_naga()).validate(&m).is_err(),
      "{} unexpectedly validated as PORTABLE",
      def.name
    );
  }
}

pub(super) fn section_boundaries() {
  use crate::gpu::source::wgsl_section;
  const SAMPLE: &str =
    "// @section gemv_k\r\n\r\n  a\r\n b\r\n \r\n// @section empty\n\t\n// @section gemv\nend";
  const FIRST: (&str, usize) = wgsl_section(SAMPLE, "gemv_k");
  assert_eq!(FIRST, ("  a\r\n b", 3));
  assert_eq!(wgsl_section(SAMPLE, "empty"), ("", 0));
  assert_eq!(wgsl_section(SAMPLE, "gemv"), ("end", 9));
  assert!(std::panic::catch_unwind(|| wgsl_section(SAMPLE, "gem")).is_err());
  assert!(std::panic::catch_unwind(|| wgsl_section("// @section a\n// @section a", "a")).is_err());
}
