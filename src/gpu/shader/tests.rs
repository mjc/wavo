// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
use std::collections::BTreeSet;

use super::*;

fn top_level_fns(src: &str) -> Vec<&str> {
  let mut names = Vec::new();
  for line in src.lines() {
    let line = line.trim_start();
    if let Some(rest) = line.strip_prefix("fn ")
      && let Some(end) = rest.find('(')
    {
      names.push(rest[..end].trim());
    }
  }
  names
}

fn assert_valid_module(label: &str, src: &str) {
  let mut seen = BTreeSet::new();
  for name in top_level_fns(src) {
    assert!(seen.insert(name), "{label}: duplicate fn `{name}`");
  }
  let mut past_directives = false;
  for line in src.lines() {
    let t = line.trim();
    if t.is_empty() || t.starts_with("//") {
      continue;
    }
    if t.starts_with("enable ") {
      assert!(!past_directives, "{label}: enable directive after declaration: {t}");
    } else {
      past_directives = true;
    }
  }
}

fn assert_naga_valid(
  label: &str,
  src: &str,
  caps: wgpu::naga::valid::Capabilities,
) -> wgpu::naga::Module {
  let module = wgpu::naga::front::wgsl::parse_str(src)
    .unwrap_or_else(|e| panic!("{label}: naga parse failed:\n{}", e.emit_to_string(src)));
  let mut validator =
    wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), caps);
  validator
    .validate(&module)
    .unwrap_or_else(|e| panic!("{label}: naga validation failed:\n{}", e.emit_to_string(src)));
  let gctx = module.to_ctx();
  for (_, g) in module.global_variables.iter() {
    if g.space == wgpu::naga::AddressSpace::Immediate {
      let bytes = module.types[g.ty].inner.size(gctx);
      assert!(bytes <= 32, "{label}: immediate struct is {bytes} B (> max_immediate_size 32 B)");
    }
  }
  module
}

fn workgroup_bytes(module: &wgpu::naga::Module) -> u32 {
  let gctx = module.to_ctx();
  module
    .global_variables
    .iter()
    .filter(|(_, g)| g.space == wgpu::naga::AddressSpace::WorkGroup)
    .map(|(_, g)| module.types[g.ty].inner.size(gctx))
    .sum()
}

#[test]
fn assembled_shaders_have_unique_fns_and_leading_directives() {
  use wgpu::naga::valid::Capabilities as Caps;

  use crate::gpu::tiers::{Matrix16, RowTiling};

  let portable_caps = Caps::IMMEDIATES | Caps::SHADER_FLOAT16_IN_FLOAT32;
  let subgroup_caps = portable_caps | Caps::SUBGROUP;
  let f16_caps = portable_caps | Caps::SHADER_FLOAT16;
  let f32_coop_caps = subgroup_caps | Caps::SUBGROUP_BARRIER | Caps::COOPERATIVE_MATRIX;
  let coop_caps = f16_caps | Caps::SUBGROUP | Caps::SUBGROUP_BARRIER | Caps::COOPERATIVE_MATRIX;
  let caps_for = |red: Reduction| match red {
    Reduction::Portable => portable_caps,
    Reduction::Subgroup => subgroup_caps,
  };
  let m8_prelude = concat!(
    "enable f16;\n",
    "enable wgpu_cooperative_matrix;\n",
    "const F: u32 = 8u;\n",
    "alias AM = coop_mat8x8<f16, A>;\n",
    "alias BM = coop_mat8x8<f16, B>;\n",
    "alias CM = coop_mat8x8<f32, C>;\n",
  );
  for st in [WtStaging::F16, WtStaging::F32] {
    for red in [Reduction::Portable, Reduction::Subgroup] {
      for cpu in [false, true] {
        let label = format!("gemm({st:?},{red:?},{cpu})");
        let src = gemm_source(st, red, cpu);
        assert_valid_module(&label, &src);
        assert_naga_valid(&label, &src, caps_for(red));
      }
    }
  }
  for stage in [FastStage::Packed, FastStage::F16] {
    let label = format!("gemm_fast({stage:?})");
    let src = gemm_fast_source(m8_prelude, stage);
    assert_valid_module(&label, &src);
    assert_naga_valid(&label, &src, coop_caps);
    let want = match stage {
      FastStage::Packed => "stage_w_tile(n0, k0, lane);",
      FastStage::F16 => "stage_wf16_tile(n0, k0, lane);",
    };
    assert!(src.contains(want), "missing {want}");
  }
  for (label, src, caps) in [
    ("gemm_f16", gemm_f16_source(), f16_caps),
    ("gemm_f16_compact", gemm_f16_compact_source(), f16_caps),
    ("gemm_f16_compact_exact", gemm_f16_compact_exact_source(), portable_caps),
    ("compact_reset", compact_reset_source().to_string(), portable_caps),
    ("attention", attention_source(), portable_caps),
    ("spatial", spatial_source(), portable_caps),
    ("relative_16k", relative_16k_source(), f16_caps),
    ("relative_f16", relative_f16_source(), subgroup_caps),
    ("flash_sg", flash_sg_source(), subgroup_caps),
    ("flash_causal", flash_causal_source(), subgroup_caps),
    ("rel_attn_stream_sg", rel_attn_stream_sg_source(), subgroup_caps),
    ("ops_fast", ops_fast_source(), subgroup_caps),
    ("attention_fast", attention_fast_source(), f32_coop_caps),
    ("flash_coop8", flash_coop8_source(), f32_coop_caps),
    ("flash_f16_w32", flash_f16_source(Matrix16::Wave32.flash_f16_prelude()), coop_caps),
    (
      "flash_f16_w64",
      flash_f16_source(Matrix16::Wave64(RowTiling::Single).flash_f16_prelude()),
      coop_caps,
    ),
    ("gemma3", gemma3_source(), portable_caps),
    ("tiger", tiger_source(), portable_caps),
  ] {
    assert_valid_module(label, &src);
    let module = assert_naga_valid(label, &src, caps);
    if label == "relative_16k" {
      assert_eq!(workgroup_bytes(&module), 2048, "relative_16k LDS changed");
    } else if label == "gemm_f16_compact" {
      assert_eq!(workgroup_bytes(&module), 2052, "gemm_f16_compact LDS changed");
    } else if label == "gemm_f16_compact_exact" {
      assert_eq!(workgroup_bytes(&module), 4, "gemm_f16_compact_exact LDS changed");
    }
  }
  for red in [Reduction::Portable, Reduction::Subgroup] {
    let caps = caps_for(red);
    for (name, src) in [
      ("decode", decode_source(red)),
      ("ops", ops_source(red)),
      ("zap", zap_source(red)),
      ("cohere", cohere_source(red)),
      ("qwen35", qwen35_source(red)),
      ("gemma4", gemma4_source(red)),
      ("qwen3_batch", qwen3_batch_source(red)),
    ] {
      let label = format!("{name}({red:?})");
      assert_valid_module(&label, &src);
      assert_naga_valid(&label, &src, caps);
    }
  }
}

#[test]
fn gemm_and_gemm_fast_bodies_share_no_duplicate_helpers() {
  let a: BTreeSet<&str> = top_level_fns(GEMM_BODY).into_iter().collect();
  let b: BTreeSet<&str> = top_level_fns(GEMM_FAST_BODY).into_iter().collect();
  let overlap: Vec<&str> = a.intersection(&b).copied().collect();
  assert_eq!(overlap, vec!["gemm"], "unexpected duplicated helpers: {overlap:?}");
}

#[test]
fn metal_sources_share_helpers_without_duplicates() {
  let tensor = gemm_tensor_source(&crate::gpu::GemmWeight::ALL);
  let simd = gemm_simd_source();
  for (label, src) in [("gemm_tensor", &tensor), ("gemm_simd", &simd)] {
    for sig in [
      "static float gelu(",
      "static float swish_r(",
      "static float swish_l(",
      "static inline half4 load_dense_w4(",
      "static inline void epilogue(",
    ] {
      assert_eq!(src.matches(sig).count(), 1, "{label}: expected 1 `{sig}`");
    }
    assert!(src.contains("#include <metal_stdlib>"), "{label}: missing metal_stdlib include");
    assert!(src.contains("struct Params {"), "{label}: missing Params struct");
  }
  for w in crate::gpu::GemmWeight::ALL {
    let tag = format!("host_name(\"{}\")", w.tensor_entry());
    assert_eq!(tensor.matches(&tag).count(), 1, "gemm_tensor missing {tag}");
  }
}

#[test]
fn reductions_barrier_before_reusing_workgroup_memory() {
  for mode in [PortableGroupSum::PerGroup, PortableGroupSum::WholeGroup] {
    let src = emit_group_sum(mode, Reduction::Portable);
    assert!(src.contains("workgroupBarrier();\n  return r;"), "portable {mode:?} group_sum: {src}");
  }
  let narrow = emit_group_sum(PortableGroupSum::PerGroup, Reduction::Subgroup);
  assert!(narrow.contains("if (width == 32u) { return subgroupAdd(s); }"), "{narrow}");
  assert!(narrow.contains("if (width >= 64u) {"), "{narrow}");
  assert!(narrow.contains("red[lid] = s;"), "no portable fallback below 32 lanes: {narrow}");
  assert!(narrow.contains("workgroupBarrier();\n  return r;"), "{narrow}");
  let r256 = emit_reduce("reduce", 256, "red", ReduceOp::Dynamic, Reduction::Subgroup);
  assert!(r256.contains("if (width >= 256u) {\n    workgroupBarrier();\n    return r;"), "{r256}");
  let pair = emit_reduce256_pair(Reduction::Subgroup);
  assert!(
    pair.contains("if (width >= 256u) {\n    workgroupBarrier();\n    return vec2(r0, r1);"),
    "{pair}"
  );
}

#[test]
fn portable_sources_contain_no_subgroup_ops() {
  let subgroup_ops = ["subgroupAdd(", "subgroupMax(", "subgroupShuffleXor(", "subgroupShuffle("];
  for (name, src) in [
    ("gemm", gemm_source(WtStaging::F16, Reduction::Portable, false)),
    ("gemm_f32_wt", gemm_source(WtStaging::F32, Reduction::Portable, false)),
    ("gemm_cpu", gemm_source(WtStaging::F16, Reduction::Portable, true)),
    ("attention", attention_source()),
    ("spatial", spatial_source()),
    ("decode", decode_source(Reduction::Portable)),
    ("ops", ops_source(Reduction::Portable)),
    ("zap", zap_source(Reduction::Portable)),
    ("cohere", cohere_source(Reduction::Portable)),
    ("gemma3", gemma3_source()),
    ("tiger", tiger_source()),
    ("qwen35", qwen35_source(Reduction::Portable)),
    ("gemma4", gemma4_source(Reduction::Portable)),
    ("qwen3_batch", qwen3_batch_source(Reduction::Portable)),
    ("gemm_f16_compact_exact", gemm_f16_compact_exact_source()),
    ("compact_reset", compact_reset_source().to_string()),
  ] {
    for op in subgroup_ops {
      assert!(!src.contains(op), "portable {name} contains subgroup op `{op}`");
    }
    assert!(!src.contains("enable f16;"), "portable {name} contains `enable f16;`");
    if !name.starts_with("gemm") {
      let has_tanh_call = src.match_indices("tanh(").any(|(i, _)| {
        !src
          .as_bytes()
          .get(i.wrapping_sub(1))
          .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
      });
      assert!(!has_tanh_call, "portable {name} contains FXC-unsafe `tanh(`");
    }
  }
  for (name, src) in [
    ("gemm_f16", gemm_f16_source()),
    ("gemm_f16_compact", gemm_f16_compact_source()),
    ("relative_16k", relative_16k_source()),
  ] {
    for op in subgroup_ops {
      assert!(!src.contains(op), "{name} contains subgroup op `{op}`");
    }
  }
}

#[test]
fn pass3_shared_helpers_and_tiger_templates_are_wired() {
  let ops = ops_source(Reduction::Portable);
  let q35 = qwen35_source(Reduction::Portable);
  for (label, src) in [("ops", &ops), ("qwen35", &q35)] {
    assert_eq!(src.matches("fn argmax_step(").count(), 1, "{label}: argmax_step");
    assert_eq!(src.matches("fn argmax_reduce256(").count(), 1, "{label}: argmax_reduce256");
    assert!(!src.contains("amb_v"), "{label}: stale amb_v declaration");
  }
  assert!(ops_fast_source().contains("rope_rot("), "ops_fast should reuse rope_rot");
  assert!(ops.contains("rope_rot("), "ops should reuse rope_rot");

  let q3b = qwen3_batch_source(Reduction::Portable);
  for sig in [
    "fn kv_dot_k_pair(",
    "fn kv_v_acc_pair(",
    "fn q8_dot8_pair(",
    "fn q8_dot8_single(",
    "fn load_q4(",
    "fn load_vsc(",
  ] {
    assert_eq!(q3b.matches(sig).count(), 1, "qwen3_batch: expected 1 `{sig}`");
  }
  for (label, src) in [("flash_sg", flash_sg_source()), ("relative_f16", relative_f16_source())] {
    assert_eq!(src.matches("online_softmax_exp2(").count(), 2, "{label}: def + call");
  }
  assert_eq!(
    attention_source().matches("online_softmax_fx(").count(),
    3,
    "attention: def + flash + relative"
  );

  let tiger = tiger_source();
  for entry in [
    "fn glob_ln(",
    "fn dw_pass1_stats(",
    "fn dw_conv_norm(",
    "fn dw_conv_norm_pair(",
    "fn dw_conv_norm_ims(",
    "fn avg_pool5(",
    "fn avg_pool_add(",
    "fn concat_transpose(",
    "fn add_pack_res(",
    "fn qkv_post_tiled(",
    "fn qkv_post(",
    "fn softmax_rows(",
    "fn scatter_ctx(",
    "fn out_proj_post(",
    "fn ln_add_res_transpose(",
    "fn ln_add_res_inplace(",
    "fn ln_add_res_pack(",
  ] {
    assert_eq!(tiger.matches(entry).count(), 1, "tiger: expected 1 `{entry}`");
  }
  assert_eq!(tiger.matches("zero_qkv_pad(").count(), 3, "tiger: def + 2 calls");
}
