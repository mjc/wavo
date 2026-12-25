// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Model- and decoder-specific WGSL shader assembly (`decode`, `zap`, `cohere`, `gemma3`,
//! `gemma4`, `tiger`, `qwen35`, and `qwen3_batch`).

use super::combine::{
  CombineSpec, emit_combine, emit_combine_decls, emit_kv_dot_k, emit_kv_v_acc, emit_lane_phys,
};
use super::emit::{
  PortableGroupSum, ReduceOp, emit_group_sum, emit_max32, emit_reduce, emit_reduce256_pair,
};
use super::{ACTIVATIONS, HALF, PARAMS, ROPE, Reduction, assemble};

const DECODE_BODY: &str = include_str!("../decode.wgsl");
const ZAP_BODY: &str = include_str!("../zap.wgsl");
const COHERE_BODY: &str = include_str!("../cohere.wgsl");
const GEMMA3_BODY: &str = include_str!("../gemma3.wgsl");
const GEMMA4_BODY: &str = include_str!("../gemma4.wgsl");
const TIGER_BODY: &str = include_str!("../tiger.wgsl");
const QWEN35_BODY: &str = include_str!("../qwen35.wgsl");
const QWEN3_BATCH_BODY: &str = include_str!("../qwen3_batch.wgsl");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TigerLnResKind {
  OutProj,
  Transpose,
  Inplace,
  Pack,
}

/// Generates `tiger.wgsl`'s four 64-thread LayerNorm4D(eps=1e-5) + residual kernels from one
/// template while preserving exact binding layouts, arithmetic order, and entry-point names.
fn emit_tiger_ln_res(kind: TigerLnResKind) -> String {
  let (entry, pfx, has_res, prelu, dst_mode) = match kind {
    TigerLnResKind::OutProj => ("out_proj_post", "op", false, true, "inplace"),
    TigerLnResKind::Transpose => ("ln_add_res_transpose", "lt", true, false, "transpose"),
    TigerLnResKind::Inplace => ("ln_add_res_inplace", "li", false, false, "inplace"),
    TigerLnResKind::Pack => ("ln_add_res_pack", "lp", true, false, "pack"),
  };
  let mut decls = format!("@group(0) @binding(0) var<storage, read> {pfx}_src: array<f32>;\n");
  let mut bi = 1;
  if has_res {
    decls
      .push_str(&format!("@group(0) @binding({bi}) var<storage, read> {pfx}_res: array<f32>;\n"));
    bi += 1;
  }
  decls.push_str(&format!(
    "@group(0) @binding({bi}) var<storage, read> {pfx}_nw: array<f32>;\n\
@group(0) @binding({}) var<storage, read> {pfx}_nb: array<f32>;\n\
@group(0) @binding({}) var<storage, read_write> {pfx}_dst: array<f32>;\n",
    bi + 1,
    bi + 2
  ));
  let header = match kind {
    TigerLnResKind::OutProj => {
      "  let row = wg.y * 65535u + wg.x;\n  let valid = row < p.a;\n  let d = p.b;\n  let d_n = p.c;\n  let d_k = p.d;\n  let alpha = bitcast<f32>(p.e);\n  let inv_d = 1.0 / f32(d);\n  let s_base = row * d_n;\n  let r_base = row * d_k;"
    }
    TigerLnResKind::Transpose => {
      "  let j = wg.x;\n  let i = wg.y;\n  let d0 = p.a;\n  let d1 = p.b;\n  let d = p.c;\n  let d_k = p.d;\n  let inv_d = 1.0 / f32(d);\n  let s_base = (i * d1 + j) * d_k;\n  let d_base = (j * d0 + i) * d_k;"
    }
    TigerLnResKind::Inplace => {
      "  let row = wg.y * 65535u + wg.x;\n  let valid = row < p.a;\n  let d = p.b;\n  let d_k = p.c;\n  let inv_d = 1.0 / f32(d);\n  let s_base = row * d_k;\n  let r_base = s_base;"
    }
    TigerLnResKind::Pack => {
      "  let row = wg.y * 65535u + wg.x;\n  let valid = row < p.a;\n  let d = p.b;\n  let d_k = p.c;\n  let inv_d = 1.0 / f32(d);\n  let s_base = row * d_k;\n  let d_base = row * d;"
    }
  };
  let val = |ch: &str| {
    if prelu {
      format!("prelu_val({pfx}_src[s_base + {ch}], alpha)")
    } else {
      format!("{pfx}_src[s_base + {ch}]")
    }
  };
  let guard_open = if kind == TigerLnResKind::Transpose { "" } else { "  if (valid) {\n" };
  let guard_close = if kind == TigerLnResKind::Transpose { "" } else { "  }\n" };
  let write_body = match dst_mode {
    "inplace" => format!(
      "    for (var ch = lid; ch < d_k; ch += 64u) {{\n\
      if (ch < d) {{\n\
        let v = {};\n\
        {pfx}_dst[r_base + ch] += (v - mean) * rstd * {pfx}_nw[ch] + {pfx}_nb[ch];\n\
      }} else {{\n\
        {pfx}_dst[r_base + ch] = 0.0;\n\
      }}\n\
    }}\n",
      val("ch")
    ),
    "transpose" => format!(
      "  for (var ch = lid; ch < d_k; ch += 64u) {{\n\
    var v = 0.0;\n\
    if (ch < d) {{\n\
      v = {pfx}_res[s_base + ch] + ({} - mean) * rstd * {pfx}_nw[ch] + {pfx}_nb[ch];\n\
    }}\n\
    {pfx}_dst[d_base + ch] = v;\n\
  }}\n",
      val("ch")
    ),
    _ => format!(
      "    for (var ch = lid; ch < d; ch += 64u) {{\n\
      {pfx}_dst[d_base + ch] = {pfx}_res[s_base + ch] + ({} - mean) * rstd * {pfx}_nw[ch] + {pfx}_nb[ch];\n\
    }}\n",
      val("ch")
    ),
  };
  format!(
    "{decls}\n@compute @workgroup_size(64)\n\
fn {entry}(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {{\n\
{header}\n\
  var s = 0.0;\n\
{guard_open}    for (var ch = lid; ch < d; ch += 64u) {{ s += {}; }}\n{guard_close}\
  let mean = sum64(s, lid) * inv_d;\n\
  var sq = 0.0;\n\
{guard_open}    for (var ch = lid; ch < d; ch += 64u) {{\n\
      let diff = {} - mean;\n\
      sq += diff * diff;\n\
    }}\n{guard_close}\
  let rstd = inverseSqrt(sum64(sq, lid) * inv_d + 1e-5);\n\
{guard_open}{write_body}{guard_close}}}\n",
    val("ch"),
    val("ch")
  )
}

pub(in crate::gpu) fn decode_source(reduction: Reduction) -> String {
  let r256 = emit_reduce("reduce", 256, "red", ReduceOp::Dynamic, reduction);
  let r128 = emit_reduce("reduce128", 128, "red", ReduceOp::Dynamic, reduction);
  let dot_k = emit_kv_dot_k("kv_dot_k", "q", "at_kv", true);
  let v_acc = emit_kv_v_acc("kv_v_acc", "s", "at_kv");
  let cb = emit_combine(&CombineSpec {
    entry: "combine",
    wg: 128,
    reduce_fn: "reduce128",
    hd_expr: "p.dim",
    parts_expr: "(p.n + KEYS - 1u) / KEYS",
    out_base_expr: "(p.src * num_workgroups.x + head) * hd",
    gate_base_expr: None,
    active_mask_expr: None,
    has_p1_and_gt256: true,
    check_wc_pos: false,
  });
  assemble(&[], &[DECODE_BODY, HALF, &r256, &r128, &dot_k, &v_acc, emit_combine_decls(false), &cb])
}

pub(in crate::gpu) fn zap_source(reduction: Reduction) -> String {
  let t256 = emit_reduce("total", 256, "red", ReduceOp::Sum, reduction);
  let t64 = emit_reduce("total64", 64, "red", ReduceOp::Sum, reduction);
  assemble(&[], &[PARAMS, ZAP_BODY, ACTIVATIONS, ROPE, &t256, &t64])
}

pub(in crate::gpu) fn cohere_source(reduction: Reduction) -> String {
  let t64 = emit_reduce("total", 64, "red", ReduceOp::Sum, reduction);
  assemble(&[], &[PARAMS, COHERE_BODY, HALF, ACTIVATIONS, ROPE, &t64])
}

pub(in crate::gpu) fn gemma3_source() -> String {
  let r256 = emit_reduce("reduce256", 256, "att_red", ReduceOp::Dynamic, Reduction::Portable);
  let dot_k = emit_kv_dot_k("kv_dot_k", "att_q", "at_kv", false);
  let v_acc = emit_kv_v_acc("kv_v_acc", "att_s", "at_kv");
  let cb = emit_combine(&CombineSpec {
    entry: "combine",
    wg: 256,
    reduce_fn: "reduce256",
    hd_expr: "p.b",
    parts_expr: "(p.a + KEYS - 1u) / KEYS",
    out_base_expr: "((p.f + wg.y) * num_workgroups.x + wg.x) * hd",
    gate_base_expr: None,
    active_mask_expr: None,
    has_p1_and_gt256: false,
    check_wc_pos: true,
  });
  assemble(
    &[],
    &[
      PARAMS,
      GEMMA3_BODY,
      HALF,
      ACTIVATIONS,
      &r256,
      &dot_k,
      &v_acc,
      emit_combine_decls(false),
      &cb,
    ],
  )
}

pub(in crate::gpu) fn tiger_source() -> String {
  let s256 = emit_reduce("sum256", 256, "red", ReduceOp::Sum, Reduction::Portable);
  let m256 = emit_reduce("max256", 256, "red", ReduceOp::Max, Reduction::Portable);
  let s64 = emit_reduce("sum64", 64, "red", ReduceOp::Sum, Reduction::Portable);
  let ln = [
    TigerLnResKind::OutProj,
    TigerLnResKind::Transpose,
    TigerLnResKind::Inplace,
    TigerLnResKind::Pack,
  ]
  .map(emit_tiger_ln_res);
  assemble(&[], &[PARAMS, TIGER_BODY, &s256, &m256, &s64, &ln[0], &ln[1], &ln[2], &ln[3]])
}

pub(in crate::gpu) fn qwen35_source(reduction: Reduction) -> String {
  let gs = emit_group_sum(PortableGroupSum::WholeGroup, reduction);
  let t64 = emit_reduce("total", 64, "red", ReduceOp::Sum, reduction);
  let r256 = emit_reduce("reduce256", 256, "att_red", ReduceOp::Dynamic, reduction);
  let lp = emit_lane_phys(32);
  let dot_k = emit_kv_dot_k("kv_dot_k", "att_q", "at_kv", true);
  let v_acc = emit_kv_v_acc("kv_v_acc", "att_s", "at_kv");
  let cb = emit_combine(&CombineSpec {
    entry: "combine_gated",
    wg: 256,
    reduce_fn: "reduce256",
    hd_expr: "p.b",
    parts_expr: "((p.a & 0x7fffffffu) + KEYS - 1u) / KEYS",
    out_base_expr: "((p.f + wg.y) * num_workgroups.x + wg.x) * hd",
    gate_base_expr: Some("(p.f + wg.y) * p.g + wg.x * 2u * hd + hd"),
    active_mask_expr: None,
    has_p1_and_gt256: false,
    check_wc_pos: true,
  });
  let cb_b = emit_combine(&CombineSpec {
    entry: "combine_gated_b",
    wg: 256,
    reduce_fn: "reduce256",
    hd_expr: "p.b",
    parts_expr: "((p.a & 0x7fffffffu) + KEYS - 1u) / KEYS",
    out_base_expr: "(wg.y * num_workgroups.x + wg.x) * hd",
    gate_base_expr: Some("wg.y * p.f + wg.x * 2u * hd + hd"),
    active_mask_expr: Some("p.g"),
    has_p1_and_gt256: false,
    check_wc_pos: true,
  });
  assemble(
    &[],
    &[
      PARAMS,
      QWEN35_BODY,
      HALF,
      ACTIVATIONS,
      ROPE,
      &lp,
      &gs,
      &t64,
      &r256,
      &dot_k,
      &v_acc,
      emit_combine_decls(true),
      &cb,
      &cb_b,
    ],
  )
}

pub(in crate::gpu) fn gemma4_source(reduction: Reduction) -> String {
  let m = emit_reduce("g4_max", 64, "g4_red", ReduceOp::Max, reduction);
  let s = emit_reduce("g4_sum", 64, "g4_red", ReduceOp::Sum, reduction);
  assemble(&[], &[PARAMS, GEMMA4_BODY, ACTIVATIONS, ROPE, &m, &s])
}

pub(in crate::gpu) fn qwen3_batch_source(reduction: Reduction) -> String {
  let s64 = emit_reduce("sum64", 64, "red", ReduceOp::Sum, reduction);
  let m32 = emit_max32(reduction);
  let r256 = emit_reduce("reduce256", 256, "red", ReduceOp::Dynamic, reduction);
  let r256p = emit_reduce256_pair(reduction);
  let r128 = emit_reduce("reduce128", 128, "red", ReduceOp::Dynamic, reduction);
  let lp = emit_lane_phys(16);
  let dot_k = emit_kv_dot_k("kv_dot_k", "q0", "at_kv", true);
  let v_acc = emit_kv_v_acc("kv_v_acc", "s0", "at_kv");
  let cb = emit_combine(&CombineSpec {
    entry: "combine_b",
    wg: 128,
    reduce_fn: "reduce128",
    hd_expr: "p.b",
    parts_expr: "(p.a + max(p.h >> 16u, 1u) * KEYS - 1u) / (max(p.h >> 16u, 1u) * KEYS)",
    out_base_expr: "head * hd",
    gate_base_expr: None,
    active_mask_expr: None,
    has_p1_and_gt256: false,
    check_wc_pos: true,
  });
  assemble(
    &[],
    &[
      PARAMS,
      QWEN3_BATCH_BODY,
      HALF,
      ROPE,
      &lp,
      &s64,
      &m32,
      &r256,
      &r256p,
      &r128,
      &dot_k,
      &v_acc,
      emit_combine_decls(false),
      &cb,
    ],
  )
}
