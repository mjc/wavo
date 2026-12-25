// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! GEMM and Metal kernel shader assembly (portable, cooperative-matrix, F16, and compact 16 KiB
//! LDS variants).

use super::emit::{PortableGroupSum, ReduceOp, emit_gemm_params, emit_group_sum, emit_reduce};
use super::gemv_b8::{B8Kind, emit_gemv_b8};
use super::{
  ACTIVATIONS, F16_GEMM_COMMON, FAST_STAGE_F16, FAST_STAGE_PACKED, FastStage, GEMM_EPILOGUE, HALF,
  HALF_PACK4, METAL_COMMON, Reduction, STAGING_F16, STAGING_F32, WEIGHTS, WtStaging, assemble,
};

pub(super) const GEMM_BODY: &str = include_str!("../gemm.wgsl");
const GEMM_CPU: &str = include_str!("../gemm_cpu.wgsl");
pub(super) const GEMM_FAST_BODY: &str = include_str!("../gemm_fast.wgsl");
const GEMM_F16_BODY: &str = include_str!("../gemm_f16.wgsl");
const GEMM_F16_16K_BODY: &str = include_str!("../gemm_f16_16k.wgsl");
const GEMM_F16_16K_EXACT_BODY: &str = include_str!("../gemm_f16_16k_exact.wgsl");
const COMPACT_RESET: &str = "\
@group(0) @binding(0) var<storage, read_write> ind: array<u32>;
@compute @workgroup_size(1) fn reset_ovf() {
  if (ind[2] != 0u) { ind[0] = 0u; ind[1] = 0u; ind[2] = 0u; }
}
";
const GEMM_TENSOR_BODY: &str = include_str!("../gemm_tensor.metal");
const GEMM_SIMD_BODY: &str = include_str!("../gemm_simd.metal");

const METAL_TENSOR_PRELUDE: &str = concat!(
  "#include <metal_stdlib>\n",
  "#include <metal_tensor>\n",
  "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n",
  "using namespace metal;\n",
  "using namespace mpp::tensor_ops;\n",
);

const METAL_SIMD_PRELUDE: &str = concat!("#include <metal_stdlib>\n", "using namespace metal;\n");

pub(in crate::gpu) fn gemm_source(
  staging: WtStaging,
  reduction: Reduction,
  cpu_tile: bool,
) -> String {
  let st = match staging {
    WtStaging::F16 => STAGING_F16,
    WtStaging::F32 => STAGING_F32,
  };
  let pack4 = match staging {
    WtStaging::F16 => HALF_PACK4,
    WtStaging::F32 => "",
  };
  let red = format!(
    "{}\n{}",
    emit_group_sum(PortableGroupSum::PerGroup, reduction),
    emit_reduce("sum64", 64, "red", ReduceOp::Sum, reduction),
  );
  let gemv_b8 =
    [emit_gemv_b8(B8Kind::Plain), emit_gemv_b8(B8Kind::Rms), emit_gemv_b8(B8Kind::RmsSwiGlu)];
  if cpu_tile {
    assemble(
      &[],
      &[
        emit_gemm_params(true),
        GEMM_BODY,
        GEMM_EPILOGUE,
        WEIGHTS,
        ACTIVATIONS,
        HALF,
        pack4,
        st,
        &red,
        &gemv_b8[0],
        &gemv_b8[1],
        &gemv_b8[2],
        GEMM_CPU,
      ],
    )
  } else {
    assemble(
      &[],
      &[
        emit_gemm_params(true),
        GEMM_BODY,
        GEMM_EPILOGUE,
        WEIGHTS,
        ACTIVATIONS,
        HALF,
        pack4,
        st,
        &red,
        &gemv_b8[0],
        &gemv_b8[1],
        &gemv_b8[2],
      ],
    )
  }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum F16WeightKind {
  Q8,
  F16,
  F32,
}

impl F16WeightKind {
  const fn suffix(self) -> &'static str {
    match self {
      Self::Q8 => "q8",
      Self::F16 => "f16",
      Self::F32 => "f32",
    }
  }

  const fn exact_w_expr(self, compact: bool) -> &'static str {
    match (self, compact) {
      (Self::Q8, _) => "half4(q8_dequant_at(col, q))",
      (Self::F16, false) => "vec4<f32>(wf16[w_off + q])",
      (Self::F16, true) => "unpack4(wf16_u2[w_off + q])",
      (Self::F32, _) => "half4(wf32[w_off + q])",
    }
  }
}

fn emit_f16_exact_fns(kind: F16WeightKind) -> String {
  let s = kind.suffix();
  let w_off = if kind == F16WeightKind::Q8 { "" } else { "      let w_off = col * k4;\n" };
  let w_expr = kind.exact_w_expr(false);
  format!(
    "fn exact_row_{s}(row: u32, n0: u32, tx: u32) -> vec4<f32> {{\n\
  if (row >= p.m) {{\n\
    return vec4<f32>(0.0);\n\
  }}\n\
  let k4 = p.k >> 2u;\n\
  let a_off = row * k4;\n\
  var out = vec4<f32>(0.0);\n\
  for (var ci = 0u; ci < 4u; ci++) {{\n\
    let col = n0 + tx + ci * 16u;\n\
    if (col < p.n) {{\n\
{w_off}      var sum = 0.0;\n\
      for (var q = 0u; q < k4; q++) {{\n\
        sum += dot(half4(a4[a_off + q]), {w_expr});\n\
      }}\n\
      out[ci] = sum;\n\
    }}\n\
  }}\n\
  return out;\n\
}}\n\
\n\
fn exact_acc_{s}(m0: u32, n0: u32, tx: u32, ty: u32) -> Acc {{\n\
  var acc: Acc;\n\
  acc.c0 = exact_row_{s}(m0 + ty, n0, tx);\n\
  acc.c1 = exact_row_{s}(m0 + ty + 16u, n0, tx);\n\
  if (ROWS == 64u) {{\n\
    acc.c2 = exact_row_{s}(m0 + ty + 32u, n0, tx);\n\
    acc.c3 = exact_row_{s}(m0 + ty + 48u, n0, tx);\n\
  }}\n\
  return acc;\n\
}}\n"
  )
}

fn emit_f16_dense_gemm(kind: F16WeightKind) -> String {
  let s = kind.suffix();
  let (w0, w1, nw0, nw1, sw0, sw1) = match kind {
    F16WeightKind::F16 => (
      "wf16[w_base]",
      "wf16[w_base + 1u]",
      "wf16[w_base + a_off]",
      "wf16[w_base + a_off + 1u]",
      "nw0",
      "nw1",
    ),
    F16WeightKind::F32 => (
      "vec4<f16>(wf32[w_base])",
      "vec4<f16>(wf32[w_base + 1u])",
      "wf32[w_base + a_off]",
      "wf32[w_base + a_off + 1u]",
      "vec4<f16>(nw0)",
      "vec4<f16>(nw1)",
    ),
    F16WeightKind::Q8 => unreachable!("Q8 uses gemm_q8"),
  };
  format!(
    "@compute @workgroup_size(256)\n\
fn gemm_w_{s}(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {{\n\
  let total_steps = p.k >> 5u;\n\
  if (total_steps == 0u) {{\n\
    return;\n\
  }}\n\
  let origin = tile_origin(wg);\n\
  let n0 = origin.x;\n\
  let m0 = origin.y;\n\
  let tx = lid % 16u;\n\
  let ty = lid / 16u;\n\
  let ar = lid / 8u;\n\
  let ak = lid % 8u;\n\
  let r = m0 + ar;\n\
  let a_row0 = r * (p.k >> 2u) + ak;\n\
  let a_row1 = (r + 32u) * (p.k >> 2u) + ak;\n\
  let col = lid / 4u;\n\
  let kw = lid % 4u;\n\
  let w_base = (n0 + col) * (p.k >> 2u) + (kw << 1u);\n\
  let at_row = ty << 3u;\n\
  stage_a(0u, ar, ak, load_a(r, a_row0, a_row1, 0u));\n\
  stage_w(0u, kw, col, {w0}, {w1});\n\
  workgroupBarrier();\n\
  var acc: Acc;\n\
  let last_step = total_steps - 1u;\n\
  for (var k_step = 0u; k_step < last_step; k_step++) {{\n\
    let cur = (k_step & 1u) << 9u;\n\
    let nxt = cur ^ 512u;\n\
    let a_off = (k_step + 1u) << 3u;\n\
    let nav = load_a(r, a_row0, a_row1, a_off);\n\
    let nw0 = {nw0};\n\
    let nw1 = {nw1};\n\
    acc = fma_tile(cur, at_row, tx, acc);\n\
    stage_a(nxt, ar, ak, nav);\n\
    stage_w(nxt, kw, col, {sw0}, {sw1});\n\
    workgroupBarrier();\n\
  }}\n\
  acc = fma_tile((last_step & 1u) << 9u, at_row, tx, acc);\n\
  if (acc_non_finite(acc)) {{\n\
    acc = exact_acc_{s}(m0, n0, tx, ty);\n\
  }}\n\
  store_tile(m0, n0, tx, ty, acc);\n\
}}\n"
  )
}

fn emit_compact_dense_gemm(kind: F16WeightKind) -> String {
  let s = kind.suffix();
  let stage_w = match kind {
    F16WeightKind::F16 => "vec4<f16>(unpack4(wf16_u2[w_off + nk]))",
    F16WeightKind::F32 => "vec4<f16>(wf32[w_off + nk])",
    F16WeightKind::Q8 => unreachable!("Q8 uses gemm_q8"),
  };
  format!(
    "@compute @workgroup_size(128)\n\
fn gemm_w_{s}(\n\
  @builtin(workgroup_id) wg: vec3<u32>,\n\
  @builtin(num_workgroups) nwg: vec3<u32>,\n\
  @builtin(local_invocation_index) lid: u32,\n\
) {{\n\
  let steps = p.k >> 3u;\n\
  if (steps == 0u) {{\n\
    let _unused = scales_u32[0];\n\
    return;\n\
  }}\n\
  if (lid == 0u) {{\n\
    atomicStore(&a_ovf, 0u);\n\
  }}\n\
  let tx = lid & 15u;\n\
  let ty = lid >> 4u;\n\
  let m0 = wg.y * 64u;\n\
  let n0 = wg.x * 64u;\n\
  let k4 = p.k >> 2u;\n\
  let ar = lid >> 1u;\n\
  let ak = lid & 1u;\n\
  let r = m0 + ar;\n\
  let a_off = r * k4 + ak;\n\
  let w_off = (n0 + ar) * k4 + ak;\n\
  var acc: Acc;\n\
  var max_bits = 0u;\n\
  for (var st = 0u; st < steps; st++) {{\n\
    let nk = st * 2u;\n\
    var av = vec4<f32>(0.0);\n\
    if (r < p.m) {{\n\
      av = a4[a_off + nk];\n\
    }}\n\
    max_bits = max_abs_bits(av, max_bits);\n\
    at[ar * 2u + ak] = vec4<f16>(av);\n\
    wt[ak * 64u + ar] = {stage_w};\n\
    workgroupBarrier();\n\
    acc = mac_k8(tx, ty, acc);\n\
    workgroupBarrier();\n\
  }}\n\
  if (mark_ovf(wg, nwg, lid, max_bits)) {{\n\
    return;\n\
  }}\n\
  store_tile(m0, n0 + tx * 4u, ty, acc);\n\
}}\n"
  )
}

fn emit_compact_exact(kind: F16WeightKind) -> String {
  let s = kind.suffix();
  let k_guard = if kind == F16WeightKind::Q8 {
    ""
  } else {
    "  if (p.k == 0u) {\n    let _unused = scales_u32[0];\n    return;\n  }\n"
  };
  let w_off = if kind == F16WeightKind::Q8 { "" } else { "        let w_off = col * k4;\n" };
  let w_expr = kind.exact_w_expr(true);
  format!(
    "@compute @workgroup_size(128)\n\
fn exact_{s}(\n\
  @builtin(workgroup_id) wg: vec3<u32>,\n\
  @builtin(num_workgroups) nwg: vec3<u32>,\n\
  @builtin(local_invocation_index) lid: u32,\n\
) {{\n\
{k_guard}  if (!claim_wg(wg, nwg, lid)) {{\n\
    return;\n\
  }}\n\
  let tx = lid & 15u;\n\
  let ty = lid >> 4u;\n\
  let m0 = wg.y * 64u;\n\
  let col0 = wg.x * 64u + tx * 4u;\n\
  let k4 = p.k >> 2u;\n\
  for (var ri = 0u; ri < 8u; ri++) {{\n\
    let row = m0 + ty + ri * 8u;\n\
    if (row >= p.m) {{\n\
      continue;\n\
    }}\n\
    let row_off = row * (p.n + p.dual);\n\
    let a_off = row * k4;\n\
    for (var ci = 0u; ci < 4u; ci++) {{\n\
      let col = col0 + ci;\n\
      if (col < p.n) {{\n\
{w_off}        var sum = 0.0;\n\
        for (var q = 0u; q < k4; q++) {{\n\
          sum += dot(half4(a4[a_off + q]), {w_expr});\n\
        }}\n\
        epilogue(row_off, col, sum);\n\
      }}\n\
    }}\n\
  }}\n\
}}\n"
  )
}

pub(in crate::gpu) fn gemm_f16_source() -> String {
  let exact = [F16WeightKind::Q8, F16WeightKind::F16, F16WeightKind::F32].map(emit_f16_exact_fns);
  let dense = [F16WeightKind::F16, F16WeightKind::F32].map(emit_f16_dense_gemm);
  assemble(
    &["enable f16;"],
    &[
      emit_gemm_params(false),
      F16_GEMM_COMMON,
      GEMM_EPILOGUE,
      GEMM_F16_BODY,
      HALF,
      ACTIVATIONS,
      &exact[0],
      &exact[1],
      &exact[2],
      &dense[0],
      &dense[1],
    ],
  )
}

pub(in crate::gpu) fn gemm_f16_compact_source() -> String {
  let dense = [F16WeightKind::F16, F16WeightKind::F32].map(emit_compact_dense_gemm);
  assemble(
    &["enable f16;"],
    &[
      emit_gemm_params(false),
      F16_GEMM_COMMON,
      GEMM_EPILOGUE,
      GEMM_F16_16K_BODY,
      HALF_PACK4,
      ACTIVATIONS,
      &dense[0],
      &dense[1],
    ],
  )
}

pub(in crate::gpu) fn gemm_f16_compact_exact_source() -> String {
  let exact = [F16WeightKind::Q8, F16WeightKind::F16, F16WeightKind::F32].map(emit_compact_exact);
  assemble(
    &[],
    &[
      emit_gemm_params(false),
      F16_GEMM_COMMON,
      GEMM_EPILOGUE,
      GEMM_F16_16K_EXACT_BODY,
      HALF,
      HALF_PACK4,
      ACTIVATIONS,
      &exact[0],
      &exact[1],
      &exact[2],
    ],
  )
}

pub(in crate::gpu) const fn compact_reset_source() -> &'static str {
  COMPACT_RESET
}

pub(in crate::gpu) fn gemm_fast_source(prelude: &str, stage: FastStage) -> String {
  let entry = match stage {
    FastStage::Packed => FAST_STAGE_PACKED,
    FastStage::F16 => FAST_STAGE_F16,
  };
  assemble(
    &[prelude],
    &[emit_gemm_params(true), GEMM_FAST_BODY, GEMM_EPILOGUE, WEIGHTS, ACTIVATIONS, entry],
  )
}

pub(in crate::gpu) fn gemm_tensor_source(weights: &[crate::gpu::GemmWeight]) -> String {
  use std::fmt::Write as _;
  let mut inst = String::new();
  for &w in weights {
    let _ = writeln!(
      inst,
      "template [[host_name(\"{}\")]] kernel void gemm<{}>(constant Params &, device half *, device const float *, device float *, device const char *, device const half *, uint3, ushort);",
      w.tensor_entry(),
      w as u8,
    );
  }
  assemble(&[METAL_TENSOR_PRELUDE], &[METAL_COMMON, GEMM_TENSOR_BODY, &inst])
}

pub(in crate::gpu) fn gemm_simd_source() -> String {
  assemble(&[METAL_SIMD_PRELUDE], &[METAL_COMMON, GEMM_SIMD_BODY])
}
