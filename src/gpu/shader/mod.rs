// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Composable WGSL shader assembly.
//!
//! Replaces `swap_fns` and literal `.replace(...)` patches with explicit, typed fragment lists
//! so shared weight readers, activations, staging layouts, and portable/subgroup reductions have
//! one source of truth each.

/// Reduction strategy selected from adapter subgroup capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Reduction {
  Portable,
  Subgroup,
}

/// Workgroup `W` tile staging precision for `gemm.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WtStaging {
  /// Two binary16 pairs per `vec4` (saves LDS, matches ggml-metal rounding).
  F16,
  /// Full `vec4<f32>` staging for weights outside binary16's finite range.
  F32,
}

/// Weight-staging entry point for `gemm_fast.wgsl`.
///
/// Naga forbids one entry point from statically referencing both `@binding(3)` views (`w` and
/// `wf16`), so each module selects one tiny shim calling `stage_w_tile` or `stage_wf16_tile`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FastStage {
  Packed,
  F16,
}

const WEIGHTS: &str = include_str!("../wgsl/weights.wgsl");
const ACTIVATIONS: &str = include_str!("../wgsl/activations.wgsl");
const HALF: &str = include_str!("../wgsl/half.wgsl");
const HALF_PACK4: &str = include_str!("../wgsl/half_pack4.wgsl");
const PARAMS: &str = include_str!("../wgsl/params.wgsl");
const ROPE: &str = include_str!("../wgsl/rope.wgsl");
const LANE_REDUCE8: &str = include_str!("../wgsl/lane_reduce8.wgsl");
const FLASH_SG_TILE: &str = include_str!("../wgsl/flash_sg_tile.wgsl");
const F16_GEMM_COMMON: &str = include_str!("../wgsl/f16_gemm_common.wgsl");
const GEMM_EPILOGUE: &str = include_str!("../wgsl/gemm_epilogue.wgsl");
const OPS_NORM_CONV: &str = include_str!("../wgsl/ops_norm_conv.wgsl");
const STAGING_F16: &str = include_str!("../wgsl/staging_f16.wgsl");
const STAGING_F32: &str = include_str!("../wgsl/staging_f32.wgsl");
const FAST_STAGE_PACKED: &str = include_str!("../wgsl/fast_stage_packed.wgsl");
const FAST_STAGE_F16: &str = include_str!("../wgsl/fast_stage_f16.wgsl");
const METAL_COMMON: &str = include_str!("../gemm_common.metal");

const ATTENTION_BODY: &str = include_str!("../attention.wgsl");
const ATTENTION_FAST_BODY: &str = include_str!("../attention_fast.wgsl");
const FLASH_COOP8_BODY: &str = include_str!("../flash.wgsl");
const FLASH_F16_BODY: &str = include_str!("../flash_f16.wgsl");
const FLASH_SG_BODY: &str = include_str!("../flash_sg.wgsl");
const FLASH_CAUSAL_BODY: &str = include_str!("../flash_causal.wgsl");
const RELATIVE_F16_BODY: &str = include_str!("../relative_f16.wgsl");
const RELATIVE_16K_BODY: &str = include_str!("../relative_16k.wgsl");
const SPATIAL_BODY: &str = include_str!("../spatial.wgsl");
const GEMM_BODY: &str = include_str!("../gemm.wgsl");
const GEMM_CPU: &str = include_str!("../gemm_cpu.wgsl");
const GEMM_FAST_BODY: &str = include_str!("../gemm_fast.wgsl");
const GEMM_F16_BODY: &str = include_str!("../gemm_f16.wgsl");
const GEMM_F16_16K_BODY: &str = include_str!("../gemm_f16_16k.wgsl");
const GEMM_F16_16K_EXACT_BODY: &str = include_str!("../gemm_f16_16k_exact.wgsl");
const COMPACT_RESET: &str = "\
@group(0) @binding(0) var<storage, read_write> ind: array<u32>;
@compute @workgroup_size(1) fn reset_ovf() {
  if (ind[2] != 0u) { ind[0] = 0u; ind[1] = 0u; ind[2] = 0u; }
}
";
const DECODE_BODY: &str = include_str!("../decode.wgsl");
const OPS_BODY: &str = include_str!("../ops.wgsl");
const OPS_FAST_BODY: &str = include_str!("../ops_fast.wgsl");
const ZAP_BODY: &str = include_str!("../zap.wgsl");
const COHERE_BODY: &str = include_str!("../cohere.wgsl");
const GEMMA3_BODY: &str = include_str!("../gemma3.wgsl");
const GEMMA4_BODY: &str = include_str!("../gemma4.wgsl");
const TIGER_BODY: &str = include_str!("../tiger.wgsl");
const QWEN35_BODY: &str = include_str!("../qwen35.wgsl");
const QWEN3_BATCH_BODY: &str = include_str!("../qwen3_batch.wgsl");
const GEMM_TENSOR_BODY: &str = include_str!("../gemm_tensor.metal");
const GEMM_SIMD_BODY: &str = include_str!("../gemm_simd.metal");

const COOP8_F32_PRELUDE: &str = concat!(
  "enable wgpu_cooperative_matrix;\n",
  "alias AM = coop_mat8x8<f32, A>;\n",
  "alias BM = coop_mat8x8<f32, B>;\n",
  "alias CM = coop_mat8x8<f32, C>;\n",
);

const METAL_TENSOR_PRELUDE: &str = concat!(
  "#include <metal_stdlib>\n",
  "#include <metal_tensor>\n",
  "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n",
  "using namespace metal;\n",
  "using namespace mpp::tensor_ops;\n",
);

const METAL_SIMD_PRELUDE: &str = concat!("#include <metal_stdlib>\n", "using namespace metal;\n");

const STORE_FP: &str = "\
fn store_fp(lx: u32, ly: u32, e0: vec4<f32>, e1: vec4<f32>) {
  fp[4u * lx * 16u + ly] = vec2(e0.x, e1.x);
  fp[(4u * lx + 1u) * 16u + ly] = vec2(e0.y, e1.y);
  fp[(4u * lx + 2u) * 16u + ly] = vec2(e0.z, e1.z);
  fp[(4u * lx + 3u) * 16u + ly] = vec2(e0.w, e1.w);
}";

const PV_OUT_STRUCT: &str = "\
struct PvOut {
  a0: vec4<f32>,
  b0: vec4<f32>,
  a1: vec4<f32>,
  b1: vec4<f32>,
}";

const fn emit_gemm_params(full: bool) -> &'static str {
  if full {
    "\
struct Params {
  m: u32,
  // Output columns per row of c (before the dual ones); embed: c's first output.
  n: u32,
  k: u32,
  // With v = a·Wᵀ + bias, c = v, 1: SiLU(v), 2: ReLU(v), 3: c + alpha·v, 4: GELU(v), 5: c + GELU(v),
  // 6: tanh(v), 7: SwishR(v), 8: SwishL(v) (GigaAM Zapformer).
  mode: u32,
  alpha: f32,
  // Rows of c are n + dual wide: outputs j < dual are written again at n + j with bias[n + j].
  dual: u32,
  // gemv: c's first output; embed: the first float of the position's row in `a`.
  offset: u32,
  // Q4 and Q5 conv rows shorter than `k`: the file's blocks use this stride, and columns from
  // here to `k` are zero. 0 means the stored row is already `k` wide.
  src_k: u32,
}

var<immediate> p: Params;"
  } else {
    "\
struct Params {
  m: u32,
  n: u32,
  k: u32,
  mode: u32,
  alpha: f32,
  dual: u32,
}

var<immediate> p: Params;"
  }
}

const fn emit_attn_params(with_relative: bool) -> &'static str {
  if with_relative {
    "\
struct Params {
  t: u32,
  ch: u32,
  head_dim: u32,
  scale: f32,
  stride: u32,
  // v [t][..] rows: their stride and the offset of v in them.
  v_stride: u32,
  v_offset: u32,
  relative: u32,
}

var<immediate> p: Params;"
  } else {
    "\
struct Params {
  t: u32,
  ch: u32,
  head_dim: u32,
  scale: f32,
  stride: u32,
  v_stride: u32,
  v_offset: u32,
}

var<immediate> p: Params;"
  }
}

const fn emit_ops_params(full: bool) -> &'static str {
  if full {
    "\
// One immediate struct for all kernels: naga sizes a module's immediates from its first one.
struct Params {
  t: u32,
  ch: u32,
  head_dim: u32,
  scale: f32,
  // conv_glu: the depthwise kernel size, and 1 for LayerNorm or 0 for the affine x·g + b.
  kernel: u32,
  layer_norm: u32,
  // im2col: the conv's stride and padding (and `kernel`).
  stride: u32,
  pad: u32,
}

var<immediate> p: Params;"
  } else {
    "\
struct Params {
  t: u32,
  ch: u32,
  head_dim: u32,
  scale: f32,
  // conv_glu: the depthwise kernel size, and 1 for LayerNorm or 0 for the affine x·g + b.
  kernel: u32,
  layer_norm: u32,
}

var<immediate> p: Params;"
  }
}

fn emit_pv_acc(name: &str, v_buf: &str, f16_packed: bool, fixed_keys: Option<u32>) -> String {
  let (sig, limit) = match fixed_keys {
    Some(n) => (format!("fn {name}(lx: u32, ly: u32) -> PvOut"), format!("{n}u")),
    None => (format!("fn {name}(n_keys: u32, lx: u32, ly: u32) -> PvOut"), "n_keys".to_string()),
  };
  let load = |idx: &str| {
    if f16_packed { format!("unpack4({v_buf}[{idx}])") } else { format!("{v_buf}[{idx}]") }
  };
  format!(
    "{sig} {{\n\
  var a0 = vec4(0.0);\n\
  var b0 = vec4(0.0);\n\
  var a1 = vec4(0.0);\n\
  var b1 = vec4(0.0);\n\
  for (var j = 0u; j < {limit}; j++) {{\n\
    let pj = fp[j * 16u + ly];\n\
    let va = {};\n\
    let vb = {};\n\
    a0 += pj.x * va;\n\
    b0 += pj.x * vb;\n\
    a1 += pj.y * va;\n\
    b1 += pj.y * vb;\n\
  }}\n\
  return PvOut(a0, b0, a1, b1);\n\
}}\n",
    load("j * 16u + lx"),
    load("j * 16u + 8u + lx"),
  )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReduceOp {
  Sum,
  Max,
  Dynamic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PortableGroupSum {
  /// Independent 32-lane groups inside a wider workgroup (`gemm.wgsl`).
  PerGroup,
  /// Single 32-thread workgroup (`qwen35.wgsl`).
  WholeGroup,
}

fn emit_reduce(name: &str, wg: u32, buf: &str, op: ReduceOp, red: Reduction) -> String {
  use std::fmt::Write as _;
  let sig = match op {
    ReduceOp::Dynamic => format!("fn {name}(v: f32, lid: u32, is_max: bool) -> f32"),
    ReduceOp::Sum | ReduceOp::Max => format!("fn {name}(v: f32, lid: u32) -> f32"),
  };
  let mut out = String::with_capacity(512);
  let _ = writeln!(out, "{sig} {{");
  match red {
    Reduction::Portable => {
      let _ = writeln!(out, "  {buf}[lid] = v;\n  workgroupBarrier();");
      let _ = writeln!(out, "  for (var s = {}u; s > 0u; s >>= 1u) {{", wg / 2);
      let _ = writeln!(out, "    if (lid < s) {{");
      match op {
        ReduceOp::Sum => {
          let _ = writeln!(out, "      {buf}[lid] += {buf}[lid + s];");
        }
        ReduceOp::Max => {
          let _ = writeln!(out, "      {buf}[lid] = max({buf}[lid], {buf}[lid + s]);");
        }
        ReduceOp::Dynamic => {
          let _ = writeln!(
            out,
            "      if (is_max) {{ {buf}[lid] = max({buf}[lid], {buf}[lid + s]); }} else {{ {buf}[lid] += {buf}[lid + s]; }}"
          );
        }
      }
      let _ = writeln!(out, "    }}\n    workgroupBarrier();\n  }}");
      let _ = writeln!(out, "  let r = {buf}[0];\n  workgroupBarrier();\n  return r;\n}}");
    }
    Reduction::Subgroup => {
      let _ = writeln!(out, "  let width = subgroupAdd(1u);");
      match op {
        ReduceOp::Sum => {
          let _ = writeln!(out, "  let r = subgroupAdd(v);");
        }
        ReduceOp::Max => {
          let _ = writeln!(out, "  let r = subgroupMax(v);");
        }
        ReduceOp::Dynamic => {
          let _ = writeln!(out, "  let r = select(subgroupAdd(v), subgroupMax(v), is_max);");
        }
      }
      let _ =
        writeln!(out, "  if (width >= {wg}u) {{\n    workgroupBarrier();\n    return r;\n  }}");
      let _ = writeln!(out, "  let count = {wg}u / width;");
      if wg > 64 {
        let _ = writeln!(
          out,
          "  let sl = lid % width;\n  if (sl == 0u) {{ {buf}[lid / width] = r; }}\n  workgroupBarrier();"
        );
        match op {
          ReduceOp::Sum => {
            let _ = writeln!(
              out,
              "  var t = 0.0;\n  if (count <= width) {{\n    t = subgroupAdd(select(0.0, {buf}[select(0u, sl, sl < count)], sl < count));\n  }} else {{\n    for (var i = 0u; i < count; i++) {{ t += {buf}[i]; }}\n  }}"
            );
          }
          ReduceOp::Max => {
            let _ = writeln!(
              out,
              "  var t: f32;\n  if (count <= width) {{\n    t = subgroupMax(select(-3.0e38, {buf}[select(0u, sl, sl < count)], sl < count));\n  }} else {{\n    t = {buf}[0];\n    for (var i = 1u; i < count; i++) {{ t = max(t, {buf}[i]); }}\n  }}"
            );
          }
          ReduceOp::Dynamic => {
            let _ = writeln!(
              out,
              "  var t: f32;\n  if (count <= width) {{\n    let p = {buf}[select(0u, sl, sl < count)];\n    let pad = select(0.0, -3.0e38, is_max);\n    let masked = select(pad, p, sl < count);\n    t = select(subgroupAdd(masked), subgroupMax(masked), is_max);\n  }} else {{\n    t = {buf}[0];\n    for (var i = 1u; i < count; i++) {{\n      if (is_max) {{ t = max(t, {buf}[i]); }} else {{ t += {buf}[i]; }}\n    }}\n  }}"
            );
          }
        }
      } else {
        let _ = writeln!(
          out,
          "  if (lid % width == 0u) {{ {buf}[lid / width] = r; }}\n  workgroupBarrier();"
        );
        match op {
          ReduceOp::Sum => {
            let _ = writeln!(
              out,
              "  var t = 0.0;\n  for (var i = 0u; i < count; i++) {{ t += {buf}[i]; }}"
            );
          }
          ReduceOp::Max => {
            let _ = writeln!(
              out,
              "  var t = {buf}[0];\n  for (var i = 1u; i < count; i++) {{ t = max(t, {buf}[i]); }}"
            );
          }
          ReduceOp::Dynamic => {
            let _ = writeln!(
              out,
              "  var t = {buf}[0];\n  for (var i = 1u; i < count; i++) {{\n    if (is_max) {{ t = max(t, {buf}[i]); }} else {{ t += {buf}[i]; }}\n  }}"
            );
          }
        }
      }
      let _ = writeln!(out, "  workgroupBarrier();\n  return t;\n}}");
    }
  }
  out
}

/// The 32-lane `red[]` reduction of `group_sum`, for portable adapters and narrow subgroups.
fn group_sum_portable(mode: PortableGroupSum) -> &'static str {
  match mode {
    PortableGroupSum::PerGroup => {
      "  let lane = lid % 32u;
  red[lid] = s;
  workgroupBarrier();
  for (var h = 16u; h > 0u; h >>= 1u) {
    if (lane < h) { red[lid] += red[lid + h]; }
    workgroupBarrier();
  }
  let r = red[lid - lane];
  workgroupBarrier();
  return r;"
    }
    PortableGroupSum::WholeGroup => {
      "  red[lid] = s;
  workgroupBarrier();
  for (var h = 16u; h > 0u; h >>= 1u) {
    if (lid < h) { red[lid] += red[lid + h]; }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;"
    }
  }
}

fn emit_group_sum(mode: PortableGroupSum, red: Reduction) -> String {
  match red {
    Reduction::Subgroup => format!(
      "fn group_sum(s: f32, lid: u32) -> f32 {{
  let width = subgroupAdd(1u);
  if (width == 32u) {{ return subgroupAdd(s); }}
  if (width >= 64u) {{
    var t = s + subgroupShuffleXor(s, 16u);
    t += subgroupShuffleXor(t, 8u);
    t += subgroupShuffleXor(t, 4u);
    t += subgroupShuffleXor(t, 2u);
    return t + subgroupShuffleXor(t, 1u);
  }}
{}
}}\n",
      group_sum_portable(mode)
    ),
    Reduction::Portable => {
      format!("fn group_sum(s: f32, lid: u32) -> f32 {{\n{}\n}}\n", group_sum_portable(mode))
    }
  }
}

fn emit_max32(red: Reduction) -> String {
  let portable = "  red[lid] = v;
  workgroupBarrier();
  let half_off = lid & 32u;
  let sub = lid & 31u;
  for (var s = 16u; s > 0u; s >>= 1u) {
    if (sub < s) {
      red[half_off + sub] = max(red[half_off + sub], red[half_off + sub + s]);
    }
    workgroupBarrier();
  }
  let r = red[half_off];
  workgroupBarrier();
  return r;";
  match red {
    Reduction::Portable => format!("fn max32(v: f32, lid: u32) -> f32 {{\n{portable}\n}}\n"),
    Reduction::Subgroup => format!(
      "fn max32(v: f32, lid: u32) -> f32 {{
  let width = subgroupAdd(1u);
  if (width == 32u) {{ return subgroupMax(v); }}
  if (width >= 64u) {{
    var t = max(v, subgroupShuffleXor(v, 16u));
    t = max(t, subgroupShuffleXor(t, 8u));
    t = max(t, subgroupShuffleXor(t, 4u));
    t = max(t, subgroupShuffleXor(t, 2u));
    return max(t, subgroupShuffleXor(t, 1u));
  }}
{portable}
}}\n"
    ),
  }
}

fn emit_reduce256_pair(red: Reduction) -> String {
  match red {
    Reduction::Portable => "fn reduce256_pair(v0: f32, v1: f32, lid: u32, is_max: bool) -> vec2<f32> {
  red[lid] = v0;
  red2[lid] = v1;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h >>= 1u) {
    if (lid < h) {
      if (is_max) {
        red[lid] = max(red[lid], red[lid + h]);
        red2[lid] = max(red2[lid], red2[lid + h]);
      } else {
        red[lid] += red[lid + h];
        red2[lid] += red2[lid + h];
      }
    }
    workgroupBarrier();
  }
  let r = vec2(red[0], red2[0]);
  workgroupBarrier();
  return r;
}\n"
    .to_string(),
    Reduction::Subgroup => "fn reduce256_pair(v0: f32, v1: f32, lid: u32, is_max: bool) -> vec2<f32> {
  let width = subgroupAdd(1u);
  let r0 = select(subgroupAdd(v0), subgroupMax(v0), is_max);
  let r1 = select(subgroupAdd(v1), subgroupMax(v1), is_max);
  if (width >= 256u) {
    workgroupBarrier();
    return vec2(r0, r1);
  }
  let count = 256u / width;
  let sl = lid % width;
  if (sl == 0u) { red[lid / width] = r0; red2[lid / width] = r1; }
  workgroupBarrier();
  var t0: f32;
  var t1: f32;
  if (count <= width) {
    let p0 = red[select(0u, sl, sl < count)];
    let p1 = red2[select(0u, sl, sl < count)];
    let pad = select(0.0, -3.0e38, is_max);
    let m0 = select(pad, p0, sl < count);
    let m1 = select(pad, p1, sl < count);
    t0 = select(subgroupAdd(m0), subgroupMax(m0), is_max);
    t1 = select(subgroupAdd(m1), subgroupMax(m1), is_max);
  } else {
    t0 = red[0];
    t1 = red2[0];
    for (var i = 1u; i < count; i++) {
      if (is_max) { t0 = max(t0, red[i]); t1 = max(t1, red2[i]); } else { t0 += red[i]; t1 += red2[i]; }
    }
  }
  workgroupBarrier();
  return vec2(t0, t1);
}\n"
    .to_string(),
  }
}

/// Joins WGSL fragments in order with blank-line separators; any `enable` directives live in
/// `prelude` so they always precede module declarations.
fn assemble(prelude: &[&str], parts: &[&str]) -> String {
  let cap = prelude.iter().chain(parts.iter()).map(|s| s.len() + 1).sum();
  let mut out = String::with_capacity(cap);
  for p in prelude.iter().chain(parts.iter()) {
    out.push_str(p);
    if !p.ends_with('\n') {
      out.push('\n');
    }
    out.push('\n');
  }
  out
}

pub(super) fn gemm_source(staging: WtStaging, reduction: Reduction, cpu_tile: bool) -> String {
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

pub(super) fn gemm_f16_source() -> String {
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

pub(super) fn gemm_f16_compact_source() -> String {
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

pub(super) fn gemm_f16_compact_exact_source() -> String {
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

pub(super) const fn compact_reset_source() -> &'static str {
  COMPACT_RESET
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum B8Kind {
  Plain,
  Rms,
  RmsSwiGlu,
}

/// Generates one of the 8-row unrolled `gemv_b8*` kernels from a single template so LDS staging,
/// `load_w8` unpacking, and lane-0..7 reduction stay in lockstep across all three entry points.
fn emit_gemv_b8(kind: B8Kind) -> String {
  use std::fmt::Write as _;

  let rms = kind != B8Kind::Plain;
  let swiglu = kind == B8Kind::RmsSwiGlu;
  let name = match kind {
    B8Kind::Plain => "gemv_b8",
    B8Kind::Rms => "gemv_b8_rms",
    B8Kind::RmsSwiGlu => "gemv_b8_rms_swiglu",
  };
  let (acc0, acc1) = if swiglu { ("u", "g") } else { ("s0_", "s1_") };
  let (w0a, w0b, w1a, w1b) =
    if swiglu { ("wua", "wub", "wga", "wgb") } else { ("w0a", "w0b", "w1a", "w1b") };
  let (row_a, row_b) = if swiglu { ("up_row", "gate_row") } else { ("r0w", "r1w") };
  let (base_a, base_b) = if swiglu { ("up_w2", "gate_w2") } else { ("r0_w2", "r1_w2") };
  let mut out = String::with_capacity(4096);

  let _ = writeln!(
    out,
    "@compute @workgroup_size(128)\n\
fn {name}(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {{\n\
  let lane = lid % 32u;\n\
  let grp = lid / 32u;"
  );
  if swiglu {
    let _ = writeln!(
      out,
      "  let pair = (wg.y * 65535u + wg.x) * 4u + grp;\n\
  let valid = pair < p.n;\n\
  let pw = min(pair, p.n - 1u);\n\
  let up_row = 2u * pw;\n\
  let gate_row = up_row + 1u;"
    );
  } else {
    let _ = writeln!(
      out,
      "  let row0 = (wg.y * 65535u + wg.x) * 8u + grp * 2u;\n\
  let row1 = row0 + 1u;\n\
  let valid0 = row0 < p.n;\n\
  let valid1 = row1 < p.n;\n\
  let r0w = min(row0, p.n - 1u);\n\
  let r1w = min(row1, p.n - 1u);"
    );
  }
  let _ = writeln!(
    out,
    "  let m = min(p.m, 8u);\n  let r0 = p.offset;\n  let a_stride = p.k / 4u;\n\
  // The high plane of `a_lds` starts after all `M_MAX` low rows.\n\
  let hi_off = 32u * M_MAX;"
  );
  if !swiglu {
    let _ = writeln!(out, "  let c_stride = p.n + p.dual;");
  }
  if rms {
    let _ = writeln!(out, "  var q0 = 0.0; var q1 = 0.0; var q2 = 0.0; var q3 = 0.0;");
  }
  for acc in [acc0, acc1] {
    let _ = write!(out, " ");
    for i in 0..8 {
      let _ = write!(out, " var {acc}{i} = 0.0;");
    }
    out.push('\n');
  }

  let emit_lds_loop = |out: &mut String, pad: &str, trailing_barrier: bool| {
    let _ = writeln!(
      out,
      "{pad}let nj = p.k / 8u;\n\
{pad}let {base_a} = {row_a} * nj;\n\
{pad}let {base_b} = {row_b} * nj;\n\
{pad}let l_row = lid >> 6u;\n\
{pad}let l_col = lid & 63u;\n\
{pad}let col_h = l_col >> 1u;\n\
{pad}let plane = (l_col & 1u) * hi_off;\n\
{pad}for (var base = 0u; base < nj; base += 32u) {{\n\
{pad}  let tile_q = 2u * base;\n\
{pad}  let load_ok = (tile_q + l_col) < a_stride;"
    );
    if rms {
      let _ = writeln!(
        out,
        "{pad}  var nw = vec4<f32>(0.0);\n\
{pad}  if (load_ok) {{ nw = norm_w4[tile_q + l_col]; }}"
      );
      for slot in 0..4usize {
        let base_r = slot * 2;
        let cond = if slot == 0 {
          "l_row < m && load_ok".to_string()
        } else {
          format!("M_MAX > {base_r}u && ({base_r}u + l_row) < m && load_ok")
        };
        let rr = if slot == 0 { "l_row".to_string() } else { format!("{base_r}u + l_row") };
        let _ = writeln!(
          out,
          "{pad}  if ({cond}) {{\n\
{pad}    let rr = {rr};\n\
{pad}    let xv = a4[(r0 + rr) * a_stride + tile_q + l_col];\n\
{pad}    q{slot} += dot(xv, xv);\n\
{pad}    a_lds[plane + rr * 32u + col_h] = xv * nw;\n\
{pad}  }}"
        );
      }
    } else {
      let _ = writeln!(
        out,
        "{pad}  for (var mr = 0u; mr < M_MAX; mr += 2u) {{\n\
{pad}    let rr = mr + l_row;\n\
{pad}    if (rr < m && load_ok) {{\n\
{pad}      let xv = a4[(r0 + rr) * a_stride + tile_q + l_col];\n\
{pad}      a_lds[plane + rr * 32u + col_h] = xv;\n\
{pad}    }}\n\
{pad}  }}"
      );
    }
    let _ = writeln!(
      out,
      "{pad}  workgroupBarrier();\n\
{pad}  let j = base + lane;\n\
{pad}  if (j < nj) {{\n\
{pad}    var {w0a}: vec4<f32>; var {w0b}: vec4<f32>;\n\
{pad}    var {w1a}: vec4<f32>; var {w1b}: vec4<f32>;\n\
{pad}    if (WTYPE == 2u) {{\n\
{pad}      let i0 = {base_a} + j;\n\
{pad}      let i1 = {base_b} + j;\n\
{pad}      let sc0 = scale(i0 >> 2u);\n\
{pad}      let sc1 = scale(i1 >> 2u);\n\
{pad}      let wp0 = w2[i0];\n\
{pad}      let wp1 = w2[i1];\n\
{pad}      {w0a} = vec4<f32>(unpack4xI8(wp0.x)) * sc0;\n\
{pad}      {w0b} = vec4<f32>(unpack4xI8(wp0.y)) * sc0;\n\
{pad}      {w1a} = vec4<f32>(unpack4xI8(wp1.x)) * sc1;\n\
{pad}      {w1b} = vec4<f32>(unpack4xI8(wp1.y)) * sc1;\n\
{pad}    }} else {{\n\
{pad}      let ww0 = load_w8({row_a}, j);\n\
{pad}      let ww1 = load_w8({row_b}, j);\n\
{pad}      {w0a} = ww0.a; {w0b} = ww0.b;\n\
{pad}      {w1a} = ww1.a; {w1b} = ww1.b;\n\
{pad}    }}\n\
{pad}    let va0 = a_lds[lane]; let vb0 = a_lds[hi_off + lane];\n\
{pad}    {acc0}0 += dot({w0a}, va0) + dot({w0b}, vb0);\n\
{pad}    {acc1}0 += dot({w1a}, va0) + dot({w1b}, vb0);"
    );
    for i in 1..8usize {
      let off = i * 32;
      let _ = writeln!(
        out,
        "{pad}    if (M_MAX > {i}u && m > {i}u) {{\n\
{pad}      let va = a_lds[{off}u + lane]; let vb = a_lds[hi_off + {off}u + lane];\n\
{pad}      {acc0}{i} += dot({w0a}, va) + dot({w0b}, vb);\n\
{pad}      {acc1}{i} += dot({w1a}, va) + dot({w1b}, vb);\n\
{pad}    }}"
      );
    }
    let _ = writeln!(out, "{pad}  }}");
    if trailing_barrier {
      let _ = writeln!(out, "{pad}  workgroupBarrier();");
    } else {
      let _ = writeln!(out, "{pad}  if (base + 32u < nj) {{ workgroupBarrier(); }}");
    }
    let _ = writeln!(out, "{pad}}}");
  };

  if kind == B8Kind::Plain {
    let _ = writeln!(out, "  if (WTYPE >= 2u) {{");
    emit_lds_loop(&mut out, "    ", false);
    let _ = writeln!(
      out,
      "  }} else {{\n\
    let nq = p.k / 4u;\n\
    for (var j = lane; j < nq; j += 32u) {{\n\
      let w0 = load_w4(r0w, j);\n\
      let w1 = load_w4(r1w, j);\n\
      let a0 = a4[r0 * a_stride + j];\n\
      s0_0 += dot(w0, a0); s1_0 += dot(w1, a0);"
    );
    for i in 1..8usize {
      let _ = writeln!(
        out,
        "      if (M_MAX > {i}u && m > {i}u) {{ let av = a4[(r0 + {i}u) * a_stride + j]; s0_{i} += dot(w0, av); s1_{i} += dot(w1, av); }}"
      );
    }
    let _ = writeln!(out, "    }}\n  }}");
  } else {
    // `q_red` holds the norm sums, so the last K step needs no trailing barrier before them.
    emit_lds_loop(&mut out, "  ", false);
  }

  if rms {
    let _ = writeln!(
      out,
      "  let gq0 = group_sum(q0, lid);\n\
  if (lane == 0u) {{ q_red[grp] = gq0; }}"
    );
    for slot in 1..4usize {
      let guard = slot * 2;
      let _ = writeln!(
        out,
        "  if (M_MAX > {guard}u) {{\n\
    let gq{slot} = group_sum(q{slot}, lid);\n\
    if (lane == 0u) {{ q_red[{slot}u * 4u + grp] = gq{slot}; }}\n\
  }}"
      );
    }
    let _ = writeln!(
      out,
      "  workgroupBarrier();\n\
  let inv_k = 1.0 / f32(p.k);\n\
  if (lid < M_MAX) {{\n\
    let ss = q_red[lid * 2u] + q_red[lid * 2u + 1u];\n\
    q_red[16u + lid] = inverseSqrt(ss * inv_k + p.alpha);\n\
  }}\n\
  workgroupBarrier();"
    );
  } else {
    let _ = writeln!(out, "  let bv0 = bias[r0w];\n  let bv1 = bias[r1w];");
  }

  for i in 0..8usize {
    let rr = if i == 0 { "r0".to_string() } else { format!("(r0 + {i}u)") };
    let iv_expr = format!("q_red[{}u]", 16 + i);
    let emit_store = |out: &mut String, pad: &str| match kind {
      B8Kind::Plain => {
        let _ = writeln!(
          out,
          "{pad}let t0 = group_sum(s0_{i}, lid); let t1 = group_sum(s1_{i}, lid);\n\
{pad}if (lane == 0u) {{\n\
{pad}  if (valid0) {{ store_one({rr} * c_stride + row0, t0 + bv0); }}\n\
{pad}  if (valid1) {{ store_one({rr} * c_stride + row1, t1 + bv1); }}\n\
{pad}}}"
        );
      }
      B8Kind::Rms => {
        let _ = writeln!(
          out,
          "{pad}let iv = {iv_expr};\n\
{pad}let t0 = group_sum(s0_{i}, lid) * iv; let t1 = group_sum(s1_{i}, lid) * iv;\n\
{pad}if (lane == 0u) {{\n\
{pad}  if (valid0) {{ c[{rr} * c_stride + row0] = t0; }}\n\
{pad}  if (valid1) {{ c[{rr} * c_stride + row1] = t1; }}\n\
{pad}}}"
        );
      }
      B8Kind::RmsSwiGlu => {
        let _ = writeln!(
          out,
          "{pad}let iv = {iv_expr};\n\
{pad}let t = group_sum(u{i}, lid) * iv; let v = group_sum(g{i}, lid) * iv;\n\
{pad}if (lane == 0u && valid) {{ c[{rr} * p.n + pair] = (v / (1.0 + exp(-v))) * t; }}"
        );
      }
    };
    if i == 0 {
      emit_store(&mut out, "  ");
    } else {
      let _ = writeln!(out, "  if (M_MAX > {i}u && m > {i}u) {{");
      emit_store(&mut out, "    ");
      let _ = writeln!(out, "  }}");
    }
  }
  out.push_str("}\n");
  out
}

pub(super) fn gemm_fast_source(prelude: &str, stage: FastStage) -> String {
  let entry = match stage {
    FastStage::Packed => FAST_STAGE_PACKED,
    FastStage::F16 => FAST_STAGE_F16,
  };
  assemble(
    &[prelude],
    &[emit_gemm_params(true), GEMM_FAST_BODY, GEMM_EPILOGUE, WEIGHTS, ACTIVATIONS, entry],
  )
}

pub(super) fn gemm_tensor_source(weights: &[super::GemmWeight]) -> String {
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

pub(super) fn gemm_simd_source() -> String {
  assemble(&[METAL_SIMD_PRELUDE], &[METAL_COMMON, GEMM_SIMD_BODY])
}

pub(super) fn attention_source() -> String {
  let pv_fk = emit_pv_acc("pv_acc_fk", "fk", false, Some(32));
  let pv_rq = emit_pv_acc("pv_acc_rq", "rq", false, Some(32));
  assemble(&[], &[emit_attn_params(true), ATTENTION_BODY, STORE_FP, PV_OUT_STRUCT, &pv_fk, &pv_rq])
}

pub(super) fn attention_fast_source() -> String {
  assemble(&[COOP8_F32_PRELUDE], &[emit_attn_params(true), ATTENTION_FAST_BODY])
}

pub(super) fn flash_coop8_source() -> String {
  assemble(&[COOP8_F32_PRELUDE], &[emit_attn_params(false), FLASH_COOP8_BODY])
}

pub(super) fn flash_f16_source(prelude: &str) -> String {
  assemble(&[prelude], &[emit_attn_params(false), FLASH_F16_BODY])
}

pub(super) fn flash_sg_source() -> String {
  let pv_fk = emit_pv_acc("pv_acc_fk", "fk", true, Some(32));
  assemble(
    &[],
    &[
      emit_attn_params(false),
      HALF_PACK4,
      LANE_REDUCE8,
      FLASH_SG_TILE,
      FLASH_SG_BODY,
      STORE_FP,
      PV_OUT_STRUCT,
      &pv_fk,
    ],
  )
}

pub(super) fn flash_causal_source() -> String {
  let pv_fk = emit_pv_acc("pv_acc_fk", "fk", true, None);
  assemble(
    &[],
    &[
      HALF,
      HALF_PACK4,
      LANE_REDUCE8,
      FLASH_SG_TILE,
      FLASH_CAUSAL_BODY,
      STORE_FP,
      PV_OUT_STRUCT,
      &pv_fk,
    ],
  )
}

pub(super) fn relative_f16_source() -> String {
  let pv_rr2 = emit_pv_acc("pv_acc_rr2", "rr2", true, Some(32));
  assemble(
    &[],
    &[
      emit_attn_params(true),
      HALF_PACK4,
      LANE_REDUCE8,
      RELATIVE_F16_BODY,
      STORE_FP,
      PV_OUT_STRUCT,
      &pv_rr2,
    ],
  )
}

pub(super) fn relative_16k_source() -> String {
  assemble(&["enable f16;"], &[emit_attn_params(false), RELATIVE_16K_BODY])
}

pub(super) fn spatial_source() -> String {
  assemble(&[], &[SPATIAL_BODY, ACTIVATIONS])
}

/// Physical KV/state lane index of a compact row from a `bits`-wide active-lane bitmask.
fn emit_lane_phys(bits: u32) -> String {
  format!(
    "fn lane_phys(map: u32, lane: u32) -> u32 {{\n\
  var seen = 0u;\n\
  for (var i = 0u; i < {bits}u; i++) {{\n\
    if (((map >> i) & 1u) != 0u) {{\n\
      if (seen == lane) {{ return i; }}\n\
      seen += 1u;\n\
    }}\n\
  }}\n\
  return 0u;\n\
}}\n"
  )
}

/// 8-wide unrolled F16 pair K dot product over workgroup `q_buf` and storage `kv_buf`.
fn emit_kv_dot_k(name: &str, q_buf: &str, kv_buf: &str, transposed: bool) -> String {
  let (sig, idx) = if transposed {
    (format!("fn {name}(kp: u32, cols: u32, pairs: u32) -> f32"), " * cols")
  } else {
    (format!("fn {name}(kp: u32, pairs: u32) -> f32"), "")
  };
  let mut loads = String::new();
  let mut macs = String::new();
  for i in 0..8usize {
    let off = if i == 0 { "i".to_string() } else { format!("(i + {i}u)") };
    let _ = std::fmt::Write::write_fmt(
      &mut loads,
      format_args!("    let kv{i} = unpack2x16float({kv_buf}[kp + {off}{idx}]);\n"),
    );
    let q0 = if i == 0 { "2u * i".to_string() } else { format!("2u * i + {}u", 2 * i) };
    let q1 = format!("2u * i + {}u", 2 * i + 1);
    let _ = std::fmt::Write::write_fmt(
      &mut macs,
      format_args!("    acc += {q_buf}[{q0}] * kv{i}.x + {q_buf}[{q1}] * kv{i}.y;\n"),
    );
  }
  format!(
    "{sig} {{\n\
  var acc = 0.0;\n\
  var i = 0u;\n\
  for (; i + 7u < pairs; i += 8u) {{\n\
{loads}{macs}  }}\n\
  for (; i < pairs; i++) {{\n\
    let k = unpack2x16float({kv_buf}[kp + i{idx}]);\n\
    acc += {q_buf}[2u * i] * k.x + {q_buf}[2u * i + 1u] * k.y;\n\
  }}\n\
  return acc;\n\
}}\n"
  )
}

/// 4-wide unrolled F16 V weighted accumulation over workgroup scores `s_buf` and storage `kv_buf`.
fn emit_kv_v_acc(name: &str, s_buf: &str, kv_buf: &str) -> String {
  format!(
    "fn {name}(vp: u32, v_stride: u32, g: u32, step: u32, n: u32) -> vec2<f32> {{\n\
  var o = vec2(0.0);\n\
  var j = g;\n\
  for (; j + 3u * step < n; j += 4u * step) {{\n\
    let w0 = unpack2x16float({kv_buf}[vp + j * v_stride]);\n\
    let w1 = unpack2x16float({kv_buf}[vp + (j + step) * v_stride]);\n\
    let w2 = unpack2x16float({kv_buf}[vp + (j + 2u * step) * v_stride]);\n\
    let w3 = unpack2x16float({kv_buf}[vp + (j + 3u * step) * v_stride]);\n\
    o += {s_buf}[j] * w0 + {s_buf}[j + step] * w1 + {s_buf}[j + 2u * step] * w2 + {s_buf}[j + 3u * step] * w3;\n\
  }}\n\
  for (; j < n; j += step) {{\n\
    o += {s_buf}[j] * unpack2x16float({kv_buf}[vp + j * v_stride]);\n\
  }}\n\
  return o;\n\
}}\n"
  )
}

struct CombineSpec<'a> {
  entry: &'a str,
  wg: u32,
  reduce_fn: &'a str,
  hd_expr: &'a str,
  parts_expr: &'a str,
  out_base_expr: &'a str,
  gate_base_expr: Option<&'a str>,
  active_mask_expr: Option<&'a str>,
  has_p1_and_gt256: bool,
  check_wc_pos: bool,
}

fn emit_combine_decls(with_gate: bool) -> &'static str {
  if with_gate {
    "@group(0) @binding(0) var<storage, read> cb_part: array<f32>;\n\
@group(0) @binding(1) var<storage, read> cb_q: array<f32>;\n\
@group(0) @binding(2) var<storage, read_write> cb_o: array<f32>;\n\
var<workgroup> cb_w: array<f32, 256>;\n"
  } else {
    "@group(0) @binding(0) var<storage, read> cb_part: array<f32>;\n\
@group(0) @binding(1) var<storage, read_write> cb_o: array<f32>;\n\
var<workgroup> cb_w: array<f32, 256>;\n"
  }
}

fn emit_combine(spec: &CombineSpec<'_>) -> String {
  use std::fmt::Write as _;
  let mut out = String::with_capacity(1536);
  let _ = writeln!(
    out,
    "@compute @workgroup_size({})\n\
fn {}(\n\
  @builtin(workgroup_id) wg: vec3<u32>,\n\
  @builtin(num_workgroups) num_workgroups: vec3<u32>,\n\
  @builtin(local_invocation_index) lid: u32,\n\
) {{",
    spec.wg, spec.entry
  );
  if let Some(mask) = spec.active_mask_expr {
    let _ = writeln!(out, "  if ((({mask} >> wg.y) & 1u) == 0u) {{ return; }}");
  }
  let _ = writeln!(
    out,
    "  let hd = {};\n\
  let parts = {};\n\
  let head = wg.y * num_workgroups.x + wg.x;\n\
  let stride = hd + 2u;\n\
  let base = head * parts * stride;\n\
  let out_base = {};",
    spec.hd_expr, spec.parts_expr, spec.out_base_expr
  );
  if let Some(gate) = spec.gate_base_expr {
    let _ = writeln!(out, "  let gate_base = {gate};");
  }
  let write_val = |expr: &str| {
    if spec.gate_base_expr.is_some() {
      format!("({expr}) * sigmoid(cb_q[gate_base + i])")
    } else {
      expr.to_string()
    }
  };
  let accum_loop = |out: &mut String, pad: &str, scale_expr: &str| {
    let _ = writeln!(out, "{pad}for (var i = lid; i < hd; i += {}u) {{", spec.wg);
    let _ = writeln!(out, "{pad}  var o = 0.0;\n{pad}  for (var c = 0u; c < parts; c++) {{");
    if spec.check_wc_pos {
      let _ = writeln!(
        out,
        "{pad}    let wc = cb_w[c];\n{pad}    if (wc > 0.0) {{ o += wc * cb_part[base + c * stride + i]; }}"
      );
    } else {
      let _ = writeln!(out, "{pad}    o += cb_w[c] * cb_part[base + c * stride + i];");
    }
    let _ = writeln!(
      out,
      "{pad}  }}\n{pad}  cb_o[out_base + i] = {};\n{pad}}}",
      write_val(&format!("o{scale_expr}"))
    );
  };
  if spec.has_p1_and_gt256 {
    let _ = writeln!(
      out,
      "  if (parts == 1u) {{\n\
    for (var i = lid; i < hd; i += {}u) {{\n\
      cb_o[out_base + i] = cb_part[base + i] / cb_part[base + hd + 1u];\n\
    }}\n\
    return;\n\
  }}",
      spec.wg
    );
  }
  let _ = writeln!(
    out,
    "  var mc = -3.0e38;\n\
  var lc = 0.0;\n\
  if (lid < parts) {{\n\
    let at = base + lid * stride + hd;\n\
    mc = cb_part[at];\n\
    lc = cb_part[at + 1u];\n\
  }}"
  );
  if spec.wg == 256 {
    let _ = writeln!(
      out,
      "  let m = {}(mc, lid, true);\n\
  let w = select(0.0, exp(mc - m), lid < parts);\n\
  cb_w[lid] = w;\n\
  let inv = 1.0 / {}(w * lc, lid, false);",
      spec.reduce_fn, spec.reduce_fn
    );
    accum_loop(&mut out, "  ", " * inv");
    out.push_str("}\n");
    return out;
  }
  let _ = writeln!(out, "  if (parts <= 128u) {{");
  let _ = writeln!(
    out,
    "    let m = {}(mc, lid, true);\n\
    let w = select(0.0, exp(mc - m), lid < parts);\n\
    cb_w[lid] = w;\n\
    let inv = 1.0 / {}(w * lc, lid, false);",
    spec.reduce_fn, spec.reduce_fn
  );
  accum_loop(&mut out, "    ", " * inv");
  let _ = writeln!(out, "    return;\n  }}");
  if spec.has_p1_and_gt256 {
    let _ = writeln!(
      out,
      "  if (parts > 256u) {{\n\
    if (lid == 0u) {{\n\
      var m = -3.0e38;\n\
      for (var c = 0u; c < parts; c++) {{ m = max(m, cb_part[base + c * stride + hd]); }}\n\
      var l = 0.0;\n\
      for (var c = 0u; c < parts; c++) {{\n\
        let at = base + c * stride + hd;\n\
        l += exp(cb_part[at] - m) * cb_part[at + 1u];\n\
      }}\n\
      cb_w[0] = m;\n\
      cb_w[1] = 1.0 / l;\n\
    }}\n\
    workgroupBarrier();\n\
    let m = cb_w[0];\n\
    let inv = cb_w[1];\n\
    for (var i = lid; i < hd; i += {}u) {{\n\
      var o = 0.0;\n\
      for (var c = 0u; c < parts; c++) {{\n\
        let w = exp(cb_part[base + c * stride + hd] - m) * inv;\n\
        o += w * cb_part[base + c * stride + i];\n\
      }}\n\
      cb_o[out_base + i] = o;\n\
    }}\n\
    return;\n\
  }}",
      spec.wg
    );
  }
  let _ = writeln!(
    out,
    "  if (lid == 0u) {{\n\
    var m = -3.0e38;\n\
    for (var c = 0u; c < parts; c++) {{ m = max(m, cb_part[base + c * stride + hd]); }}\n\
    var l = 0.0;\n\
    for (var c = 0u; c < parts; c++) {{\n\
      let at = base + c * stride + hd;\n\
      let w = exp(cb_part[at] - m);\n\
      cb_w[c] = w;\n\
      l += w * cb_part[at + 1u];\n\
    }}\n\
    let inv = 1.0 / l;\n\
    for (var c = 0u; c < parts; c++) {{ cb_w[c] *= inv; }}\n\
  }}\n\
  workgroupBarrier();"
  );
  accum_loop(&mut out, "  ", "");
  out.push_str("}\n");
  out
}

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

pub(super) fn decode_source(reduction: Reduction) -> String {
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

pub(super) fn ops_source(reduction: Reduction) -> String {
  let r256 = emit_reduce("reduce", 256, "red", ReduceOp::Dynamic, reduction);
  assemble(&[], &[emit_ops_params(true), OPS_NORM_CONV, OPS_BODY, ACTIVATIONS, ROPE, &r256])
}

pub(super) fn ops_fast_source() -> String {
  assemble(&[], &[emit_ops_params(false), OPS_NORM_CONV, OPS_FAST_BODY, ACTIVATIONS])
}

pub(super) fn zap_source(reduction: Reduction) -> String {
  let t256 = emit_reduce("total", 256, "red", ReduceOp::Sum, reduction);
  let t64 = emit_reduce("total64", 64, "red", ReduceOp::Sum, reduction);
  assemble(&[], &[PARAMS, ZAP_BODY, ACTIVATIONS, ROPE, &t256, &t64])
}

pub(super) fn cohere_source(reduction: Reduction) -> String {
  let t64 = emit_reduce("total", 64, "red", ReduceOp::Sum, reduction);
  assemble(&[], &[PARAMS, COHERE_BODY, HALF, ACTIVATIONS, ROPE, &t64])
}

pub(super) fn gemma3_source() -> String {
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

pub(super) fn tiger_source() -> String {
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

pub(super) fn qwen35_source(reduction: Reduction) -> String {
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

pub(super) fn gemma4_source(reduction: Reduction) -> String {
  let m = emit_reduce("g4_max", 64, "g4_red", ReduceOp::Max, reduction);
  let s = emit_reduce("g4_sum", 64, "g4_red", ReduceOp::Sum, reduction);
  assemble(&[], &[PARAMS, GEMMA4_BODY, ACTIVATIONS, ROPE, &m, &s])
}

pub(super) fn qwen3_batch_source(reduction: Reduction) -> String {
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

#[cfg(test)]
mod tests;
