// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Template emitters for `tiger.wgsl`'s repeated depthwise Conv1d + GlobLN loops (F32 for tiny
//! `globalatt` buffers and packed F16x2 `u32` pairs for the full `UConvBlock` pyramid) and its
//! four 64-thread (single Wave64) LayerNorm4D(eps=1e-5) + residual kernels.

use super::emit::{ReduceOp, emit_reduce};
use super::{PARAMS, Reduction, assemble};

const TIGER_BODY: &str = include_str!("../tiger.wgsl");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DwLoopSpec<'a> {
  pad: &'a str,
  in_buf: &'a str,
  w_buf: &'a str,
  w_off: &'a str,
  in_base: &'a str,
  in_len: &'a str,
  out_len: &'a str,
  stride_expr: &'a str,
  bias: Option<&'a str>,
  has_k1: bool,
  has_s2: bool,
  packed: bool,
  action: &'a str,
}

fn dw_k5_sum(bias: Option<&str>, pfx: &str) -> String {
  let lead = match bias {
    Some(b) => format!("{b} + "),
    None => String::new(),
  };
  format!("{lead}{pfx}0 * x0 + {pfx}1 * x1 + {pfx}2 * x2 + {pfx}3 * x3 + {pfx}4 * x4")
}

fn emit_moments_fns(wg: u32) -> String {
  let half_wg = wg / 2;
  let init_half = if wg == 128 { "f32(len)" } else { "0.5 * f32(len)" };
  format!(
    "\
fn moments{wg}_eq(len: u32, mean: f32, m2: f32, eps: f32, lid: u32) -> vec2<f32> {{
  red_m[lid] = mean;
  red_v[lid] = m2;
  workgroupBarrier();
  var half_n = {init_half};
  for (var s = {half_wg}u; s > 0u; s >>= 1u) {{
    if (lid < s) {{
      let ma = red_m[lid];
      let mb = red_m[lid + s];
      let d = mb - ma;
      red_m[lid] = 0.5 * (ma + mb);
      red_v[lid] = red_v[lid] + red_v[lid + s] + half_n * (d * d);
    }}
    half_n *= 2.0;
    workgroupBarrier();
  }}
  let g_mean = red_m[0];
  let g_var = max(red_v[0] / f32(256u * max(len, 1u)), 0.0);
  let rstd = inverseSqrt(g_var + eps);
  workgroupBarrier();
  return vec2(g_mean, rstd);
}}

fn moments{wg}_pair_eq(len: u32, mg: f32, vg: f32, mv: f32, vv: f32, eps: f32, lid: u32) -> vec4<f32> {{
  red_m[lid] = mg;
  red_v[lid] = vg;
  red_m2[lid] = mv;
  red_v2[lid] = vv;
  workgroupBarrier();
  var half_n = {init_half};
  for (var s = {half_wg}u; s > 0u; s >>= 1u) {{
    if (lid < s) {{
      let mga = red_m[lid];
      let mgb = red_m[lid + s];
      let dg = mgb - mga;
      red_m[lid] = 0.5 * (mga + mgb);
      red_v[lid] = red_v[lid] + red_v[lid + s] + half_n * (dg * dg);
      let mva = red_m2[lid];
      let mvb = red_m2[lid + s];
      let dv = mvb - mva;
      red_m2[lid] = 0.5 * (mva + mvb);
      red_v2[lid] = red_v2[lid] + red_v2[lid + s] + half_n * (dv * dv);
    }}
    half_n *= 2.0;
    workgroupBarrier();
  }}
  let inv_tot = 1.0 / f32(256u * max(len, 1u));
  let gm = red_m[0];
  let gr = inverseSqrt(max(red_v[0] * inv_tot, 0.0) + eps);
  let vm = red_m2[0];
  let vr = inverseSqrt(max(red_v2[0] * inv_tot, 0.0) + eps);
  workgroupBarrier();
  return vec4(gm, gr, vm, vr);
}}

fn moments{wg}(n: f32, mean: f32, m2: f32, eps: f32, lid: u32) -> vec2<f32> {{
  red_n[lid] = n;
  red_m[lid] = mean;
  red_v[lid] = m2;
  workgroupBarrier();
  for (var s = {half_wg}u; s > 0u; s >>= 1u) {{
    if (lid < s) {{
      let merged = chan_merge(
        vec3(red_n[lid], red_m[lid], red_v[lid]),
        red_n[lid + s],
        red_m[lid + s],
        red_v[lid + s],
      );
      red_n[lid] = merged.x;
      red_m[lid] = merged.y;
      red_v[lid] = merged.z;
    }}
    workgroupBarrier();
  }}
  let g_mean = red_m[0];
  let g_var = max(red_v[0] / max(red_n[0], 1.0), 0.0);
  let rstd = inverseSqrt(g_var + eps);
  workgroupBarrier();
  return vec2(g_mean, rstd);
}}
"
  )
}

/// Emits the branchless `k=5, s=1` sliding-window body shared by `emit_dw_loop` and
/// `emit_dw_pair_loop` when `in_len >= 5`, falling back cleanly for shorter inputs.
#[allow(clippy::too_many_arguments)]
fn emit_k5_s1_body(
  ip: &str,
  in_base: &str,
  in_len: &str,
  out_len: &str,
  stride_expr: &str,
  zero: &str,
  load_x: impl Fn(String) -> String,
  eval_v: &str,
  action: &str,
) -> String {
  format!(
    "{ip}var x0 = {zero};\n\
{ip}var x1 = {zero};\n\
{ip}var x2 = {};\n\
{ip}if ({in_len} >= 5u) {{\n\
{ip}  var x3 = {};\n\
{ip}  var x4 = {};\n\
{ip}  {{ let lo = 0u; {eval_v} {action} }}\n\
{ip}  x0 = x1; x1 = x2; x2 = x3; x3 = x4;\n\
{ip}  x4 = {};\n\
{ip}  {{ let lo = 1u; {eval_v} {action} }}\n\
{ip}  x0 = x1; x1 = x2; x2 = x3; x3 = x4;\n\
{ip}  let mid_end = {in_len} - 2u;\n\
{ip}  for (var lo = 2u; lo < mid_end; lo++) {{\n\
{ip}    x4 = {};\n\
{ip}    {eval_v}\n\
{ip}    {action}\n\
{ip}    x0 = x1; x1 = x2; x2 = x3; x3 = x4;\n\
{ip}  }}\n\
{ip}  x4 = {zero};\n\
{ip}  {{ let lo = mid_end; {eval_v} {action} }}\n\
{ip}  x0 = x1; x1 = x2; x2 = x3; x3 = {zero};\n\
{ip}  {{ let lo = mid_end + 1u; {eval_v} {action} }}\n\
{ip}}} else {{\n\
{ip}  var x3 = select({zero}, {}, {in_len} > 1u);\n\
{ip}  for (var lo = 0u; lo < {out_len}; lo++) {{\n\
{ip}    let x4 = select({zero}, {}, lo + 2u < {in_len});\n\
{ip}    {eval_v}\n\
{ip}    {action}\n\
{ip}    x0 = x1; x1 = x2; x2 = x3; x3 = x4;\n\
{ip}  }}\n\
{ip}}}\n",
    load_x(format!("{in_base} + ch")),
    load_x(format!("{in_base} + {stride_expr} + ch")),
    load_x(format!("{in_base} + 2u * {stride_expr} + ch")),
    load_x(format!("{in_base} + 3u * {stride_expr} + ch")),
    load_x(format!("{in_base} + (lo + 2u) * {stride_expr} + ch")),
    load_x(format!("{in_base} + {stride_expr} + ch")),
    load_x(format!("{in_base} + (lo + 2u) * {stride_expr} + ch")),
  )
}

/// Emits a specialized depthwise Conv1d channel loop (`k=1`, `k=5/s=1` with branchless interior
/// when `in_len >= 5`, optional `k=5/s=2`, and generic fallback). `packed = true` reads
/// `array<u32>` via `unpack2x16float` with F32 accumulation.
fn emit_dw_loop(spec: &DwLoopSpec<'_>) -> String {
  use std::fmt::Write as _;
  let DwLoopSpec {
    pad,
    in_buf,
    w_buf,
    w_off,
    in_base,
    in_len,
    out_len,
    stride_expr,
    bias,
    has_k1,
    has_s2,
    packed,
    action,
  } = *spec;
  let off = if w_off.is_empty() { String::new() } else { format!("{w_off} + ") };
  let zero = if packed { "vec2(0.0)" } else { "0.0" };
  let load_x = |idx: String| {
    if packed { format!("unpack2x16float({in_buf}[{idx}])") } else { format!("{in_buf}[{idx}]") }
  };
  let emit_w5 = |out: &mut String, ip: &str, pfx: &str| {
    let w_idx = |k: u32| match k {
      0 => format!("{off}ch"),
      1 => format!("{off}{stride_expr} + ch"),
      _ => format!("{off}{k}u * {stride_expr} + ch"),
    };
    for k in 0..5u32 {
      let _ = writeln!(out, "{ip}let {pfx}{k} = {w_buf}[{}];", w_idx(k));
    }
  };
  let sum5 = dw_k5_sum(bias, "w");
  let ip = format!("{pad}  ");
  let mut out = String::with_capacity(1400);
  let mut kw = "if";
  if has_k1 {
    let k1_cond = if has_s2 { "kernel == 1u && stride == 1u" } else { "kernel == 1u" };
    let lx = load_x(format!("{in_base} + lo * {stride_expr} + ch"));
    let v_expr = match bias {
      Some(b) => format!("w0 * {lx} + {b}"),
      None => format!("w0 * {lx}"),
    };
    let _ = writeln!(
      out,
      "{pad}{kw} ({k1_cond}) {{\n\
{ip}let w0 = {w_buf}[{off}ch];\n\
{ip}for (var lo = 0u; lo < {out_len}; lo++) {{\n\
{ip}  let v = {v_expr};\n\
{ip}  {action}\n\
{ip}}}"
    );
    kw = "} else if";
  }
  let k5_cond = if has_s2 { "kernel == 5u && stride == 1u" } else { "kernel == 5u" };
  let _ = writeln!(out, "{pad}{kw} ({k5_cond}) {{");
  emit_w5(&mut out, &ip, "w");
  out.push_str(&emit_k5_s1_body(
    &ip,
    in_base,
    in_len,
    out_len,
    stride_expr,
    zero,
    load_x,
    &format!("let v = {sum5};"),
    action,
  ));
  if has_s2 {
    let _ = writeln!(out, "{pad}}} else if (kernel == 5u && stride == 2u) {{");
    emit_w5(&mut out, &ip, "w");
    let _ = writeln!(
      out,
      "{ip}var x0 = {zero};\n\
{ip}var x1 = {zero};\n\
{ip}var x2 = {};\n\
{ip}for (var lo = 0u; lo < {out_len}; lo++) {{\n\
{ip}  let i3 = lo * 2u + 1u;\n\
{ip}  let i4 = lo * 2u + 2u;\n\
{ip}  let x3 = select({zero}, {}, i3 < {in_len});\n\
{ip}  let x4 = select({zero}, {}, i4 < {in_len});\n\
{ip}  let v = {sum5};\n\
{ip}  {action}\n\
{ip}  x0 = x2; x1 = x3; x2 = x4;\n\
{ip}}}",
      load_x(format!("{in_base} + ch")),
      load_x(format!("{in_base} + i3 * {stride_expr} + ch")),
      load_x(format!("{in_base} + i4 * {stride_expr} + ch")),
    );
  }
  let init_v = bias.unwrap_or(zero);
  let base_i = if has_s2 { "i32(lo * stride) - i32(pad)" } else { "i32(lo) - i32(pad)" };
  let _ = writeln!(
    out,
    "{pad}}} else {{\n\
{ip}for (var lo = 0u; lo < {out_len}; lo++) {{\n\
{ip}  var v = {init_v};\n\
{ip}  let base_i = {base_i};\n\
{ip}  for (var kk = 0u; kk < kernel; kk++) {{\n\
{ip}    let li = base_i + i32(kk);\n\
{ip}    if (li >= 0 && u32(li) < {in_len}) {{\n\
{ip}      v += {w_buf}[{off}kk * {stride_expr} + ch] * {};\n\
{ip}    }}\n\
{ip}  }}\n\
{ip}  {action}\n\
{ip}}}\n\
{pad}}}",
    load_x(format!("{in_base} + u32(li) * {stride_expr} + ch")),
  );
  out
}

/// Emits a paired gate+val depthwise Conv1d loop sharing loads over `x_buf` (`k=1`, `k=5`,
/// generic).
fn emit_dw_pair_loop(pad: &str, x_buf: &str, p_buf: &str, packed: bool, action: &str) -> String {
  use std::fmt::Write as _;
  let ip = format!("{pad}  ");
  let zero = if packed { "vec2(0.0)" } else { "0.0" };
  let s_expr = if packed { "cp" } else { "c" };
  let load_x = |idx: String| {
    if packed { format!("unpack2x16float({x_buf}[{idx}])") } else { format!("{x_buf}[{idx}]") }
  };
  let emit_pw = |out: &mut String, base_off: &str, pfx: &str| {
    for k in 0..5u32 {
      let idx = match k {
        0 => format!("{base_off} + ch"),
        1 => format!("{base_off} + {s_expr} + ch"),
        _ => format!("{base_off} + {k}u * {s_expr} + ch"),
      };
      let _ = writeln!(out, "{ip}let {pfx}{k} = {p_buf}[{idx}];");
    }
  };
  let sum_g = dw_k5_sum(None, "gw");
  let sum_v = dw_k5_sum(None, "vw");
  let mut out = String::with_capacity(1400);
  let _ = writeln!(
    out,
    "{pad}if (kernel == 1u) {{\n\
{ip}let gw0 = {p_buf}[gw_off + ch];\n\
{ip}let vw0 = {p_buf}[vw_off + ch];\n\
{ip}for (var lo = 0u; lo < in_len; lo++) {{\n\
{ip}  let x = {};\n\
{ip}  let vg = gw0 * x;\n\
{ip}  let vv = vw0 * x;\n\
{ip}  {action}\n\
{ip}}}\n\
{pad}}} else if (kernel == 5u) {{",
    load_x(format!("base + lo * {s_expr} + ch")),
  );
  emit_pw(&mut out, "gw_off", "gw");
  emit_pw(&mut out, "vw_off", "vw");
  out.push_str(&emit_k5_s1_body(
    &ip,
    "base",
    "in_len",
    "in_len",
    s_expr,
    zero,
    load_x,
    &format!("let vg = {sum_g}; let vv = {sum_v};"),
    action,
  ));
  let _ = writeln!(
    out,
    "{pad}}} else {{\n\
{ip}for (var lo = 0u; lo < in_len; lo++) {{\n\
{ip}  var vg = {zero};\n\
{ip}  var vv = {zero};\n\
{ip}  let base_i = i32(lo) - i32(pad);\n\
{ip}  for (var kk = 0u; kk < kernel; kk++) {{\n\
{ip}    let li = base_i + i32(kk);\n\
{ip}    if (li >= 0 && u32(li) < in_len) {{\n\
{ip}      let x = {};\n\
{ip}      vg += {p_buf}[gw_off + kk * {s_expr} + ch] * x;\n\
{ip}      vv += {p_buf}[vw_off + kk * {s_expr} + ch] * x;\n\
{ip}    }}\n\
{ip}  }}\n\
{ip}  {action}\n\
{ip}}}\n\
{pad}}}",
    load_x(format!("base + u32(li) * {s_expr} + ch")),
  );
  out
}

fn emit_tiger_dw_kernels() -> String {
  let pass1_loop = emit_dw_loop(&DwLoopSpec {
    pad: "  ",
    in_buf: "dw_x",
    w_buf: "dw_w",
    w_off: "",
    in_base: "in_base",
    in_len: "in_len",
    out_len: "out_len",
    stride_expr: "c",
    bias: Some("bv"),
    has_k1: true,
    has_s2: true,
    packed: false,
    action: "if (lo == 0u) { anchor = v; } else { let d = v - anchor; s1 += d; s2 += d * d; }",
  });
  let skip_loop = emit_dw_loop(&DwLoopSpec {
    pad: "      ",
    in_buf: "dw_x",
    w_buf: "dw_w",
    w_off: "",
    in_base: "in_base",
    in_len: "in_len",
    out_len: "out_len",
    stride_expr: "c",
    bias: Some("bv"),
    has_k1: false,
    has_s2: false,
    packed: false,
    action: "dw_out[out_base + lo * c + ch] = select(v, max(v, 0.0), do_relu);",
  });
  let norm_loop = emit_dw_loop(&DwLoopSpec {
    pad: "      ",
    in_buf: "dw_x",
    w_buf: "dw_w",
    w_off: "",
    in_base: "in_base",
    in_len: "in_len",
    out_len: "out_len",
    stride_expr: "c",
    bias: Some("bv"),
    has_k1: true,
    has_s2: true,
    packed: false,
    action: "let y = v * scale + bias; dw_out[out_base + lo * c + ch] = select(y, sigmoid_safe(y), do_sig);",
  });
  let pair_pass1 = emit_dw_pair_loop(
    "      ",
    "gp_x",
    "gp_p",
    false,
    "if (lo == 0u) { ag = vg; av = vv; } else { let dg = vg - ag; sg1 += dg; sg2 += dg * dg; let dv = vv - av; sv1 += dv; sv2 += dv * dv; }",
  );
  let pair_pass2 = emit_dw_pair_loop(
    "      ",
    "gp_x",
    "gp_p",
    false,
    "let idx = base + lo * c + ch; gp_gv[idx] = pack_f16x2(vec2(sigmoid_safe(vg * scale_g + bias_g), vv * scale_v + bias_v));",
  );
  let ims_loop = emit_dw_loop(&DwLoopSpec {
    pad: "      ",
    in_buf: "dw_x",
    w_buf: "dw_w",
    w_off: "",
    in_base: "l_base",
    in_len: "loc_len",
    out_len: "loc_len",
    stride_expr: "c",
    bias: None,
    has_k1: true,
    has_s2: false,
    packed: false,
    action: "let src_i = min((lo * glo_len) / loc_len, glo_len - 1u); let l_idx = l_base + lo * c + ch; let g_idx = g_base + src_i * c + ch; let gv = unpack2x16float(im_gv[g_idx]); im_out[l_idx] = (v * scale + bias) * gv.x + gv.y;",
  });
  format!(
    "\
// Depthwise Conv1d + optional GlobLN (skip_norm F32 path used by globalatt.dw).
// a: in_len, b: c, c: stride | (kernel << 4) | (has_bias << 8) | (sigmoid << 9) |
//    (relu << 10) | (skip_norm << 11), d: other_len, e: eps bits.
@group(0) @binding(0) var<storage, read> dw_x: array<f32>;
@group(0) @binding(1) var<storage, read> dw_w: array<f32>;
@group(0) @binding(2) var<storage, read> dw_b: array<f32>;
@group(0) @binding(3) var<storage, read> dw_nw: array<f32>;
@group(0) @binding(4) var<storage, read> dw_nb: array<f32>;
@group(0) @binding(5) var<storage, read_write> dw_out: array<f32>;

fn dw_pass1_stats(
  in_base: u32,
  in_len: u32,
  out_len: u32,
  c: u32,
  ch: u32,
  kernel: u32,
  stride: u32,
  pad: u32,
  bv: f32,
) -> vec3<f32> {{
  var anchor = 0.0;
  var s1 = 0.0;
  var s2 = 0.0;
{pass1_loop}  return vec3(anchor, s1, s2);
}}

@compute @workgroup_size(256)
fn dw_conv_norm(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {{
  let o = wg.y * 65535u + wg.x;
  let valid = o < p.d;
  let in_len = p.a;
  let c = p.b;
  let stride = p.c & 0xfu;
  let kernel = (p.c >> 4u) & 0xfu;
  let has_bias = (p.c & (1u << 8u)) != 0u;
  let do_sig = (p.c & (1u << 9u)) != 0u;
  let do_relu = (p.c & (1u << 10u)) != 0u;
  let skip_norm = (p.c & (1u << 11u)) != 0u;
  let pad = kernel / 2u;
  let out_len = (in_len + 2u * pad - kernel) / stride + 1u;
  let in_base = o * in_len * c;
  let out_base = o * out_len * c;

  if (skip_norm) {{
    if (valid) {{
      for (var ch = lid; ch < c; ch += 256u) {{
        let bv = select(0.0, dw_b[ch], has_bias);
{skip_loop}      }}
    }}
    return;
  }}

  let inv_l = 1.0 / f32(max(out_len, 1u));
  let eps = bitcast<f32>(p.e);
  var mv: vec2<f32>;
  if (c == 256u) {{
    var m_ch = 0.0; var v_ch = 0.0;
    if (valid) {{
      let bv = select(0.0, dw_b[lid], has_bias);
      let s = dw_pass1_stats(in_base, in_len, out_len, c, lid, kernel, stride, pad, bv);
      m_ch = s.x + s.y * inv_l; v_ch = max(s.z - s.y * s.y * inv_l, 0.0);
    }}
    mv = moments256_eq(out_len, m_ch, v_ch, eps, lid);
  }} else {{
    var t_acc = vec3(0.0);
    if (valid) {{
      for (var ch = lid; ch < c; ch += 256u) {{
        let bv = select(0.0, dw_b[ch], has_bias);
        let s = dw_pass1_stats(in_base, in_len, out_len, c, ch, kernel, stride, pad, bv);
        t_acc = chan_push_shifted(t_acc, s, out_len, inv_l);
      }}
    }}
    mv = moments256(t_acc.x, t_acc.y, t_acc.z, eps, lid);
  }}
  if (valid) {{
    let mean = mv.x;
    let rstd = mv.y;
    for (var ch = lid; ch < c; ch += 256u) {{
      let bv = select(0.0, dw_b[ch], has_bias);
      let scale = rstd * dw_nw[ch];
      let bias = dw_nb[ch] - mean * scale;
{norm_loop}    }}
  }}
}}

// Fused IMS gate + val depthwise conv reading F32 global_ctx and writing packed F16x2 u32 pairs.
@group(0) @binding(0) var<storage, read> gp_x: array<f32>;
@group(0) @binding(1) var<storage, read> gp_p: array<f32>;
@group(0) @binding(2) var<storage, read_write> gp_gv: array<u32>;

@compute @workgroup_size(256)
fn dw_conv_norm_pair(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {{
  let o = wg.y * 65535u + wg.x;
  let valid = o < p.d;
  let in_len = p.a;
  let c = p.b;
  let kernel = p.c;
  let pad = kernel / 2u;
  let base = o * in_len * c;
  let inv_l = 1.0 / f32(max(in_len, 1u));
  let eps = bitcast<f32>(p.e);
  let gw_off = 0u;
  let gnw_off = kernel * c;
  let gnb_off = gnw_off + c;
  let vw_off = gnb_off + c;
  let vnw_off = vw_off + kernel * c;
  let vnb_off = vnw_off + c;

  var mg: vec2<f32>;
  var mv: vec2<f32>;
  if (c == 256u) {{
    var mg_ch = 0.0; var vg_ch = 0.0; var mv_ch = 0.0; var vv_ch = 0.0;
    if (valid) {{
      let ch = lid;
      var ag = 0.0; var sg1 = 0.0; var sg2 = 0.0;
      var av = 0.0; var sv1 = 0.0; var sv2 = 0.0;
{pair_pass1}      mg_ch = ag + sg1 * inv_l; vg_ch = max(sg2 - sg1 * sg1 * inv_l, 0.0);
      mv_ch = av + sv1 * inv_l; vv_ch = max(sv2 - sv1 * sv1 * inv_l, 0.0);
    }}
    let m4 = moments256_pair_eq(in_len, mg_ch, vg_ch, mv_ch, vv_ch, eps, lid);
    mg = m4.xy; mv = m4.zw;
  }} else {{
    var tg_acc = vec3(0.0); var tv_acc = vec3(0.0);
    if (valid) {{
      for (var ch = lid; ch < c; ch += 256u) {{
        var ag = 0.0; var sg1 = 0.0; var sg2 = 0.0;
        var av = 0.0; var sv1 = 0.0; var sv2 = 0.0;
{pair_pass1}        tg_acc = chan_push_shifted(tg_acc, vec3(ag, sg1, sg2), in_len, inv_l);
        tv_acc = chan_push_shifted(tv_acc, vec3(av, sv1, sv2), in_len, inv_l);
      }}
    }}
    mg = moments256(tg_acc.x, tg_acc.y, tg_acc.z, eps, lid);
    mv = moments256(tv_acc.x, tv_acc.y, tv_acc.z, eps, lid);
  }}
  if (valid) {{
    for (var ch = lid; ch < c; ch += 256u) {{
      let scale_g = mg.y * gp_p[gnw_off + ch];
      let bias_g = gp_p[gnb_off + ch] - mg.x * scale_g;
      let scale_v = mv.y * gp_p[vnw_off + ch];
      let bias_v = gp_p[vnb_off + ch] - mv.x * scale_v;
{pair_pass2}    }}
  }}
}}

@group(0) @binding(2) var<storage, read> im_nw: array<f32>;
@group(0) @binding(3) var<storage, read> im_nb: array<f32>;
@group(0) @binding(4) var<storage, read> im_gv: array<u32>;
@group(0) @binding(5) var<storage, read_write> im_out: array<f32>;

@compute @workgroup_size(256)
fn dw_conv_norm_ims(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {{
  let o = wg.y * 65535u + wg.x;
  let valid = o < p.e;
  let loc_len = p.a;
  let glo_len = p.b;
  let c = p.c;
  let kernel = p.d;
  let pad = kernel / 2u;
  let l_base = o * loc_len * c;
  let g_base = o * glo_len * c;
  let inv_l = 1.0 / f32(max(loc_len, 1u));
  let eps = bitcast<f32>(p.f);

  var mv: vec2<f32>;
  if (c == 256u) {{
    var m_ch = 0.0; var v_ch = 0.0;
    if (valid) {{
      let s = dw_pass1_stats(l_base, loc_len, loc_len, c, lid, kernel, 1u, pad, 0.0);
      m_ch = s.x + s.y * inv_l; v_ch = max(s.z - s.y * s.y * inv_l, 0.0);
    }}
    mv = moments256_eq(loc_len, m_ch, v_ch, eps, lid);
  }} else {{
    var t_acc = vec3(0.0);
    if (valid) {{
      for (var ch = lid; ch < c; ch += 256u) {{
        let s = dw_pass1_stats(l_base, loc_len, loc_len, c, ch, kernel, 1u, pad, 0.0);
        t_acc = chan_push_shifted(t_acc, s, loc_len, inv_l);
      }}
    }}
    mv = moments256(t_acc.x, t_acc.y, t_acc.z, eps, lid);
  }}
  if (valid) {{
    let mean = mv.x;
    let rstd = mv.y;
    for (var ch = lid; ch < c; ch += 256u) {{
      let scale = rstd * im_nw[ch];
      let bias = im_nb[ch] - mean * scale;
{ims_loop}    }}
  }}
}}
"
  )
}

fn emit_tiger_dw_h_kernels() -> String {
  let p1_act = "if (lo == 0u) { anchor = v; } else { let d = v - anchor; s1 += d; s2 += d * d; }";
  let spp_p1 = emit_dw_loop(&DwLoopSpec {
    pad: "      ",
    in_buf: "dwh_x",
    w_buf: "dwh_w",
    w_off: "",
    in_base: "in_base",
    in_len: "in_len",
    out_len: "out_len",
    stride_expr: "cp",
    bias: Some("bv"),
    has_k1: true,
    has_s2: true,
    packed: true,
    action: p1_act,
  });
  let spp_p2 = emit_dw_loop(&DwLoopSpec {
    pad: "      ",
    in_buf: "dwh_x",
    w_buf: "dwh_w",
    w_off: "",
    in_base: "in_base",
    in_len: "in_len",
    out_len: "out_len",
    stride_expr: "cp",
    bias: Some("bv"),
    has_k1: true,
    has_s2: true,
    packed: true,
    action: "let y = v * scale + bias; dwh_out[out_base + lo * cp + ch] = pack_f16x2(select(y, sigmoid_vec2(y), do_sig));",
  });
  let pair_p1 = emit_dw_pair_loop(
    "      ",
    "gph_x",
    "gph_p",
    true,
    "if (lo == 0u) { ag = vg; av = vv; } else { let dg = vg - ag; sg1 += dg; sg2 += dg * dg; let dv = vv - av; sv1 += dv; sv2 += dv * dv; }",
  );
  let pair_p2 = emit_dw_pair_loop(
    "      ",
    "gph_x",
    "gph_p",
    true,
    "let g = sigmoid_vec2(vg * scale_g + bias_g); let v = vv * scale_v + bias_v; gph_gv[base + lo * cp + ch] = vec2(pack_f16x2(vec2(g.x, v.x)), pack_f16x2(vec2(g.y, v.y)));",
  );
  let ims_p1 = emit_dw_loop(&DwLoopSpec {
    pad: "      ",
    in_buf: "dwh_x",
    w_buf: "dwh_w",
    w_off: "",
    in_base: "l_base",
    in_len: "loc_len",
    out_len: "loc_len",
    stride_expr: "cp",
    bias: None,
    has_k1: true,
    has_s2: false,
    packed: true,
    action: p1_act,
  });
  let ims_p2_h = emit_dw_loop(&DwLoopSpec {
    pad: "      ",
    in_buf: "dwh_x",
    w_buf: "dwh_w",
    w_off: "",
    in_base: "l_base",
    in_len: "loc_len",
    out_len: "loc_len",
    stride_expr: "cp",
    bias: None,
    has_k1: true,
    has_s2: false,
    packed: true,
    action: "let src_i = min((lo * glo_len) / loc_len, glo_len - 1u); let gv = imh_gv[g_base_h + src_i * cp + ch]; let g0 = unpack2x16float(gv.x); let g1 = unpack2x16float(gv.y); imh_out[l_base + lo * cp + ch] = pack_f16x2((v * scale + bias) * vec2(g0.x, g1.x) + vec2(g0.y, g1.y));",
  });
  let ims_p2_f32 = emit_dw_loop(&DwLoopSpec {
    pad: "      ",
    in_buf: "dwh_x",
    w_buf: "dwh_w",
    w_off: "",
    in_base: "l_base",
    in_len: "loc_len",
    out_len: "loc_len",
    stride_expr: "cp",
    bias: None,
    has_k1: true,
    has_s2: false,
    packed: true,
    action: "let src_i = min((lo * glo_len) / loc_len, glo_len - 1u); let gv = imh_gv[g_base_h + src_i * cp + ch]; let g0 = unpack2x16float(gv.x); let g1 = unpack2x16float(gv.y); imf_out[l_base + lo * cp + ch] = (v * scale + bias) * vec2(g0.x, g1.x) + vec2(g0.y, g1.y);",
  });
  format!(
    "\
// Packed F16x2 u32 depthwise Conv1d + GlobLN kernels for UConvBlock pyramid (2x less DRAM).
@group(0) @binding(0) var<storage, read> dwh_x: array<u32>;
@group(0) @binding(1) var<storage, read> dwh_w: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> dwh_b: array<f32>;
@group(0) @binding(3) var<storage, read> dwh_nw: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> dwh_nb: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> dwh_out: array<u32>;

@compute @workgroup_size(128)
fn dw_conv_norm_h(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {{
  let o = wg.y * 65535u + wg.x;
  let valid = o < p.d;
  let in_len = p.a;
  let c = p.b;
  let cp = c / 2u;
  let stride = p.c & 0xfu;
  let kernel = (p.c >> 4u) & 0xfu;
  let has_bias = (p.c & (1u << 8u)) != 0u;
  let do_sig = (p.c & (1u << 9u)) != 0u;
  let pad = kernel / 2u;
  let out_len = (in_len + 2u * pad - kernel) / stride + 1u;
  let in_base = o * in_len * cp;
  let out_base = o * out_len * cp;
  let inv_l = 1.0 / f32(max(out_len, 1u));
  let eps = bitcast<f32>(p.e);

  var mv: vec2<f32>;
  if (cp == 128u) {{
    var mc = vec2(0.0);
    if (valid) {{
      let ch = lid;
      let bv = select(vec2(0.0), vec2(dwh_b[ch * 2u], dwh_b[ch * 2u + 1u]), has_bias);
      var anchor = vec2(0.0); var s1 = vec2(0.0); var s2 = vec2(0.0);
{spp_p1}      mc = collapse_vec2_moments(anchor, s1, s2, out_len, inv_l);
    }}
    mv = moments128_eq(out_len, mc.x, mc.y, eps, lid);
  }} else {{
    var t_acc = vec3(0.0);
    if (valid) {{
      for (var ch = lid; ch < cp; ch += 128u) {{
        let bv = select(vec2(0.0), vec2(dwh_b[ch * 2u], dwh_b[ch * 2u + 1u]), has_bias);
        var anchor = vec2(0.0); var s1 = vec2(0.0); var s2 = vec2(0.0);
{spp_p1}        let mc = collapse_vec2_moments(anchor, s1, s2, out_len, inv_l);
        t_acc = chan_merge(t_acc, f32(2u * out_len), mc.x, mc.y);
      }}
    }}
    mv = moments128(t_acc.x, t_acc.y, t_acc.z, eps, lid);
  }}
  if (valid) {{
    let mean = mv.x;
    let rstd = mv.y;
    for (var ch = lid; ch < cp; ch += 128u) {{
      let bv = select(vec2(0.0), vec2(dwh_b[ch * 2u], dwh_b[ch * 2u + 1u]), has_bias);
      let scale = rstd * dwh_nw[ch];
      let bias = dwh_nb[ch] - mean * scale;
{spp_p2}    }}
  }}
}}

@group(0) @binding(0) var<storage, read> gph_x: array<u32>;
@group(0) @binding(1) var<storage, read> gph_p: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> gph_gv: array<vec2<u32>>;

@compute @workgroup_size(128)
fn dw_conv_norm_pair_h(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {{
  let o = wg.y * 65535u + wg.x;
  let valid = o < p.d;
  let in_len = p.a;
  let c = p.b;
  let cp = c / 2u;
  let kernel = p.c;
  let pad = kernel / 2u;
  let base = o * in_len * cp;
  let inv_l = 1.0 / f32(max(in_len, 1u));
  let eps = bitcast<f32>(p.e);
  let gw_off = 0u;
  let gnw_off = kernel * cp;
  let gnb_off = gnw_off + cp;
  let vw_off = gnb_off + cp;
  let vnw_off = vw_off + kernel * cp;
  let vnb_off = vnw_off + cp;

  var mg: vec2<f32>;
  var mv: vec2<f32>;
  if (cp == 128u) {{
    var mgc = vec2(0.0); var mvc = vec2(0.0);
    if (valid) {{
      let ch = lid;
      var ag = vec2(0.0); var sg1 = vec2(0.0); var sg2 = vec2(0.0);
      var av = vec2(0.0); var sv1 = vec2(0.0); var sv2 = vec2(0.0);
{pair_p1}      mgc = collapse_vec2_moments(ag, sg1, sg2, in_len, inv_l);
      mvc = collapse_vec2_moments(av, sv1, sv2, in_len, inv_l);
    }}
    let m4 = moments128_pair_eq(in_len, mgc.x, mgc.y, mvc.x, mvc.y, eps, lid);
    mg = m4.xy; mv = m4.zw;
  }} else {{
    var tg = vec3(0.0); var tv = vec3(0.0);
    if (valid) {{
      for (var ch = lid; ch < cp; ch += 128u) {{
        var ag = vec2(0.0); var sg1 = vec2(0.0); var sg2 = vec2(0.0);
        var av = vec2(0.0); var sv1 = vec2(0.0); var sv2 = vec2(0.0);
{pair_p1}        let mgc = collapse_vec2_moments(ag, sg1, sg2, in_len, inv_l);
        let mvc = collapse_vec2_moments(av, sv1, sv2, in_len, inv_l);
        tg = chan_merge(tg, f32(2u * in_len), mgc.x, mgc.y);
        tv = chan_merge(tv, f32(2u * in_len), mvc.x, mvc.y);
      }}
    }}
    mg = moments128(tg.x, tg.y, tg.z, eps, lid);
    mv = moments128(tv.x, tv.y, tv.z, eps, lid);
  }}
  if (valid) {{
    for (var ch = lid; ch < cp; ch += 128u) {{
      let scale_g = mg.y * gph_p[gnw_off + ch];
      let bias_g = gph_p[gnb_off + ch] - mg.x * scale_g;
      let scale_v = mv.y * gph_p[vnw_off + ch];
      let bias_v = gph_p[vnb_off + ch] - mv.x * scale_v;
{pair_p2}    }}
  }}
}}

@group(0) @binding(2) var<storage, read> imh_nw: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> imh_nb: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> imh_gv: array<vec2<u32>>;
{}{}",
    emit_dw_ims_h(
      "dw_conv_norm_ims_h",
      "@group(0) @binding(5) var<storage, read_write> imh_out: array<u32>;",
      &ims_p1,
      &ims_p2_h,
    ),
    emit_dw_ims_h(
      "dw_conv_norm_ims_h_f32",
      "@group(0) @binding(5) var<storage, read_write> imf_out: array<vec2<f32>>;",
      &ims_p1,
      &ims_p2_f32,
    ),
  )
}

fn emit_dw_ims_h(entry: &str, out_decl: &str, ims_p1: &str, ims_p2: &str) -> String {
  format!(
    "\
{out_decl}

@compute @workgroup_size(128)
fn {entry}(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {{
  let o = wg.y * 65535u + wg.x;
  let valid = o < p.e;
  let loc_len = p.a;
  let glo_len = p.b;
  let c = p.c;
  let cp = c / 2u;
  let kernel = p.d;
  let pad = kernel / 2u;
  let l_base = o * loc_len * cp;
  let g_base_h = o * glo_len * cp;
  let inv_l = 1.0 / f32(max(loc_len, 1u));
  let eps = bitcast<f32>(p.f);

  var mv: vec2<f32>;
  if (cp == 128u) {{
    var mc = vec2(0.0);
    if (valid) {{
      let ch = lid;
      var anchor = vec2(0.0); var s1 = vec2(0.0); var s2 = vec2(0.0);
{ims_p1}      mc = collapse_vec2_moments(anchor, s1, s2, loc_len, inv_l);
    }}
    mv = moments128_eq(loc_len, mc.x, mc.y, eps, lid);
  }} else {{
    var t_acc = vec3(0.0);
    if (valid) {{
      for (var ch = lid; ch < cp; ch += 128u) {{
        var anchor = vec2(0.0); var s1 = vec2(0.0); var s2 = vec2(0.0);
{ims_p1}        let mc = collapse_vec2_moments(anchor, s1, s2, loc_len, inv_l);
        t_acc = chan_merge(t_acc, f32(2u * loc_len), mc.x, mc.y);
      }}
    }}
    mv = moments128(t_acc.x, t_acc.y, t_acc.z, eps, lid);
  }}
  if (valid) {{
    let mean = mv.x;
    let rstd = mv.y;
    for (var ch = lid; ch < cp; ch += 128u) {{
      let scale = rstd * imh_nw[ch];
      let bias = imh_nb[ch] - mean * scale;
{ims_p2}    }}
  }}
}}
"
  )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TigerLnResKind {
  OutProj,
  Transpose,
  Inplace,
  Pack,
}

/// Generates `tiger.wgsl`'s four 64-thread (single Wave64) LayerNorm4D(eps=1e-5) + residual
/// kernels from one template while preserving exact binding layouts and entry-point names.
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

pub(in crate::gpu) fn tiger_source() -> String {
  let s256 = emit_reduce("sum256", 256, "red", ReduceOp::Sum, Reduction::Portable);
  let m256 = emit_reduce("max256", 256, "red", ReduceOp::Max, Reduction::Portable);
  let s64 = emit_reduce("sum64", 64, "red", ReduceOp::Sum, Reduction::Portable);
  let mom128 = emit_moments_fns(128);
  let mom256 = emit_moments_fns(256);
  let dw = emit_tiger_dw_kernels();
  let dw_h = emit_tiger_dw_h_kernels();
  let ln = [
    TigerLnResKind::OutProj,
    TigerLnResKind::Transpose,
    TigerLnResKind::Inplace,
    TigerLnResKind::Pack,
  ]
  .map(emit_tiger_ln_res);
  assemble(
    &[],
    &[
      PARAMS, TIGER_BODY, &mom128, &mom256, &s256, &m256, &s64, &dw, &dw_h, &ln[0], &ln[1], &ln[2],
      &ln[3],
    ],
  )
}
