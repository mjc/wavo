// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Template emitters for `tiger.wgsl`'s repeated depthwise Conv1d + GlobLN loops and its four
//! 64-thread LayerNorm4D(eps=1e-5) + residual kernels.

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
  bias: Option<&'a str>,
  has_k1: bool,
  has_s2: bool,
  action: &'a str,
}

fn emit_dw_k5_weights(out: &mut String, pad: &str, w_buf: &str, w_off: &str, pfx: &str) {
  use std::fmt::Write as _;
  let off = if w_off.is_empty() { String::new() } else { format!("{w_off} + ") };
  let _ = writeln!(out, "{pad}let {pfx}0 = {w_buf}[{off}ch];");
  let _ = writeln!(out, "{pad}let {pfx}1 = {w_buf}[{off}c + ch];");
  for t in 2..5u32 {
    let _ = writeln!(out, "{pad}let {pfx}{t} = {w_buf}[{off}{t}u * c + ch];");
  }
}

fn dw_k5_sum(bias: Option<&str>, pfx: &str) -> String {
  let lead = match bias {
    Some(b) => format!("{b} + "),
    None => String::new(),
  };
  format!("{lead}{pfx}0 * x0 + {pfx}1 * x1 + {pfx}2 * x2 + {pfx}3 * x3 + {pfx}4 * x4")
}

/// Emits a specialized depthwise Conv1d channel loop (`k=1`, `k=5/s=1`, optional `k=5/s=2`, and
/// generic fallback). `action` receives `v` (and `lo`, `c`, `ch`) in scope.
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
    bias,
    has_k1,
    has_s2,
    action,
  } = *spec;
  let off = if w_off.is_empty() { String::new() } else { format!("{w_off} + ") };
  let mut out = String::with_capacity(1024);
  let mut kw = "if";
  if has_k1 {
    let k1_cond = if has_s2 { "kernel == 1u && stride == 1u" } else { "kernel == 1u" };
    let v_expr = match bias {
      Some(b) => format!("w0 * {in_buf}[{in_base} + lo * c + ch] + {b}"),
      None => format!("w0 * {in_buf}[{in_base} + lo * c + ch]"),
    };
    let _ = writeln!(
      out,
      "{pad}{kw} ({k1_cond}) {{\n\
{pad}  let w0 = {w_buf}[{off}ch];\n\
{pad}  for (var lo = 0u; lo < {out_len}; lo++) {{\n\
{pad}    let v = {v_expr};\n\
{pad}    {action}\n\
{pad}  }}"
    );
    kw = "} else if";
  }
  let k5_cond = if has_s2 { "kernel == 5u && stride == 1u" } else { "kernel == 5u" };
  let sum5 = dw_k5_sum(bias, "w");
  let ip = format!("{pad}  ");
  let _ = writeln!(out, "{pad}{kw} ({k5_cond}) {{");
  emit_dw_k5_weights(&mut out, &ip, w_buf, w_off, "w");
  let _ = writeln!(
    out,
    "{ip}var x0 = 0.0;\n\
{ip}var x1 = 0.0;\n\
{ip}var x2 = {in_buf}[{in_base} + ch];\n\
{ip}var x3 = select(0.0, {in_buf}[{in_base} + c + ch], {in_len} > 1u);\n\
{ip}for (var lo = 0u; lo < {out_len}; lo++) {{\n\
{ip}  let x4 = select(0.0, {in_buf}[{in_base} + (lo + 2u) * c + ch], lo + 2u < {in_len});\n\
{ip}  let v = {sum5};\n\
{ip}  {action}\n\
{ip}  x0 = x1;\n\
{ip}  x1 = x2;\n\
{ip}  x2 = x3;\n\
{ip}  x3 = x4;\n\
{ip}}}"
  );
  if has_s2 {
    let _ = writeln!(out, "{pad}}} else if (kernel == 5u && stride == 2u) {{");
    emit_dw_k5_weights(&mut out, &ip, w_buf, w_off, "w");
    let _ = writeln!(
      out,
      "{ip}var x0 = 0.0;\n\
{ip}var x1 = 0.0;\n\
{ip}var x2 = {in_buf}[{in_base} + ch];\n\
{ip}for (var lo = 0u; lo < {out_len}; lo++) {{\n\
{ip}  let i3 = lo * 2u + 1u;\n\
{ip}  let i4 = lo * 2u + 2u;\n\
{ip}  let x3 = select(0.0, {in_buf}[{in_base} + i3 * c + ch], i3 < {in_len});\n\
{ip}  let x4 = select(0.0, {in_buf}[{in_base} + i4 * c + ch], i4 < {in_len});\n\
{ip}  let v = {sum5};\n\
{ip}  {action}\n\
{ip}  x0 = x2;\n\
{ip}  x1 = x3;\n\
{ip}  x2 = x4;\n\
{ip}}}"
    );
  }
  let init_v = bias.unwrap_or("0.0");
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
{ip}      v += {w_buf}[{off}kk * c + ch] * {in_buf}[{in_base} + u32(li) * c + ch];\n\
{ip}    }}\n\
{ip}  }}\n\
{ip}  {action}\n\
{ip}}}\n\
{pad}}}"
  );
  out
}

/// Emits a paired gate+val depthwise Conv1d loop sharing loads over `gp_x` (`k=1`, `k=5`, generic).
fn emit_dw_pair_loop(pad: &str, action: &str) -> String {
  use std::fmt::Write as _;
  let ip = format!("{pad}  ");
  let sum_g = dw_k5_sum(None, "gw");
  let sum_v = dw_k5_sum(None, "vw");
  let mut out = String::with_capacity(1024);
  let _ = writeln!(
    out,
    "{pad}if (kernel == 1u) {{\n\
{ip}let gw0 = gp_p[gw_off + ch];\n\
{ip}let vw0 = gp_p[vw_off + ch];\n\
{ip}for (var lo = 0u; lo < in_len; lo++) {{\n\
{ip}  let x = gp_x[base + lo * c + ch];\n\
{ip}  let vg = gw0 * x;\n\
{ip}  let vv = vw0 * x;\n\
{ip}  {action}\n\
{ip}}}\n\
{pad}}} else if (kernel == 5u) {{"
  );
  emit_dw_k5_weights(&mut out, &ip, "gp_p", "gw_off", "gw");
  emit_dw_k5_weights(&mut out, &ip, "gp_p", "vw_off", "vw");
  let _ = writeln!(
    out,
    "{ip}var x0 = 0.0;\n\
{ip}var x1 = 0.0;\n\
{ip}var x2 = gp_x[base + ch];\n\
{ip}var x3 = select(0.0, gp_x[base + c + ch], in_len > 1u);\n\
{ip}for (var lo = 0u; lo < in_len; lo++) {{\n\
{ip}  let x4 = select(0.0, gp_x[base + (lo + 2u) * c + ch], lo + 2u < in_len);\n\
{ip}  let vg = {sum_g};\n\
{ip}  let vv = {sum_v};\n\
{ip}  {action}\n\
{ip}  x0 = x1;\n\
{ip}  x1 = x2;\n\
{ip}  x2 = x3;\n\
{ip}  x3 = x4;\n\
{ip}}}\n\
{pad}}} else {{\n\
{ip}for (var lo = 0u; lo < in_len; lo++) {{\n\
{ip}  var vg = 0.0;\n\
{ip}  var vv = 0.0;\n\
{ip}  let base_i = i32(lo) - i32(pad);\n\
{ip}  for (var kk = 0u; kk < kernel; kk++) {{\n\
{ip}    let li = base_i + i32(kk);\n\
{ip}    if (li >= 0 && u32(li) < in_len) {{\n\
{ip}      let x = gp_x[base + u32(li) * c + ch];\n\
{ip}      vg += gp_p[gw_off + kk * c + ch] * x;\n\
{ip}      vv += gp_p[vw_off + kk * c + ch] * x;\n\
{ip}    }}\n\
{ip}  }}\n\
{ip}  {action}\n\
{ip}}}\n\
{pad}}}"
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
    bias: Some("bv"),
    has_k1: true,
    has_s2: true,
    action: "acc = shifted_step(acc, v, lo);",
  });
  let skip_loop = emit_dw_loop(&DwLoopSpec {
    pad: "      ",
    in_buf: "dw_x",
    w_buf: "dw_w",
    w_off: "",
    in_base: "in_base",
    in_len: "in_len",
    out_len: "out_len",
    bias: Some("bv"),
    has_k1: false,
    has_s2: false,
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
    bias: Some("bv"),
    has_k1: true,
    has_s2: true,
    action: "let y = v * scale + bias; dw_out[out_base + lo * c + ch] = select(y, sigmoid_safe(y), do_sig);",
  });
  let pair_pass1 = emit_dw_pair_loop(
    "      ",
    "sg_acc = shifted_step(sg_acc, vg, lo); sv_acc = shifted_step(sv_acc, vv, lo);",
  );
  let pair_pass2 = emit_dw_pair_loop(
    "      ",
    "let idx = base + lo * c + ch; gp_g[idx] = sigmoid_safe(vg * scale_g + bias_g); gp_v[idx] = vv * scale_v + bias_v;",
  );
  let ims_loop = emit_dw_loop(&DwLoopSpec {
    pad: "      ",
    in_buf: "dw_x",
    w_buf: "dw_w",
    w_off: "",
    in_base: "l_base",
    in_len: "loc_len",
    out_len: "loc_len",
    bias: None,
    has_k1: true,
    has_s2: false,
    action: "let src_i = min((lo * glo_len) / loc_len, glo_len - 1u); let l_idx = l_base + lo * c + ch; let g_idx = g_base + src_i * c + ch; im_out[l_idx] = (v * scale + bias) * im_gate[g_idx] + im_val[g_idx];",
  });
  format!(
    "\
// Depthwise Conv1d (k=1|5, stride=1|2, pad=k/2, weight [kernel, c]) + optional GlobLN +
// optional sigmoid / ReLU, one sequence per workgroup.
// Two-pass shifted-moment computation writes dw_out exactly once (no intermediate write/read).
// a: in_len, b: c, c: stride | (kernel << 4) | (has_bias << 8) | (sigmoid << 9) |
//    (relu << 10) | (skip_norm << 11), d: other_len, e: eps bits.
// Grid: (other.min(65535), ceil(other / 65535), 1).

@group(0) @binding(0) var<storage, read> dw_x: array<f32>;
@group(0) @binding(1) var<storage, read> dw_w: array<f32>;
@group(0) @binding(2) var<storage, read> dw_b: array<f32>;
@group(0) @binding(3) var<storage, read> dw_nw: array<f32>;
@group(0) @binding(4) var<storage, read> dw_nb: array<f32>;
@group(0) @binding(5) var<storage, read_write> dw_out: array<f32>;

// Shifted (anchor, sum, sum_sq) over one channel's depthwise conv1d output; touches only `dw_x`
// and `dw_w` so `dw_conv_norm` and `dw_conv_norm_ims` share it with no binding overlap.
fn dw_pass1_stats(
  in_base: u32,
  in_len: u32,
  out_len: u32,
  c: u32,
  ch: u32,
  kernel: u32,
  stride: u32,
  bv: f32,
) -> vec3<f32> {{
  let pad = kernel / 2u;
  var acc = vec3(0.0);
{pass1_loop}  return acc;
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
  let inv_l = 1.0 / f32(max(out_len, 1u));

  // skip_norm is uniform across the workgroup (from immediate p.c).
  if (skip_norm) {{
    if (!valid) {{
      return;
    }}
    for (var ch = lid; ch < c; ch += 256u) {{
      let bv = select(0.0, dw_b[ch], has_bias);
{skip_loop}    }}
    return;
  }}

  var t_acc = vec3(0.0);
  if (valid) {{
    for (var ch = lid; ch < c; ch += 256u) {{
      let bv = select(0.0, dw_b[ch], has_bias);
      let s_acc = dw_pass1_stats(in_base, in_len, out_len, c, ch, kernel, stride, bv);
      t_acc = chan_push_shifted(t_acc, s_acc, out_len, inv_l);
    }}
  }}

  let mv = moments256(t_acc.x, t_acc.y, t_acc.z, bitcast<f32>(p.e), lid);
  let mean = mv.x;
  let rstd = mv.y;

  if (valid) {{
    for (var ch = lid; ch < c; ch += 256u) {{
      let bv = select(0.0, dw_b[ch], has_bias);
      let scale = rstd * dw_nw[ch];
      let bias = dw_nb[ch] - mean * scale;
{norm_loop}    }}
  }}
}}

// Fused IMS gate + val depthwise conv (no bias, stride=1, k=1|5) + GlobLN + sigmoid(gate).
// Params layout: [gate_w(k*c), gate_nw(c), gate_nb(c), val_w(k*c), val_nw(c), val_nb(c)].
// a: in_len, b: c, c: kernel, d: other_len, e: eps bits.
// Grid: (other.min(65535), ceil(other / 65535), 1).

@group(0) @binding(0) var<storage, read> gp_x: array<f32>;
@group(0) @binding(1) var<storage, read> gp_p: array<f32>;
@group(0) @binding(2) var<storage, read_write> gp_g: array<f32>;
@group(0) @binding(3) var<storage, read_write> gp_v: array<f32>;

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

  let gw_off = 0u;
  let gnw_off = kernel * c;
  let gnb_off = gnw_off + c;
  let vw_off = gnb_off + c;
  let vnw_off = vw_off + kernel * c;
  let vnb_off = vnw_off + c;

  var tg_acc = vec3(0.0);
  var tv_acc = vec3(0.0);
  if (valid) {{
    for (var ch = lid; ch < c; ch += 256u) {{
      var sg_acc = vec3(0.0);
      var sv_acc = vec3(0.0);
{pair_pass1}      tg_acc = chan_push_shifted(tg_acc, sg_acc, in_len, inv_l);
      tv_acc = chan_push_shifted(tv_acc, sv_acc, in_len, inv_l);
    }}
  }}

  let eps = bitcast<f32>(p.e);
  let mg = moments256(tg_acc.x, tg_acc.y, tg_acc.z, eps, lid);
  let mv = moments256(tv_acc.x, tv_acc.y, tv_acc.z, eps, lid);

  if (valid) {{
    for (var ch = lid; ch < c; ch += 256u) {{
      let scale_g = mg.y * gp_p[gnw_off + ch];
      let bias_g = gp_p[gnb_off + ch] - mg.x * scale_g;
      let scale_v = mv.y * gp_p[vnw_off + ch];
      let bias_v = gp_p[vnb_off + ch] - mv.x * scale_v;
{pair_pass2}    }}
  }}
}}

// Fused IMS local depthwise conv (no bias, stride=1, k=1|5) + GlobLN + nearest-upsampled
// gate * normed + val. Bindings 0 and 1 reuse `dw_x` and `dw_w`.
// a: local_len, b: global_len, c: c, d: kernel, e: other_len, f: eps bits.
// Grid: (other.min(65535), ceil(other / 65535), 1).

@group(0) @binding(2) var<storage, read> im_nw: array<f32>;
@group(0) @binding(3) var<storage, read> im_nb: array<f32>;
@group(0) @binding(4) var<storage, read> im_gate: array<f32>;
@group(0) @binding(5) var<storage, read> im_val: array<f32>;
@group(0) @binding(6) var<storage, read_write> im_out: array<f32>;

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

  var t_acc = vec3(0.0);
  if (valid) {{
    for (var ch = lid; ch < c; ch += 256u) {{
      let s_acc = dw_pass1_stats(l_base, loc_len, loc_len, c, ch, kernel, 1u, 0.0);
      t_acc = chan_push_shifted(t_acc, s_acc, loc_len, inv_l);
    }}
  }}

  let mv = moments256(t_acc.x, t_acc.y, t_acc.z, bitcast<f32>(p.f), lid);
  let mean = mv.x;
  let rstd = mv.y;

  if (valid) {{
    for (var ch = lid; ch < c; ch += 256u) {{
      let scale = rstd * im_nw[ch];
      let bias = im_nb[ch] - mean * scale;
{ims_loop}    }}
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

pub(in crate::gpu) fn tiger_source() -> String {
  let s256 = emit_reduce("sum256", 256, "red", ReduceOp::Sum, Reduction::Portable);
  let m256 = emit_reduce("max256", 256, "red", ReduceOp::Max, Reduction::Portable);
  let s64 = emit_reduce("sum64", 64, "red", ReduceOp::Sum, Reduction::Portable);
  let dw = emit_tiger_dw_kernels();
  let ln = [
    TigerLnResKind::OutProj,
    TigerLnResKind::Transpose,
    TigerLnResKind::Inplace,
    TigerLnResKind::Pack,
  ]
  .map(emit_tiger_ln_res);
  assemble(&[], &[PARAMS, TIGER_BODY, &s256, &m256, &s64, &dw, &ln[0], &ln[1], &ln[2], &ln[3]])
}
