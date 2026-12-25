// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Shared emitters for compact-lane indexing, F16 KV dot/accumulate loops, and split-attention
//! combine kernels.

/// Physical KV/state lane index of a compact row from a `bits`-wide active-lane bitmask.
pub(super) fn emit_lane_phys(bits: u32) -> String {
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

/// 8-wide unrolled F16 pair K dot product over workgroup `q_buf` (or paired `q0_buf`/`q1_buf`)
/// and storage `kv_buf`.
fn emit_kv_dot_k_impl(
  name: &str,
  q0_buf: &str,
  q1_buf: Option<&str>,
  kv_buf: &str,
  transposed: bool,
) -> String {
  use std::fmt::Write as _;
  let ret = if q1_buf.is_some() { "vec2<f32>" } else { "f32" };
  let (sig, idx) = if transposed {
    (format!("fn {name}(kp: u32, cols: u32, pairs: u32) -> {ret}"), " * cols")
  } else {
    (format!("fn {name}(kp: u32, pairs: u32) -> {ret}"), "")
  };
  let mut loads = String::new();
  let mut macs0 = String::new();
  let mut macs1 = String::new();
  for i in 0..8usize {
    let off = if i == 0 { "i".to_string() } else { format!("(i + {i}u)") };
    let _ = writeln!(loads, "    let kv{i} = unpack2x16float({kv_buf}[kp + {off}{idx}]);");
    let q0 = if i == 0 { "2u * i".to_string() } else { format!("2u * i + {}u", 2 * i) };
    let q1 = format!("2u * i + {}u", 2 * i + 1);
    let _ = writeln!(macs0, "    acc0 += {q0_buf}[{q0}] * kv{i}.x + {q0_buf}[{q1}] * kv{i}.y;");
    if let Some(q1_buf) = q1_buf {
      let _ = writeln!(macs1, "    acc1 += {q1_buf}[{q0}] * kv{i}.x + {q1_buf}[{q1}] * kv{i}.y;");
    }
  }
  if let Some(q1_buf) = q1_buf {
    format!(
      "{sig} {{\n\
  var acc0 = 0.0;\n\
  var acc1 = 0.0;\n\
  var i = 0u;\n\
  for (; i + 7u < pairs; i += 8u) {{\n\
{loads}{macs0}{macs1}  }}\n\
  for (; i < pairs; i++) {{\n\
    let k = unpack2x16float({kv_buf}[kp + i{idx}]);\n\
    acc0 += {q0_buf}[2u * i] * k.x + {q0_buf}[2u * i + 1u] * k.y;\n\
    acc1 += {q1_buf}[2u * i] * k.x + {q1_buf}[2u * i + 1u] * k.y;\n\
  }}\n\
  return vec2(acc0, acc1);\n\
}}\n"
    )
  } else {
    format!(
      "{sig} {{\n\
  var acc0 = 0.0;\n\
  var i = 0u;\n\
  for (; i + 7u < pairs; i += 8u) {{\n\
{loads}{macs0}  }}\n\
  for (; i < pairs; i++) {{\n\
    let k = unpack2x16float({kv_buf}[kp + i{idx}]);\n\
    acc0 += {q0_buf}[2u * i] * k.x + {q0_buf}[2u * i + 1u] * k.y;\n\
  }}\n\
  return acc0;\n\
}}\n"
    )
  }
}

/// 8-wide unrolled F16 pair K dot product over workgroup `q_buf` and storage `kv_buf`.
pub(super) fn emit_kv_dot_k(name: &str, q_buf: &str, kv_buf: &str, transposed: bool) -> String {
  emit_kv_dot_k_impl(name, q_buf, None, kv_buf, transposed)
}

/// Paired 8-wide unrolled F16 K dot product sharing each KV load across two query heads.
pub(super) fn emit_kv_dot_k_pair(
  name: &str,
  q0_buf: &str,
  q1_buf: &str,
  kv_buf: &str,
  transposed: bool,
) -> String {
  emit_kv_dot_k_impl(name, q0_buf, Some(q1_buf), kv_buf, transposed)
}

/// 4-wide unrolled F16 V weighted accumulation over workgroup scores `s0_buf` (or paired
/// `s0_buf`/`s1_buf`) and storage `kv_buf`.
fn emit_kv_v_acc_impl(name: &str, s0_buf: &str, s1_buf: Option<&str>, kv_buf: &str) -> String {
  if let Some(s1_buf) = s1_buf {
    format!(
      "fn {name}(vp: u32, v_stride: u32, g: u32, step: u32, n: u32) -> vec4<f32> {{\n\
  var o0 = vec2(0.0);\n\
  var o1 = vec2(0.0);\n\
  var j = g;\n\
  for (; j + 3u * step < n; j += 4u * step) {{\n\
    let w0 = unpack2x16float({kv_buf}[vp + j * v_stride]);\n\
    let w1 = unpack2x16float({kv_buf}[vp + (j + step) * v_stride]);\n\
    let w2 = unpack2x16float({kv_buf}[vp + (j + 2u * step) * v_stride]);\n\
    let w3 = unpack2x16float({kv_buf}[vp + (j + 3u * step) * v_stride]);\n\
    o0 += {s0_buf}[j] * w0 + {s0_buf}[j + step] * w1 + {s0_buf}[j + 2u * step] * w2 + {s0_buf}[j + 3u * step] * w3;\n\
    o1 += {s1_buf}[j] * w0 + {s1_buf}[j + step] * w1 + {s1_buf}[j + 2u * step] * w2 + {s1_buf}[j + 3u * step] * w3;\n\
  }}\n\
  for (; j < n; j += step) {{\n\
    let wv = unpack2x16float({kv_buf}[vp + j * v_stride]);\n\
    o0 += {s0_buf}[j] * wv;\n\
    o1 += {s1_buf}[j] * wv;\n\
  }}\n\
  return vec4(o0, o1);\n\
}}\n"
    )
  } else {
    format!(
      "fn {name}(vp: u32, v_stride: u32, g: u32, step: u32, n: u32) -> vec2<f32> {{\n\
  var o = vec2(0.0);\n\
  var j = g;\n\
  for (; j + 3u * step < n; j += 4u * step) {{\n\
    let w0 = unpack2x16float({kv_buf}[vp + j * v_stride]);\n\
    let w1 = unpack2x16float({kv_buf}[vp + (j + step) * v_stride]);\n\
    let w2 = unpack2x16float({kv_buf}[vp + (j + 2u * step) * v_stride]);\n\
    let w3 = unpack2x16float({kv_buf}[vp + (j + 3u * step) * v_stride]);\n\
    o += {s0_buf}[j] * w0 + {s0_buf}[j + step] * w1 + {s0_buf}[j + 2u * step] * w2 + {s0_buf}[j + 3u * step] * w3;\n\
  }}\n\
  for (; j < n; j += step) {{\n\
    o += {s0_buf}[j] * unpack2x16float({kv_buf}[vp + j * v_stride]);\n\
  }}\n\
  return o;\n\
}}\n"
    )
  }
}

/// 4-wide unrolled F16 V weighted accumulation over workgroup scores `s_buf` and storage `kv_buf`.
pub(super) fn emit_kv_v_acc(name: &str, s_buf: &str, kv_buf: &str) -> String {
  emit_kv_v_acc_impl(name, s_buf, None, kv_buf)
}

/// Paired 4-wide unrolled F16 V accumulation sharing each V load across two query heads.
pub(super) fn emit_kv_v_acc_pair(name: &str, s0_buf: &str, s1_buf: &str, kv_buf: &str) -> String {
  emit_kv_v_acc_impl(name, s0_buf, Some(s1_buf), kv_buf)
}

pub(super) struct CombineSpec<'a> {
  pub(super) entry: &'a str,
  pub(super) wg: u32,
  pub(super) reduce_fn: &'a str,
  pub(super) hd_expr: &'a str,
  pub(super) parts_expr: &'a str,
  pub(super) out_base_expr: &'a str,
  pub(super) gate_base_expr: Option<&'a str>,
  pub(super) active_mask_expr: Option<&'a str>,
  pub(super) has_p1_and_gt256: bool,
  pub(super) check_wc_pos: bool,
}

pub(super) fn emit_combine_decls(with_gate: bool) -> &'static str {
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

pub(super) fn emit_combine(spec: &CombineSpec<'_>) -> String {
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
