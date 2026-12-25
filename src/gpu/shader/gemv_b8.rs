// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Template emitter for the 8-row unrolled `gemv_b8*` kernels in `gemm.wgsl`.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum B8Kind {
  Plain,
  Rms,
  RmsSwiGlu,
}

/// Generates one of the 8-row unrolled `gemv_b8*` kernels from a single template so LDS staging,
/// `load_w8` unpacking, and lane-0..7 reduction stay in lockstep across all three entry points.
pub(super) fn emit_gemv_b8(kind: B8Kind) -> String {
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
