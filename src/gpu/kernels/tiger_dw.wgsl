// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

// @section tiger_dw_h_conv
// Shared packed F16x2 depthwise Conv1d passes (k=1, branchless k=5/s=1, k=5/s=2, generic).
// Callers supply `dw_h_store(lo, v, ctx)` in their kernel body.

struct DwHOut {
  out_base: u32,
  out_len: u32,
  cp: u32,
  ch: u32,
  scale: vec2<f32>,
  bias: vec2<f32>,
  do_sig: u32,
  glo_len: u32,
  g_base_h: u32,
}

fn dw_h_stats(
  in_base: u32,
  in_len: u32,
  out_len: u32,
  cp: u32,
  ch: u32,
  kernel: u32,
  stride: u32,
  pad: u32,
  bv: vec2<f32>,
  inv_l: f32,
) -> vec2<f32> {
  var anchor = vec2(0.0);
  var s1 = vec2(0.0);
  var s2 = vec2(0.0);
  if (kernel == 1u && stride == 1u) {
    let w0 = dw_w[ch];
    for (var lo = 0u; lo < out_len; lo++) {
      let v = w0 * unpack2x16float(dw_x[in_base + lo * cp + ch]) + bv;
      if (lo == 0u) { anchor = v; } else { let d = v - anchor; s1 += d; s2 += d * d; }
    }
  } else if (kernel == 5u && stride == 1u) {
    let w0 = dw_w[ch];
    let w1 = dw_w[cp + ch];
    let w2 = dw_w[2u * cp + ch];
    let w3 = dw_w[3u * cp + ch];
    let w4 = dw_w[4u * cp + ch];
    var x0 = vec2(0.0);
    var x1 = vec2(0.0);
    var x2 = unpack2x16float(dw_x[in_base + ch]);
    if (in_len >= 5u) {
      var x3 = unpack2x16float(dw_x[in_base + cp + ch]);
      var x4 = unpack2x16float(dw_x[in_base + 2u * cp + ch]);
      {
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        anchor = v;
      }
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      x4 = unpack2x16float(dw_x[in_base + 3u * cp + ch]);
      {
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        let d = v - anchor; s1 += d; s2 += d * d;
      }
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      let mid_end = in_len - 2u;
      for (var lo = 2u; lo < mid_end; lo++) {
        x4 = unpack2x16float(dw_x[in_base + (lo + 2u) * cp + ch]);
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        let d = v - anchor; s1 += d; s2 += d * d;
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
      x4 = vec2(0.0);
      {
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        let d = v - anchor; s1 += d; s2 += d * d;
      }
      x0 = x1; x1 = x2; x2 = x3; x3 = vec2(0.0);
      {
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        let d = v - anchor; s1 += d; s2 += d * d;
      }
    } else {
      var x3 = select(vec2(0.0), unpack2x16float(dw_x[in_base + cp + ch]), in_len > 1u);
      for (var lo = 0u; lo < out_len; lo++) {
        let x4 = select(vec2(0.0), unpack2x16float(dw_x[in_base + (lo + 2u) * cp + ch]), lo + 2u < in_len);
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        if (lo == 0u) { anchor = v; } else { let d = v - anchor; s1 += d; s2 += d * d; }
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
    }
  } else if (kernel == 5u && stride == 2u) {
    let w0 = dw_w[ch];
    let w1 = dw_w[cp + ch];
    let w2 = dw_w[2u * cp + ch];
    let w3 = dw_w[3u * cp + ch];
    let w4 = dw_w[4u * cp + ch];
    var x0 = vec2(0.0);
    var x1 = vec2(0.0);
    var x2 = unpack2x16float(dw_x[in_base + ch]);
    for (var lo = 0u; lo < out_len; lo++) {
      let i3 = lo * 2u + 1u;
      let i4 = lo * 2u + 2u;
      let x3 = select(vec2(0.0), unpack2x16float(dw_x[in_base + i3 * cp + ch]), i3 < in_len);
      let x4 = select(vec2(0.0), unpack2x16float(dw_x[in_base + i4 * cp + ch]), i4 < in_len);
      let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
      if (lo == 0u) { anchor = v; } else { let d = v - anchor; s1 += d; s2 += d * d; }
      x0 = x2; x1 = x3; x2 = x4;
    }
  } else {
    for (var lo = 0u; lo < out_len; lo++) {
      var v = bv;
      let base_i = i32(lo * stride) - i32(pad);
      for (var kk = 0u; kk < kernel; kk++) {
        let li = base_i + i32(kk);
        if (li >= 0 && u32(li) < in_len) {
          v += dw_w[kk * cp + ch] * unpack2x16float(dw_x[in_base + u32(li) * cp + ch]);
        }
      }
      if (lo == 0u) { anchor = v; } else { let d = v - anchor; s1 += d; s2 += d * d; }
    }
  }
  return collapse_vec2_moments(anchor, s1, s2, out_len, inv_l);
}

fn dw_h_apply(
  in_base: u32,
  in_len: u32,
  kernel: u32,
  stride: u32,
  pad: u32,
  bv: vec2<f32>,
  ctx: DwHOut,
) {
  let cp = ctx.cp;
  let ch = ctx.ch;
  let out_len = ctx.out_len;
  if (kernel == 1u && stride == 1u) {
    let w0 = dw_w[ch];
    for (var lo = 0u; lo < out_len; lo++) {
      dw_h_store(lo, w0 * unpack2x16float(dw_x[in_base + lo * cp + ch]) + bv, ctx);
    }
  } else if (kernel == 5u && stride == 1u) {
    let w0 = dw_w[ch];
    let w1 = dw_w[cp + ch];
    let w2 = dw_w[2u * cp + ch];
    let w3 = dw_w[3u * cp + ch];
    let w4 = dw_w[4u * cp + ch];
    var x0 = vec2(0.0);
    var x1 = vec2(0.0);
    var x2 = unpack2x16float(dw_x[in_base + ch]);
    if (in_len >= 5u) {
      var x3 = unpack2x16float(dw_x[in_base + cp + ch]);
      var x4 = unpack2x16float(dw_x[in_base + 2u * cp + ch]);
      dw_h_store(0u, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, ctx);
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      x4 = unpack2x16float(dw_x[in_base + 3u * cp + ch]);
      dw_h_store(1u, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, ctx);
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      let mid_end = in_len - 2u;
      for (var lo = 2u; lo < mid_end; lo++) {
        x4 = unpack2x16float(dw_x[in_base + (lo + 2u) * cp + ch]);
        dw_h_store(lo, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, ctx);
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
      x4 = vec2(0.0);
      dw_h_store(mid_end, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, ctx);
      x0 = x1; x1 = x2; x2 = x3; x3 = vec2(0.0);
      dw_h_store(mid_end + 1u, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, ctx);
    } else {
      var x3 = select(vec2(0.0), unpack2x16float(dw_x[in_base + cp + ch]), in_len > 1u);
      for (var lo = 0u; lo < out_len; lo++) {
        let x4 = select(vec2(0.0), unpack2x16float(dw_x[in_base + (lo + 2u) * cp + ch]), lo + 2u < in_len);
        dw_h_store(lo, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, ctx);
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
    }
  } else if (kernel == 5u && stride == 2u) {
    let w0 = dw_w[ch];
    let w1 = dw_w[cp + ch];
    let w2 = dw_w[2u * cp + ch];
    let w3 = dw_w[3u * cp + ch];
    let w4 = dw_w[4u * cp + ch];
    var x0 = vec2(0.0);
    var x1 = vec2(0.0);
    var x2 = unpack2x16float(dw_x[in_base + ch]);
    for (var lo = 0u; lo < out_len; lo++) {
      let i3 = lo * 2u + 1u;
      let i4 = lo * 2u + 2u;
      let x3 = select(vec2(0.0), unpack2x16float(dw_x[in_base + i3 * cp + ch]), i3 < in_len);
      let x4 = select(vec2(0.0), unpack2x16float(dw_x[in_base + i4 * cp + ch]), i4 < in_len);
      dw_h_store(lo, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, ctx);
      x0 = x2; x1 = x3; x2 = x4;
    }
  } else {
    for (var lo = 0u; lo < out_len; lo++) {
      var v = bv;
      let base_i = i32(lo * stride) - i32(pad);
      for (var kk = 0u; kk < kernel; kk++) {
        let li = base_i + i32(kk);
        if (li >= 0 && u32(li) < in_len) {
          v += dw_w[kk * cp + ch] * unpack2x16float(dw_x[in_base + u32(li) * cp + ch]);
        }
      }
      dw_h_store(lo, v, ctx);
    }
  }
}

// @section tiger_dw_pair_io_f32
// F32 I/O and store helpers for `tiger_dw_conv_norm_pair.wgsl`.

alias PairVal = f32;
const PAIR_ZERO: PairVal = 0.0;
const PAIR_EQ_CH: u32 = 256u;
const PAIR_LANES: u32 = 1u;
fn pair_chans(c: u32) -> u32 { return c; }
fn pair_load_x(idx: u32) -> PairVal { return gp_x[idx]; }
fn pair_load_p(idx: u32) -> PairVal { return gp_p[idx]; }
fn pair_collapse(
  ag: PairVal,
  sg1: PairVal,
  sg2: PairVal,
  av: PairVal,
  sv1: PairVal,
  sv2: PairVal,
  in_len: u32,
  inv_l: f32,
) -> vec4<f32> {
  return vec4(
    ag + sg1 * inv_l,
    max(sg2 - sg1 * sg1 * inv_l, 0.0),
    av + sv1 * inv_l,
    max(sv2 - sv1 * sv1 * inv_l, 0.0),
  );
}
fn pair_store(
  idx: u32,
  vg: PairVal,
  vv: PairVal,
  scale_g: PairVal,
  bias_g: PairVal,
  scale_v: PairVal,
  bias_v: PairVal,
) {
  gp_gv[idx] = pack_f16x2(vec2(sigmoid_safe(vg * scale_g + bias_g), vv * scale_v + bias_v));
}

// @section tiger_dw_pair_io_h
// Packed F16x2 I/O and store helpers for `tiger_dw_conv_norm_pair.wgsl`.

alias PairVal = vec2<f32>;
const PAIR_ZERO: PairVal = vec2(0.0);
const PAIR_EQ_CH: u32 = 128u;
const PAIR_LANES: u32 = 2u;
fn pair_chans(c: u32) -> u32 { return c / 2u; }
fn pair_load_x(idx: u32) -> PairVal { return unpack2x16float(gph_x[idx]); }
fn pair_load_p(idx: u32) -> PairVal { return gph_p[idx]; }
fn pair_collapse(
  ag: PairVal,
  sg1: PairVal,
  sg2: PairVal,
  av: PairVal,
  sv1: PairVal,
  sv2: PairVal,
  in_len: u32,
  inv_l: f32,
) -> vec4<f32> {
  return vec4(
    collapse_vec2_moments(ag, sg1, sg2, in_len, inv_l),
    collapse_vec2_moments(av, sv1, sv2, in_len, inv_l),
  );
}
fn pair_store(
  idx: u32,
  vg: PairVal,
  vv: PairVal,
  scale_g: PairVal,
  bias_g: PairVal,
  scale_v: PairVal,
  bias_v: PairVal,
) {
  let g = sigmoid_vec2(vg * scale_g + bias_g);
  let v = vv * scale_v + bias_v;
  gph_gv[idx] = vec2(pack_f16x2(vec2(g.x, v.x)), pack_f16x2(vec2(g.y, v.y)));
}

// @section tiger_dw_conv_norm
// F32 depthwise Conv1d + optional GlobLN (skip_norm F32 path used by globalatt.dw).

fn dw_f32_pass1(
  in_base: u32,
  in_len: u32,
  out_len: u32,
  c: u32,
  ch: u32,
  kernel: u32,
  stride: u32,
  pad: u32,
  bv: f32,
) -> vec3<f32> {
  var anchor = 0.0;
  var s1 = 0.0;
  var s2 = 0.0;
  if (kernel == 1u && stride == 1u) {
    let w0 = dw_w[ch];
    for (var lo = 0u; lo < out_len; lo++) {
      let v = w0 * dw_x[in_base + lo * c + ch] + bv;
      if (lo == 0u) { anchor = v; } else { let d = v - anchor; s1 += d; s2 += d * d; }
    }
  } else if (kernel == 5u && stride == 1u) {
    let w0 = dw_w[ch];
    let w1 = dw_w[c + ch];
    let w2 = dw_w[2u * c + ch];
    let w3 = dw_w[3u * c + ch];
    let w4 = dw_w[4u * c + ch];
    var x0 = 0.0;
    var x1 = 0.0;
    var x2 = dw_x[in_base + ch];
    if (in_len >= 5u) {
      var x3 = dw_x[in_base + c + ch];
      var x4 = dw_x[in_base + 2u * c + ch];
      anchor = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      x4 = dw_x[in_base + 3u * c + ch];
      {
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        let d = v - anchor; s1 += d; s2 += d * d;
      }
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      let mid_end = in_len - 2u;
      for (var lo = 2u; lo < mid_end; lo++) {
        x4 = dw_x[in_base + (lo + 2u) * c + ch];
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        let d = v - anchor; s1 += d; s2 += d * d;
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
      x4 = 0.0;
      {
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        let d = v - anchor; s1 += d; s2 += d * d;
      }
      x0 = x1; x1 = x2; x2 = x3; x3 = 0.0;
      {
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        let d = v - anchor; s1 += d; s2 += d * d;
      }
    } else {
      var x3 = select(0.0, dw_x[in_base + c + ch], in_len > 1u);
      for (var lo = 0u; lo < out_len; lo++) {
        let x4 = select(0.0, dw_x[in_base + (lo + 2u) * c + ch], lo + 2u < in_len);
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        if (lo == 0u) { anchor = v; } else { let d = v - anchor; s1 += d; s2 += d * d; }
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
    }
  } else if (kernel == 5u && stride == 2u) {
    let w0 = dw_w[ch];
    let w1 = dw_w[c + ch];
    let w2 = dw_w[2u * c + ch];
    let w3 = dw_w[3u * c + ch];
    let w4 = dw_w[4u * c + ch];
    var x0 = 0.0;
    var x1 = 0.0;
    var x2 = dw_x[in_base + ch];
    for (var lo = 0u; lo < out_len; lo++) {
      let i3 = lo * 2u + 1u;
      let i4 = lo * 2u + 2u;
      let x3 = select(0.0, dw_x[in_base + i3 * c + ch], i3 < in_len);
      let x4 = select(0.0, dw_x[in_base + i4 * c + ch], i4 < in_len);
      let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
      if (lo == 0u) { anchor = v; } else { let d = v - anchor; s1 += d; s2 += d * d; }
      x0 = x2; x1 = x3; x2 = x4;
    }
  } else {
    for (var lo = 0u; lo < out_len; lo++) {
      var v = bv;
      let base_i = i32(lo * stride) - i32(pad);
      for (var kk = 0u; kk < kernel; kk++) {
        let li = base_i + i32(kk);
        if (li >= 0 && u32(li) < in_len) {
          v += dw_w[kk * c + ch] * dw_x[in_base + u32(li) * c + ch];
        }
      }
      if (lo == 0u) { anchor = v; } else { let d = v - anchor; s1 += d; s2 += d * d; }
    }
  }
  return vec3(anchor, s1, s2);
}

fn dw_f32_store(
  idx: u32,
  v: f32,
  scale: f32,
  bias: f32,
  skip_norm: bool,
  do_relu: bool,
  do_sig: bool,
) {
  if (skip_norm) {
    dw_out[idx] = select(v, max(v, 0.0), do_relu);
  } else {
    let y = v * scale + bias;
    dw_out[idx] = select(y, sigmoid_safe(y), do_sig);
  }
}

fn dw_f32_apply(
  in_base: u32,
  out_base: u32,
  in_len: u32,
  out_len: u32,
  c: u32,
  ch: u32,
  kernel: u32,
  stride: u32,
  pad: u32,
  bv: f32,
  scale: f32,
  bias: f32,
  skip_norm: bool,
  do_relu: bool,
  do_sig: bool,
) {
  if (kernel == 1u && stride == 1u) {
    let w0 = dw_w[ch];
    for (var lo = 0u; lo < out_len; lo++) {
      let v = w0 * dw_x[in_base + lo * c + ch] + bv;
      dw_f32_store(out_base + lo * c + ch, v, scale, bias, skip_norm, do_relu, do_sig);
    }
  } else if (kernel == 5u && stride == 1u) {
    let w0 = dw_w[ch];
    let w1 = dw_w[c + ch];
    let w2 = dw_w[2u * c + ch];
    let w3 = dw_w[3u * c + ch];
    let w4 = dw_w[4u * c + ch];
    var x0 = 0.0;
    var x1 = 0.0;
    var x2 = dw_x[in_base + ch];
    if (in_len >= 5u) {
      var x3 = dw_x[in_base + c + ch];
      var x4 = dw_x[in_base + 2u * c + ch];
      dw_f32_store(out_base + ch, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, scale, bias, skip_norm, do_relu, do_sig);
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      x4 = dw_x[in_base + 3u * c + ch];
      dw_f32_store(out_base + c + ch, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, scale, bias, skip_norm, do_relu, do_sig);
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      let mid_end = in_len - 2u;
      for (var lo = 2u; lo < mid_end; lo++) {
        x4 = dw_x[in_base + (lo + 2u) * c + ch];
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        dw_f32_store(out_base + lo * c + ch, v, scale, bias, skip_norm, do_relu, do_sig);
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
      x4 = 0.0;
      dw_f32_store(out_base + mid_end * c + ch, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, scale, bias, skip_norm, do_relu, do_sig);
      x0 = x1; x1 = x2; x2 = x3; x3 = 0.0;
      dw_f32_store(out_base + (mid_end + 1u) * c + ch, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, scale, bias, skip_norm, do_relu, do_sig);
    } else {
      var x3 = select(0.0, dw_x[in_base + c + ch], in_len > 1u);
      for (var lo = 0u; lo < out_len; lo++) {
        let x4 = select(0.0, dw_x[in_base + (lo + 2u) * c + ch], lo + 2u < in_len);
        let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
        dw_f32_store(out_base + lo * c + ch, v, scale, bias, skip_norm, do_relu, do_sig);
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
    }
  } else if (kernel == 5u && stride == 2u) {
    let w0 = dw_w[ch];
    let w1 = dw_w[c + ch];
    let w2 = dw_w[2u * c + ch];
    let w3 = dw_w[3u * c + ch];
    let w4 = dw_w[4u * c + ch];
    var x0 = 0.0;
    var x1 = 0.0;
    var x2 = dw_x[in_base + ch];
    for (var lo = 0u; lo < out_len; lo++) {
      let i3 = lo * 2u + 1u;
      let i4 = lo * 2u + 2u;
      let x3 = select(0.0, dw_x[in_base + i3 * c + ch], i3 < in_len);
      let x4 = select(0.0, dw_x[in_base + i4 * c + ch], i4 < in_len);
      let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
      dw_f32_store(out_base + lo * c + ch, v, scale, bias, skip_norm, do_relu, do_sig);
      x0 = x2; x1 = x3; x2 = x4;
    }
  } else {
    for (var lo = 0u; lo < out_len; lo++) {
      var v = bv;
      let base_i = i32(lo * stride) - i32(pad);
      for (var kk = 0u; kk < kernel; kk++) {
        let li = base_i + i32(kk);
        if (li >= 0 && u32(li) < in_len) {
          v += dw_w[kk * c + ch] * dw_x[in_base + u32(li) * c + ch];
        }
      }
      dw_f32_store(out_base + lo * c + ch, v, scale, bias, skip_norm, do_relu, do_sig);
    }
  }
}

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let o = wg.y * 65535u + wg.x;
  let valid = o < p.other_len;
  let in_len = p.in_len;
  let c = p.c;
  let stride = tdw_stride(p.flags);
  let kernel = tdw_kernel(p.flags);
  let has_bias = tdw_has_bias(p.flags) != 0u;
  let do_sig = tdw_do_sig(p.flags) != 0u;
  let do_relu = tdw_do_relu(p.flags) != 0u;
  let skip_norm = tdw_skip_norm(p.flags) != 0u;
  let pad = kernel / 2u;
  let out_len = (in_len + 2u * pad - kernel) / stride + 1u;
  let in_base = o * in_len * c;
  let out_base = o * out_len * c;

  if (skip_norm) {
    if (valid) {
      for (var ch = lid; ch < c; ch += WG) {
        let bv = select(0.0, dw_b[ch], has_bias);
        dw_f32_apply(in_base, out_base, in_len, out_len, c, ch, kernel, stride, pad, bv, 1.0, 0.0, true, do_relu, false);
      }
    }
  } else {
    let inv_l = 1.0 / f32(max(out_len, 1u));
    var mv: vec2<f32>;
    if (c == 256u) {
      var m_ch = 0.0;
      var v_ch = 0.0;
      if (valid) {
        let bv = select(0.0, dw_b[lid], has_bias);
        let s = dw_f32_pass1(in_base, in_len, out_len, c, lid, kernel, stride, pad, bv);
        m_ch = s.x + s.y * inv_l;
        v_ch = max(s.z - s.y * s.y * inv_l, 0.0);
      }
      mv = moments_eq(out_len, m_ch, v_ch, p.eps, lid);
    } else {
      var t_acc = vec3(0.0);
      if (valid) {
        for (var ch = lid; ch < c; ch += WG) {
          let bv = select(0.0, dw_b[ch], has_bias);
          let s = dw_f32_pass1(in_base, in_len, out_len, c, ch, kernel, stride, pad, bv);
          t_acc = chan_push_shifted(t_acc, s, out_len, inv_l);
        }
      }
      mv = moments(t_acc.x, t_acc.y, t_acc.z, p.eps, lid);
    }
    if (valid) {
      let mean = mv.x;
      let rstd = mv.y;
      for (var ch = lid; ch < c; ch += WG) {
        let bv = select(0.0, dw_b[ch], has_bias);
        let scale = rstd * dw_nw[ch];
        let bias = dw_nb[ch] - mean * scale;
        dw_f32_apply(in_base, out_base, in_len, out_len, c, ch, kernel, stride, pad, bv, scale, bias, false, false, do_sig);
      }
    }
  }
}

// @section tiger_dw_conv_norm_h
// Packed F16x2 depthwise Conv1d + GlobLN for UConvBlock pyramid (2x less DRAM traffic).

fn dw_h_store(lo: u32, v: vec2<f32>, ctx: DwHOut) {
  let y = v * ctx.scale + ctx.bias;
  dw_out[ctx.out_base + lo * ctx.cp + ctx.ch] = pack_f16x2(select(y, sigmoid_vec2(y), ctx.do_sig != 0u));
}

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let o = wg.y * 65535u + wg.x;
  let valid = o < p.other_len;
  let in_len = p.in_len;
  let cp = p.c / 2u;
  let stride = tdw_stride(p.flags);
  let kernel = tdw_kernel(p.flags);
  let has_bias = tdw_has_bias(p.flags) != 0u;
  let do_sig = tdw_do_sig(p.flags);
  let pad = kernel / 2u;
  let out_len = (in_len + 2u * pad - kernel) / stride + 1u;
  let in_base = o * in_len * cp;
  let out_base = o * out_len * cp;
  let inv_l = 1.0 / f32(max(out_len, 1u));

  var mv: vec2<f32>;
  if (cp == 128u) {
    var mc = vec2(0.0);
    if (valid) {
      let bv = select(vec2(0.0), vec2(dw_b[lid * 2u], dw_b[lid * 2u + 1u]), has_bias);
      mc = dw_h_stats(in_base, in_len, out_len, cp, lid, kernel, stride, pad, bv, inv_l);
    }
    mv = moments_eq(out_len, mc.x, mc.y, p.eps, lid);
  } else {
    var t_acc = vec3(0.0);
    if (valid) {
      for (var ch = lid; ch < cp; ch += WG) {
        let bv = select(vec2(0.0), vec2(dw_b[ch * 2u], dw_b[ch * 2u + 1u]), has_bias);
        let mc = dw_h_stats(in_base, in_len, out_len, cp, ch, kernel, stride, pad, bv, inv_l);
        t_acc = chan_merge(t_acc, f32(2u * out_len), mc.x, mc.y);
      }
    }
    mv = moments(t_acc.x, t_acc.y, t_acc.z, p.eps, lid);
  }
  if (valid) {
    let mean = mv.x;
    let rstd = mv.y;
    for (var ch = lid; ch < cp; ch += WG) {
      let bv = select(vec2(0.0), vec2(dw_b[ch * 2u], dw_b[ch * 2u + 1u]), has_bias);
      let scale = rstd * dw_nw[ch];
      let bias = dw_nb[ch] - mean * scale;
      let ctx = DwHOut(out_base, out_len, cp, ch, scale, bias, do_sig, 0u, 0u);
      dw_h_apply(in_base, in_len, kernel, stride, pad, bv, ctx);
    }
  }
}

// @section tiger_dw_conv_norm_pair
// Shared fused IMS gate + val depthwise conv parameterized by `tiger_dw_pair_io_{f32,h}.wgsl`.

fn dw_pair_stats(
  base: u32,
  in_len: u32,
  c: u32,
  ch: u32,
  kernel: u32,
  pad: u32,
  gw_off: u32,
  vw_off: u32,
  inv_l: f32,
) -> vec4<f32> {
  var ag = PAIR_ZERO; var sg1 = PAIR_ZERO; var sg2 = PAIR_ZERO;
  var av = PAIR_ZERO; var sv1 = PAIR_ZERO; var sv2 = PAIR_ZERO;
  if (kernel == 1u) {
    let gw0 = pair_load_p(gw_off + ch);
    let vw0 = pair_load_p(vw_off + ch);
    for (var lo = 0u; lo < in_len; lo++) {
      let x = pair_load_x(base + lo * c + ch);
      let vg = gw0 * x;
      let vv = vw0 * x;
      if (lo == 0u) {
        ag = vg; av = vv;
      } else {
        let dg = vg - ag; sg1 += dg; sg2 += dg * dg;
        let dv = vv - av; sv1 += dv; sv2 += dv * dv;
      }
    }
  } else if (kernel == 5u) {
    let gw0 = pair_load_p(gw_off + ch);
    let gw1 = pair_load_p(gw_off + c + ch);
    let gw2 = pair_load_p(gw_off + 2u * c + ch);
    let gw3 = pair_load_p(gw_off + 3u * c + ch);
    let gw4 = pair_load_p(gw_off + 4u * c + ch);
    let vw0 = pair_load_p(vw_off + ch);
    let vw1 = pair_load_p(vw_off + c + ch);
    let vw2 = pair_load_p(vw_off + 2u * c + ch);
    let vw3 = pair_load_p(vw_off + 3u * c + ch);
    let vw4 = pair_load_p(vw_off + 4u * c + ch);
    var x0 = PAIR_ZERO;
    var x1 = PAIR_ZERO;
    var x2 = pair_load_x(base + ch);
    if (in_len >= 5u) {
      var x3 = pair_load_x(base + c + ch);
      var x4 = pair_load_x(base + 2u * c + ch);
      ag = gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4;
      av = vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4;
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      x4 = pair_load_x(base + 3u * c + ch);
      {
        let dg = (gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4) - ag;
        let dv = (vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4) - av;
        sg1 += dg; sg2 += dg * dg; sv1 += dv; sv2 += dv * dv;
      }
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      let mid_end = in_len - 2u;
      for (var lo = 2u; lo < mid_end; lo++) {
        x4 = pair_load_x(base + (lo + 2u) * c + ch);
        let dg = (gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4) - ag;
        let dv = (vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4) - av;
        sg1 += dg; sg2 += dg * dg; sv1 += dv; sv2 += dv * dv;
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
      x4 = PAIR_ZERO;
      {
        let dg = (gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4) - ag;
        let dv = (vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4) - av;
        sg1 += dg; sg2 += dg * dg; sv1 += dv; sv2 += dv * dv;
      }
      x0 = x1; x1 = x2; x2 = x3; x3 = PAIR_ZERO;
      {
        let dg = (gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4) - ag;
        let dv = (vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4) - av;
        sg1 += dg; sg2 += dg * dg; sv1 += dv; sv2 += dv * dv;
      }
    } else {
      var x3 = PAIR_ZERO;
      if (in_len > 1u) {
        x3 = pair_load_x(base + c + ch);
      }
      for (var lo = 0u; lo < in_len; lo++) {
        var x4 = PAIR_ZERO;
        if (lo + 2u < in_len) {
          x4 = pair_load_x(base + (lo + 2u) * c + ch);
        }
        let vg = gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4;
        let vv = vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4;
        if (lo == 0u) {
          ag = vg; av = vv;
        } else {
          let dg = vg - ag; sg1 += dg; sg2 += dg * dg;
          let dv = vv - av; sv1 += dv; sv2 += dv * dv;
        }
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
    }
  } else {
    for (var lo = 0u; lo < in_len; lo++) {
      var vg = PAIR_ZERO;
      var vv = PAIR_ZERO;
      let base_i = i32(lo) - i32(pad);
      for (var kk = 0u; kk < kernel; kk++) {
        let li = base_i + i32(kk);
        if (li >= 0 && u32(li) < in_len) {
          let x = pair_load_x(base + u32(li) * c + ch);
          vg += pair_load_p(gw_off + kk * c + ch) * x;
          vv += pair_load_p(vw_off + kk * c + ch) * x;
        }
      }
      if (lo == 0u) {
        ag = vg; av = vv;
      } else {
        let dg = vg - ag; sg1 += dg; sg2 += dg * dg;
        let dv = vv - av; sv1 += dv; sv2 += dv * dv;
      }
    }
  }
  return pair_collapse(ag, sg1, sg2, av, sv1, sv2, in_len, inv_l);
}

fn dw_pair_apply(
  base: u32,
  in_len: u32,
  c: u32,
  ch: u32,
  kernel: u32,
  pad: u32,
  gw_off: u32,
  vw_off: u32,
  scale_g: PairVal,
  bias_g: PairVal,
  scale_v: PairVal,
  bias_v: PairVal,
) {
  if (kernel == 1u) {
    let gw0 = pair_load_p(gw_off + ch);
    let vw0 = pair_load_p(vw_off + ch);
    for (var lo = 0u; lo < in_len; lo++) {
      let x = pair_load_x(base + lo * c + ch);
      pair_store(base + lo * c + ch, gw0 * x, vw0 * x, scale_g, bias_g, scale_v, bias_v);
    }
  } else if (kernel == 5u) {
    let gw0 = pair_load_p(gw_off + ch);
    let gw1 = pair_load_p(gw_off + c + ch);
    let gw2 = pair_load_p(gw_off + 2u * c + ch);
    let gw3 = pair_load_p(gw_off + 3u * c + ch);
    let gw4 = pair_load_p(gw_off + 4u * c + ch);
    let vw0 = pair_load_p(vw_off + ch);
    let vw1 = pair_load_p(vw_off + c + ch);
    let vw2 = pair_load_p(vw_off + 2u * c + ch);
    let vw3 = pair_load_p(vw_off + 3u * c + ch);
    let vw4 = pair_load_p(vw_off + 4u * c + ch);
    var x0 = PAIR_ZERO;
    var x1 = PAIR_ZERO;
    var x2 = pair_load_x(base + ch);
    if (in_len >= 5u) {
      var x3 = pair_load_x(base + c + ch);
      var x4 = pair_load_x(base + 2u * c + ch);
      pair_store(base + ch, gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4, vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4, scale_g, bias_g, scale_v, bias_v);
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      x4 = pair_load_x(base + 3u * c + ch);
      pair_store(base + c + ch, gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4, vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4, scale_g, bias_g, scale_v, bias_v);
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      let mid_end = in_len - 2u;
      for (var lo = 2u; lo < mid_end; lo++) {
        x4 = pair_load_x(base + (lo + 2u) * c + ch);
        let vg = gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4;
        let vv = vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4;
        pair_store(base + lo * c + ch, vg, vv, scale_g, bias_g, scale_v, bias_v);
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
      x4 = PAIR_ZERO;
      pair_store(base + mid_end * c + ch, gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4, vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4, scale_g, bias_g, scale_v, bias_v);
      x0 = x1; x1 = x2; x2 = x3; x3 = PAIR_ZERO;
      pair_store(base + (mid_end + 1u) * c + ch, gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4, vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4, scale_g, bias_g, scale_v, bias_v);
    } else {
      var x3 = PAIR_ZERO;
      if (in_len > 1u) {
        x3 = pair_load_x(base + c + ch);
      }
      for (var lo = 0u; lo < in_len; lo++) {
        var x4 = PAIR_ZERO;
        if (lo + 2u < in_len) {
          x4 = pair_load_x(base + (lo + 2u) * c + ch);
        }
        let vg = gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4;
        let vv = vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4;
        pair_store(base + lo * c + ch, vg, vv, scale_g, bias_g, scale_v, bias_v);
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
    }
  } else {
    for (var lo = 0u; lo < in_len; lo++) {
      var vg = PAIR_ZERO;
      var vv = PAIR_ZERO;
      let base_i = i32(lo) - i32(pad);
      for (var kk = 0u; kk < kernel; kk++) {
        let li = base_i + i32(kk);
        if (li >= 0 && u32(li) < in_len) {
          let x = pair_load_x(base + u32(li) * c + ch);
          vg += pair_load_p(gw_off + kk * c + ch) * x;
          vv += pair_load_p(vw_off + kk * c + ch) * x;
        }
      }
      pair_store(base + lo * c + ch, vg, vv, scale_g, bias_g, scale_v, bias_v);
    }
  }
}

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let o = wg.y * 65535u + wg.x;
  let valid = o < p.other_len;
  let in_len = p.in_len;
  let c = pair_chans(p.c);
  let kernel = p.kernel;
  let pad = kernel / 2u;
  let base = o * in_len * c;
  let inv_l = 1.0 / f32(max(in_len, 1u));
  let gw_off = 0u;
  let gnw_off = kernel * c;
  let gnb_off = gnw_off + c;
  let vw_off = gnb_off + c;
  let vnw_off = vw_off + kernel * c;
  let vnb_off = vnw_off + c;

  var mg: vec2<f32>;
  var mv: vec2<f32>;
  if (c == PAIR_EQ_CH) {
    var m4 = vec4(0.0);
    if (valid) {
      m4 = dw_pair_stats(base, in_len, c, lid, kernel, pad, gw_off, vw_off, inv_l);
    }
    let res = moments_pair_eq(in_len, m4.x, m4.y, m4.z, m4.w, p.eps, lid);
    mg = res.xy;
    mv = res.zw;
  } else {
    var tg = vec3(0.0);
    var tv = vec3(0.0);
    if (valid) {
      for (var ch = lid; ch < c; ch += WG) {
        let m4 = dw_pair_stats(base, in_len, c, ch, kernel, pad, gw_off, vw_off, inv_l);
        tg = chan_merge(tg, f32(PAIR_LANES * in_len), m4.x, m4.y);
        tv = chan_merge(tv, f32(PAIR_LANES * in_len), m4.z, m4.w);
      }
    }
    mg = moments(tg.x, tg.y, tg.z, p.eps, lid);
    mv = moments(tv.x, tv.y, tv.z, p.eps, lid);
  }
  if (valid) {
    for (var ch = lid; ch < c; ch += WG) {
      let scale_g = mg.y * pair_load_p(gnw_off + ch);
      let bias_g = pair_load_p(gnb_off + ch) - mg.x * scale_g;
      let scale_v = mv.y * pair_load_p(vnw_off + ch);
      let bias_v = pair_load_p(vnb_off + ch) - mv.x * scale_v;
      dw_pair_apply(base, in_len, c, ch, kernel, pad, gw_off, vw_off, scale_g, bias_g, scale_v, bias_v);
    }
  }
}

// @section tiger_dw_conv_norm_ims_h
// Fused InjectionMultiSum reading packed F16x2 local/global and storing via `ims_store`.

fn dw_h_store(lo: u32, v: vec2<f32>, ctx: DwHOut) {
  let src_i = min((lo * ctx.glo_len) / ctx.out_len, ctx.glo_len - 1u);
  let gv = imh_gv[ctx.g_base_h + src_i * ctx.cp + ctx.ch];
  let g0 = unpack2x16float(gv.x);
  let g1 = unpack2x16float(gv.y);
  let out_v = (v * ctx.scale + ctx.bias) * vec2(g0.x, g1.x) + vec2(g0.y, g1.y);
  ims_store(ctx.out_base + lo * ctx.cp + ctx.ch, out_v);
}

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let o = wg.y * 65535u + wg.x;
  let valid = o < p.other_len;
  let loc_len = p.loc_len;
  let glo_len = p.glo_len;
  let cp = p.c / 2u;
  let kernel = p.kernel;
  let pad = kernel / 2u;
  let l_base = o * loc_len * cp;
  let g_base_h = o * glo_len * cp;
  let inv_l = 1.0 / f32(max(loc_len, 1u));

  var mv: vec2<f32>;
  if (cp == 128u) {
    var mc = vec2(0.0);
    if (valid) {
      mc = dw_h_stats(l_base, loc_len, loc_len, cp, lid, kernel, 1u, pad, vec2(0.0), inv_l);
    }
    mv = moments_eq(loc_len, mc.x, mc.y, p.eps, lid);
  } else {
    var t_acc = vec3(0.0);
    if (valid) {
      for (var ch = lid; ch < cp; ch += WG) {
        let mc = dw_h_stats(l_base, loc_len, loc_len, cp, ch, kernel, 1u, pad, vec2(0.0), inv_l);
        t_acc = chan_merge(t_acc, f32(2u * loc_len), mc.x, mc.y);
      }
    }
    mv = moments(t_acc.x, t_acc.y, t_acc.z, p.eps, lid);
  }
  if (valid) {
    let mean = mv.x;
    let rstd = mv.y;
    for (var ch = lid; ch < cp; ch += WG) {
      let scale = rstd * imh_nw[ch];
      let bias = imh_nb[ch] - mean * scale;
      let ctx = DwHOut(l_base, loc_len, cp, ch, scale, bias, 0u, glo_len, g_base_h);
      dw_h_apply(l_base, loc_len, kernel, 1u, pad, vec2(0.0), ctx);
    }
  }
}
