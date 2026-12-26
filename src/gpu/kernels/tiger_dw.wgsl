// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

// @section tiger_dw_io_f32
// F32 depthwise Conv1d I/O hooks for `tiger_dw_conv`.

alias DwVal = f32;
const DW_ZERO: DwVal = 0.0;
const DW_EQ_CH: u32 = 256u;
const DW_LANES: u32 = 1u;
fn dw_load_x(idx: u32) -> DwVal { return dw_x[idx]; }
fn dw_collapse(anchor: DwVal, s1: DwVal, s2: DwVal, out_len: u32, inv_l: f32) -> vec2<f32> {
  return vec2(anchor + s1 * inv_l, max(s2 - s1 * s1 * inv_l, 0.0));
}

// @section tiger_dw_io_h
// Packed F16x2 depthwise Conv1d I/O hooks for `tiger_dw_conv`.

alias DwVal = vec2<f32>;
const DW_ZERO: DwVal = vec2(0.0);
const DW_EQ_CH: u32 = 128u;
const DW_LANES: u32 = 2u;
fn dw_load_x(idx: u32) -> DwVal { return unpack2x16float(dw_x[idx]); }
fn dw_collapse(anchor: DwVal, s1: DwVal, s2: DwVal, out_len: u32, inv_l: f32) -> vec2<f32> {
  return collapse_vec2_moments(anchor, s1, s2, out_len, inv_l);
}

// @section tiger_dw_conv
// Shared depthwise Conv1d stats/apply pass (k=1, branchless k=5/s=1, k=5/s=2, generic)
// parameterized by `tiger_dw_io_{f32,h}` and caller-supplied `DwOut`, `dw_bias`, and `dw_store`.

struct DwAcc {
  anchor: DwVal,
  s1: DwVal,
  s2: DwVal,
}

fn dw_emit(lo: u32, v: DwVal, acc_in: DwAcc, do_apply: bool, ctx: DwOut) -> DwAcc {
  if (do_apply) {
    dw_store(lo, v, ctx);
    return acc_in;
  }
  var acc = acc_in;
  if (lo == 0u) {
    acc.anchor = v;
  } else {
    let d = v - acc.anchor;
    acc.s1 += d;
    acc.s2 += d * d;
  }
  return acc;
}

fn dw_conv_run(
  in_base: u32,
  in_len: u32,
  out_len: u32,
  c: u32,
  ch: u32,
  kernel: u32,
  stride: u32,
  pad: u32,
  bv: DwVal,
  inv_l: f32,
  do_apply: bool,
  ctx: DwOut,
) -> vec2<f32> {
  var acc = DwAcc(DW_ZERO, DW_ZERO, DW_ZERO);
  if (kernel == 1u && stride == 1u) {
    let w0 = dw_w[ch];
    for (var lo = 0u; lo < out_len; lo++) {
      acc = dw_emit(lo, w0 * dw_load_x(in_base + lo * c + ch) + bv, acc, do_apply, ctx);
    }
  } else if (kernel == 5u && stride == 1u) {
    let w0 = dw_w[ch];
    let w1 = dw_w[c + ch];
    let w2 = dw_w[2u * c + ch];
    let w3 = dw_w[3u * c + ch];
    let w4 = dw_w[4u * c + ch];
    var x0 = DW_ZERO;
    var x1 = DW_ZERO;
    var x2 = dw_load_x(in_base + ch);
    if (in_len >= 5u) {
      var x3 = dw_load_x(in_base + c + ch);
      var x4 = dw_load_x(in_base + 2u * c + ch);
      acc = dw_emit(0u, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, acc, do_apply, ctx);
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      x4 = dw_load_x(in_base + 3u * c + ch);
      acc = dw_emit(1u, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, acc, do_apply, ctx);
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      let mid_end = in_len - 2u;
      for (var lo = 2u; lo < mid_end; lo++) {
        x4 = dw_load_x(in_base + (lo + 2u) * c + ch);
        acc = dw_emit(lo, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, acc, do_apply, ctx);
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
      x4 = DW_ZERO;
      acc = dw_emit(mid_end, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, acc, do_apply, ctx);
      x0 = x1; x1 = x2; x2 = x3; x3 = DW_ZERO;
      acc = dw_emit(mid_end + 1u, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, acc, do_apply, ctx);
    } else {
      var x3 = DW_ZERO;
      if (in_len > 1u) { x3 = dw_load_x(in_base + c + ch); }
      for (var lo = 0u; lo < out_len; lo++) {
        var x4 = DW_ZERO;
        if (lo + 2u < in_len) { x4 = dw_load_x(in_base + (lo + 2u) * c + ch); }
        acc = dw_emit(lo, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, acc, do_apply, ctx);
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
    }
  } else if (kernel == 5u && stride == 2u) {
    let w0 = dw_w[ch];
    let w1 = dw_w[c + ch];
    let w2 = dw_w[2u * c + ch];
    let w3 = dw_w[3u * c + ch];
    let w4 = dw_w[4u * c + ch];
    var x0 = DW_ZERO;
    var x1 = DW_ZERO;
    var x2 = dw_load_x(in_base + ch);
    for (var lo = 0u; lo < out_len; lo++) {
      let i3 = lo * 2u + 1u;
      let i4 = lo * 2u + 2u;
      var x3 = DW_ZERO;
      var x4 = DW_ZERO;
      if (i3 < in_len) { x3 = dw_load_x(in_base + i3 * c + ch); }
      if (i4 < in_len) { x4 = dw_load_x(in_base + i4 * c + ch); }
      acc = dw_emit(lo, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, acc, do_apply, ctx);
      x0 = x2; x1 = x3; x2 = x4;
    }
  } else {
    for (var lo = 0u; lo < out_len; lo++) {
      var v = bv;
      let base_i = i32(lo * stride) - i32(pad);
      for (var kk = 0u; kk < kernel; kk++) {
        let li = base_i + i32(kk);
        if (li >= 0 && u32(li) < in_len) {
          v += dw_w[kk * c + ch] * dw_load_x(in_base + u32(li) * c + ch);
        }
      }
      acc = dw_emit(lo, v, acc, do_apply, ctx);
    }
  }
  if (do_apply) {
    return vec2(0.0);
  }
  return dw_collapse(acc.anchor, acc.s1, acc.s2, out_len, inv_l);
}

fn dw_moments(
  in_base: u32,
  in_len: u32,
  out_len: u32,
  c: u32,
  kernel: u32,
  stride: u32,
  pad: u32,
  has_bias: bool,
  inv_l: f32,
  eps: f32,
  valid: bool,
  lid: u32,
) -> vec2<f32> {
  var dummy: DwOut;
  var mv: vec2<f32>;
  if (c == DW_EQ_CH) {
    var mc = vec2(0.0);
    if (valid) {
      let bv = dw_bias(lid, has_bias);
      mc = dw_conv_run(in_base, in_len, out_len, c, lid, kernel, stride, pad, bv, inv_l, false, dummy);
    }
    mv = moments_eq(out_len, mc.x, mc.y, eps, lid);
  } else {
    var t_acc = vec3(0.0);
    if (valid) {
      for (var ch = lid; ch < c; ch += WG) {
        let bv = dw_bias(ch, has_bias);
        let mc = dw_conv_run(in_base, in_len, out_len, c, ch, kernel, stride, pad, bv, inv_l, false, dummy);
        t_acc = chan_merge(t_acc, f32(DW_LANES * out_len), mc.x, mc.y);
      }
    }
    mv = moments(t_acc.x, t_acc.y, t_acc.z, eps, lid);
  }
  return mv;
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

struct DwOut {
  out_base: u32,
  out_len: u32,
  c: u32,
  ch: u32,
  scale: f32,
  bias: f32,
  skip_norm: bool,
  do_relu: bool,
  do_sig: bool,
}

fn dw_bias(ch: u32, has_bias: bool) -> f32 {
  return select(0.0, dw_b[ch], has_bias);
}

fn dw_store(lo: u32, v: f32, ctx: DwOut) {
  let idx = ctx.out_base + lo * ctx.c + ctx.ch;
  if (ctx.skip_norm) {
    dw_out[idx] = select(v, max(v, 0.0), ctx.do_relu);
  } else {
    let y = v * ctx.scale + ctx.bias;
    dw_out[idx] = select(y, sigmoid_safe(y), ctx.do_sig);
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
        let bv = dw_bias(ch, has_bias);
        let ctx = DwOut(out_base, out_len, c, ch, 1.0, 0.0, true, do_relu, false);
        _ = dw_conv_run(in_base, in_len, out_len, c, ch, kernel, stride, pad, bv, 0.0, true, ctx);
      }
    }
  } else {
    let inv_l = 1.0 / f32(max(out_len, 1u));
    let mv = dw_moments(in_base, in_len, out_len, c, kernel, stride, pad, has_bias, inv_l, p.eps, valid, lid);
    if (valid) {
      let mean = mv.x;
      let rstd = mv.y;
      for (var ch = lid; ch < c; ch += WG) {
        let bv = dw_bias(ch, has_bias);
        let scale = rstd * dw_nw[ch];
        let bias = dw_nb[ch] - mean * scale;
        let ctx = DwOut(out_base, out_len, c, ch, scale, bias, false, false, do_sig);
        _ = dw_conv_run(in_base, in_len, out_len, c, ch, kernel, stride, pad, bv, inv_l, true, ctx);
      }
    }
  }
}

// @section tiger_dw_conv_norm_h
// Packed F16x2 depthwise Conv1d + GlobLN for UConvBlock pyramid (2x less DRAM traffic).

struct DwOut {
  out_base: u32,
  out_len: u32,
  c: u32,
  ch: u32,
  scale: vec2<f32>,
  bias: vec2<f32>,
  do_sig: u32,
}

fn dw_bias(ch: u32, has_bias: bool) -> vec2<f32> {
  return select(vec2(0.0), vec2(dw_b[ch * 2u], dw_b[ch * 2u + 1u]), has_bias);
}

fn dw_store(lo: u32, v: vec2<f32>, ctx: DwOut) {
  let y = v * ctx.scale + ctx.bias;
  dw_out[ctx.out_base + lo * ctx.c + ctx.ch] = pack_f16x2(select(y, sigmoid_vec2(y), ctx.do_sig != 0u));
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
  let mv = dw_moments(in_base, in_len, out_len, cp, kernel, stride, pad, has_bias, inv_l, p.eps, valid, lid);
  if (valid) {
    let mean = mv.x;
    let rstd = mv.y;
    for (var ch = lid; ch < cp; ch += WG) {
      let bv = dw_bias(ch, has_bias);
      let scale = rstd * dw_nw[ch];
      let bias = dw_nb[ch] - mean * scale;
      let ctx = DwOut(out_base, out_len, cp, ch, scale, bias, do_sig);
      _ = dw_conv_run(in_base, in_len, out_len, cp, ch, kernel, stride, pad, bv, inv_l, true, ctx);
    }
  }
}

// @section tiger_dw_conv_norm_pair
// Shared fused IMS gate + val depthwise conv parameterized by `tiger_dw_pair_io_{f32,h}.wgsl`.

struct PairAcc {
  ag: PairVal,
  sg1: PairVal,
  sg2: PairVal,
  av: PairVal,
  sv1: PairVal,
  sv2: PairVal,
}

fn pair_emit(
  idx: u32,
  lo: u32,
  vg: PairVal,
  vv: PairVal,
  acc_in: PairAcc,
  do_apply: bool,
  scale_g: PairVal,
  bias_g: PairVal,
  scale_v: PairVal,
  bias_v: PairVal,
) -> PairAcc {
  if (do_apply) {
    pair_store(idx, vg, vv, scale_g, bias_g, scale_v, bias_v);
    return acc_in;
  }
  var acc = acc_in;
  if (lo == 0u) {
    acc.ag = vg;
    acc.av = vv;
  } else {
    let dg = vg - acc.ag;
    acc.sg1 += dg;
    acc.sg2 += dg * dg;
    let dv = vv - acc.av;
    acc.sv1 += dv;
    acc.sv2 += dv * dv;
  }
  return acc;
}

fn dw_pair_run(
  base: u32,
  in_len: u32,
  c: u32,
  ch: u32,
  kernel: u32,
  pad: u32,
  gw_off: u32,
  vw_off: u32,
  inv_l: f32,
  do_apply: bool,
  scale_g: PairVal,
  bias_g: PairVal,
  scale_v: PairVal,
  bias_v: PairVal,
) -> vec4<f32> {
  var acc = PairAcc(PAIR_ZERO, PAIR_ZERO, PAIR_ZERO, PAIR_ZERO, PAIR_ZERO, PAIR_ZERO);
  if (kernel == 1u) {
    let gw0 = pair_load_p(gw_off + ch);
    let vw0 = pair_load_p(vw_off + ch);
    for (var lo = 0u; lo < in_len; lo++) {
      let idx = base + lo * c + ch;
      let x = pair_load_x(idx);
      acc = pair_emit(idx, lo, gw0 * x, vw0 * x, acc, do_apply, scale_g, bias_g, scale_v, bias_v);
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
      acc = pair_emit(
        base + ch, 0u,
        gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4,
        vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4,
        acc, do_apply, scale_g, bias_g, scale_v, bias_v,
      );
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      x4 = pair_load_x(base + 3u * c + ch);
      acc = pair_emit(
        base + c + ch, 1u,
        gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4,
        vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4,
        acc, do_apply, scale_g, bias_g, scale_v, bias_v,
      );
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      let mid_end = in_len - 2u;
      for (var lo = 2u; lo < mid_end; lo++) {
        x4 = pair_load_x(base + (lo + 2u) * c + ch);
        acc = pair_emit(
          base + lo * c + ch, lo,
          gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4,
          vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4,
          acc, do_apply, scale_g, bias_g, scale_v, bias_v,
        );
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
      x4 = PAIR_ZERO;
      acc = pair_emit(
        base + mid_end * c + ch, mid_end,
        gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4,
        vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4,
        acc, do_apply, scale_g, bias_g, scale_v, bias_v,
      );
      x0 = x1; x1 = x2; x2 = x3; x3 = PAIR_ZERO;
      acc = pair_emit(
        base + (mid_end + 1u) * c + ch, mid_end + 1u,
        gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4,
        vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4,
        acc, do_apply, scale_g, bias_g, scale_v, bias_v,
      );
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
        acc = pair_emit(
          base + lo * c + ch, lo,
          gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4,
          vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4,
          acc, do_apply, scale_g, bias_g, scale_v, bias_v,
        );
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
      acc = pair_emit(base + lo * c + ch, lo, vg, vv, acc, do_apply, scale_g, bias_g, scale_v, bias_v);
    }
  }
  if (do_apply) {
    return vec4(0.0);
  }
  return pair_collapse(acc.ag, acc.sg1, acc.sg2, acc.av, acc.sv1, acc.sv2, in_len, inv_l);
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
      m4 = dw_pair_run(base, in_len, c, lid, kernel, pad, gw_off, vw_off, inv_l, false, PAIR_ZERO, PAIR_ZERO, PAIR_ZERO, PAIR_ZERO);
    }
    let res = moments_pair_eq(in_len, m4.x, m4.y, m4.z, m4.w, p.eps, lid);
    mg = res.xy;
    mv = res.zw;
  } else {
    var tg = vec3(0.0);
    var tv = vec3(0.0);
    if (valid) {
      for (var ch = lid; ch < c; ch += WG) {
        let m4 = dw_pair_run(base, in_len, c, ch, kernel, pad, gw_off, vw_off, inv_l, false, PAIR_ZERO, PAIR_ZERO, PAIR_ZERO, PAIR_ZERO);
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
      _ = dw_pair_run(base, in_len, c, ch, kernel, pad, gw_off, vw_off, inv_l, true, scale_g, bias_g, scale_v, bias_v);
    }
  }
}

// @section tiger_dw_conv_norm_ims_h
// Fused InjectionMultiSum reading packed F16x2 local/global and storing via `ims_store`.

struct DwOut {
  out_base: u32,
  out_len: u32,
  c: u32,
  ch: u32,
  scale: vec2<f32>,
  bias: vec2<f32>,
  glo_len: u32,
  g_base_h: u32,
}

fn dw_bias(_ch: u32, _has_bias: bool) -> vec2<f32> {
  return vec2(0.0);
}

fn dw_store(lo: u32, v: vec2<f32>, ctx: DwOut) {
  let src_i = min((lo * ctx.glo_len) / ctx.out_len, ctx.glo_len - 1u);
  let gv = imh_gv[ctx.g_base_h + src_i * ctx.c + ctx.ch];
  let g0 = unpack2x16float(gv.x);
  let g1 = unpack2x16float(gv.y);
  let out_v = (v * ctx.scale + ctx.bias) * vec2(g0.x, g1.x) + vec2(g0.y, g1.y);
  ims_store(ctx.out_base + lo * ctx.c + ctx.ch, out_v);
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
  let mv = dw_moments(l_base, loc_len, loc_len, cp, kernel, 1u, pad, false, inv_l, p.eps, valid, lid);
  if (valid) {
    let mean = mv.x;
    let rstd = mv.y;
    for (var ch = lid; ch < cp; ch += WG) {
      let scale = rstd * imh_nw[ch];
      let bias = imh_nb[ch] - mean * scale;
      let ctx = DwOut(l_base, loc_len, cp, ch, scale, bias, glo_len, g_base_h);
      _ = dw_conv_run(l_base, loc_len, loc_len, cp, ch, kernel, 1u, pad, vec2(0.0), inv_l, true, ctx);
    }
  }
}
