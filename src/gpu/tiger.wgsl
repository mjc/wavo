// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Portable FXC-safe kernels for DBS-TIGER-DnR separator (no f16 extension, no subgroups).
// All 1x1 convs and attention Q@K^T / Attn@V GEMMs reuse Pass::gemm.

// One immediate struct for all kernels: naga sizes a module's immediates from its first one.
struct Params {
  a: u32,
  b: u32,
  c: u32,
  d: u32,
  e: u32,
  f: u32,
  g: u32,
  h: u32,
}

var<immediate> p: Params;

var<workgroup> red: array<f32, 256>;
var<workgroup> red_n: array<f32, 256>;
var<workgroup> red_m: array<f32, 256>;
var<workgroup> red_v: array<f32, 256>;
// Padded stride 49 eliminates bank conflicts on 32x48 Q/K/V tile transposes (gcd(49, 32) == 1).
var<workgroup> qkv_tile: array<f32, 1568>; // 32 * 49
var<workgroup> hp_lds: array<f32, 99>;     // 2 * 48 + 3

fn sum256(v: f32, lid: u32) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) {
      red[lid] += red[lid + s];
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

fn max256(v: f32, lid: u32) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) {
      red[lid] = max(red[lid], red[lid + s]);
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

fn sum64(v: f32, lid: u32) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (lid < s) {
      red[lid] += red[lid + s];
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

// Parallel Chan merge of per-thread (count, mean, m2) moments -> vec2(mean, rstd).
fn moments256(n: f32, mean: f32, m2: f32, eps: f32, lid: u32) -> vec2<f32> {
  red_n[lid] = n;
  red_m[lid] = mean;
  red_v[lid] = m2;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) {
      let na = red_n[lid];
      let nb = red_n[lid + s];
      if (nb > 0.0) {
        if (na == 0.0) {
          red_n[lid] = nb;
          red_m[lid] = red_m[lid + s];
          red_v[lid] = red_v[lid + s];
        } else {
          let tot = na + nb;
          let ma = red_m[lid];
          let mb = red_m[lid + s];
          let delta = mb - ma;
          red_m[lid] = ma + delta * (nb / tot);
          red_v[lid] = red_v[lid] + red_v[lid + s] + delta * delta * (na * nb / tot);
          red_n[lid] = tot;
        }
      }
    }
    workgroupBarrier();
  }
  let g_mean = red_m[0];
  let g_var = max(red_v[0] / max(red_n[0], 1.0), 0.0);
  let rstd = inverseSqrt(g_var + eps);
  workgroupBarrier();
  return vec2(g_mean, rstd);
}

fn sigmoid_safe(x: f32) -> f32 {
  return 1.0 / (1.0 + exp(-clamp(x, -88.0, 88.0)));
}

fn prelu_val(x: f32, alpha: f32) -> f32 {
  return select(x * alpha, x, x >= 0.0);
}

// Per-sequence GlobLN (GroupNorm(1, C, eps)) in place over x [other, len, c], optional PReLU.
// Single shifted-moment pass + normalize pass (eliminates separate variance pass).
// a: len, b: c, c: eps bits, d: apply_prelu (0/1), e: prelu bits, f: other_len.
// Grid: (other.min(65535), ceil(other / 65535), 1).

@group(0) @binding(0) var<storage, read_write> gln_x: array<f32>;
@group(0) @binding(1) var<storage, read> gln_w: array<f32>;
@group(0) @binding(2) var<storage, read> gln_b: array<f32>;

@compute @workgroup_size(256)
fn glob_ln(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let o = wg.y * 65535u + wg.x;
  let valid = o < p.f;
  let len = p.a;
  let c = p.b;
  let base = o * len * c;
  let inv_l = 1.0 / f32(max(len, 1u));

  var t_n = 0.0;
  var t_m = 0.0;
  var t_v = 0.0;
  if (valid) {
    for (var ch = lid; ch < c; ch += 256u) {
      let anchor = gln_x[base + ch];
      var s = 0.0;
      var q = 0.0;
      for (var t = 1u; t < len; t++) {
        let d = gln_x[base + t * c + ch] - anchor;
        s += d;
        q += d * d;
      }
      let cm = anchor + s * inv_l;
      let cv = max(q - s * s * inv_l, 0.0);
      let cl = f32(len);
      if (t_n == 0.0) {
        t_n = cl;
        t_m = cm;
        t_v = cv;
      } else {
        let tot = t_n + cl;
        let delta = cm - t_m;
        t_m += delta * (cl / tot);
        t_v += cv + delta * delta * (t_n * cl / tot);
        t_n = tot;
      }
    }
  }
  let mv = moments256(t_n, t_m, t_v, bitcast<f32>(p.c), lid);
  let mean = mv.x;
  let rstd = mv.y;
  let do_prelu = p.d != 0u;
  let alpha = bitcast<f32>(p.e);

  if (valid) {
    for (var ch = lid; ch < c; ch += 256u) {
      let nw = gln_w[ch];
      let nb = gln_b[ch];
      for (var t = 0u; t < len; t++) {
        let idx = base + t * c + ch;
        var y = (gln_x[idx] - mean) * rstd * nw + nb;
        if (do_prelu) {
          y = prelu_val(y, alpha);
        }
        gln_x[idx] = y;
      }
    }
  }
}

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

@compute @workgroup_size(256)
fn dw_conv_norm(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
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
  if (skip_norm) {
    if (!valid) {
      return;
    }
    for (var ch = lid; ch < c; ch += 256u) {
      let bv = select(0.0, dw_b[ch], has_bias);
      if (kernel == 5u && stride == 1u) {
        let w0 = dw_w[ch];
        let w1 = dw_w[c + ch];
        let w2 = dw_w[2u * c + ch];
        let w3 = dw_w[3u * c + ch];
        let w4 = dw_w[4u * c + ch];
        var x0 = 0.0;
        var x1 = 0.0;
        var x2 = dw_x[in_base + ch];
        var x3 = select(0.0, dw_x[in_base + c + ch], in_len > 1u);
        for (var lo = 0u; lo < out_len; lo++) {
          let x4 = select(0.0, dw_x[in_base + (lo + 2u) * c + ch], lo + 2u < in_len);
          var v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
          if (do_relu) {
            v = max(v, 0.0);
          }
          dw_out[out_base + lo * c + ch] = v;
          x0 = x1;
          x1 = x2;
          x2 = x3;
          x3 = x4;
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
          if (do_relu) {
            v = max(v, 0.0);
          }
          dw_out[out_base + lo * c + ch] = v;
        }
      }
    }
    return;
  }

  // Pass 1: compute shifted (count, mean, m2) straight from dw_x (no write to dw_out).
  var t_n = 0.0;
  var t_m = 0.0;
  var t_v = 0.0;
  if (valid) {
    for (var ch = lid; ch < c; ch += 256u) {
      let bv = select(0.0, dw_b[ch], has_bias);
      var anchor = 0.0;
      var s = 0.0;
      var q = 0.0;
      if (kernel == 1u && stride == 1u) {
        let w0 = dw_w[ch];
        for (var lo = 0u; lo < out_len; lo++) {
          let v = w0 * dw_x[in_base + lo * c + ch] + bv;
          if (lo == 0u) {
            anchor = v;
          } else {
            let d = v - anchor;
            s += d;
            q += d * d;
          }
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
        var x3 = select(0.0, dw_x[in_base + c + ch], in_len > 1u);
        for (var lo = 0u; lo < out_len; lo++) {
          let x4 = select(0.0, dw_x[in_base + (lo + 2u) * c + ch], lo + 2u < in_len);
          let v = bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
          if (lo == 0u) {
            anchor = v;
          } else {
            let d = v - anchor;
            s += d;
            q += d * d;
          }
          x0 = x1;
          x1 = x2;
          x2 = x3;
          x3 = x4;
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
          if (lo == 0u) {
            anchor = v;
          } else {
            let d = v - anchor;
            s += d;
            q += d * d;
          }
          x0 = x2;
          x1 = x3;
          x2 = x4;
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
          if (lo == 0u) {
            anchor = v;
          } else {
            let d = v - anchor;
            s += d;
            q += d * d;
          }
        }
      }
      let cm = anchor + s * inv_l;
      let cv = max(q - s * s * inv_l, 0.0);
      let cl = f32(out_len);
      if (t_n == 0.0) {
        t_n = cl;
        t_m = cm;
        t_v = cv;
      } else {
        let tot = t_n + cl;
        let delta = cm - t_m;
        t_m += delta * (cl / tot);
        t_v += cv + delta * delta * (t_n * cl / tot);
        t_n = tot;
      }
    }
  }

  let mv = moments256(t_n, t_m, t_v, bitcast<f32>(p.e), lid);
  let mean = mv.x;
  let rstd = mv.y;

  // Pass 2: recompute conv from L1/L2-hot dw_x, normalize, optional sigmoid, write dw_out once.
  if (valid) {
    for (var ch = lid; ch < c; ch += 256u) {
      let bv = select(0.0, dw_b[ch], has_bias);
      let scale = rstd * dw_nw[ch];
      let bias = dw_nb[ch] - mean * scale;
      if (kernel == 1u && stride == 1u) {
        let w0 = dw_w[ch];
        for (var lo = 0u; lo < out_len; lo++) {
          let y = (w0 * dw_x[in_base + lo * c + ch] + bv) * scale + bias;
          dw_out[out_base + lo * c + ch] = select(y, sigmoid_safe(y), do_sig);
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
        var x3 = select(0.0, dw_x[in_base + c + ch], in_len > 1u);
        for (var lo = 0u; lo < out_len; lo++) {
          let x4 = select(0.0, dw_x[in_base + (lo + 2u) * c + ch], lo + 2u < in_len);
          let y = (bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4) * scale + bias;
          dw_out[out_base + lo * c + ch] = select(y, sigmoid_safe(y), do_sig);
          x0 = x1;
          x1 = x2;
          x2 = x3;
          x3 = x4;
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
          let y = (bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4) * scale + bias;
          dw_out[out_base + lo * c + ch] = select(y, sigmoid_safe(y), do_sig);
          x0 = x2;
          x1 = x3;
          x2 = x4;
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
          let y = v * scale + bias;
          dw_out[out_base + lo * c + ch] = select(y, sigmoid_safe(y), do_sig);
        }
      }
    }
  }
}

// Fused IMS gate + val depthwise conv (no bias, stride=1, k=1|5) + GlobLN + sigmoid(gate).
// Shares a single read pass over `gp_x` and halves gate/val dispatches.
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
) {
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

  var t_n = 0.0;
  var tg_m = 0.0;
  var tg_v = 0.0;
  var tv_m = 0.0;
  var tv_v = 0.0;
  if (valid) {
    for (var ch = lid; ch < c; ch += 256u) {
      var ag = 0.0;
      var sg = 0.0;
      var qg = 0.0;
      var av = 0.0;
      var sv = 0.0;
      var qv = 0.0;
      if (kernel == 1u) {
        let gw0 = gp_p[gw_off + ch];
        let vw0 = gp_p[vw_off + ch];
        for (var lo = 0u; lo < in_len; lo++) {
          let x = gp_x[base + lo * c + ch];
          let vg = gw0 * x;
          let vv = vw0 * x;
          if (lo == 0u) {
            ag = vg;
            av = vv;
          } else {
            let dg = vg - ag;
            sg += dg;
            qg += dg * dg;
            let dv = vv - av;
            sv += dv;
            qv += dv * dv;
          }
        }
      } else if (kernel == 5u) {
        let gw0 = gp_p[gw_off + ch];
        let gw1 = gp_p[gw_off + c + ch];
        let gw2 = gp_p[gw_off + 2u * c + ch];
        let gw3 = gp_p[gw_off + 3u * c + ch];
        let gw4 = gp_p[gw_off + 4u * c + ch];
        let vw0 = gp_p[vw_off + ch];
        let vw1 = gp_p[vw_off + c + ch];
        let vw2 = gp_p[vw_off + 2u * c + ch];
        let vw3 = gp_p[vw_off + 3u * c + ch];
        let vw4 = gp_p[vw_off + 4u * c + ch];
        var x0 = 0.0;
        var x1 = 0.0;
        var x2 = gp_x[base + ch];
        var x3 = select(0.0, gp_x[base + c + ch], in_len > 1u);
        for (var lo = 0u; lo < in_len; lo++) {
          let x4 = select(0.0, gp_x[base + (lo + 2u) * c + ch], lo + 2u < in_len);
          let vg = gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4;
          let vv = vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4;
          if (lo == 0u) {
            ag = vg;
            av = vv;
          } else {
            let dg = vg - ag;
            sg += dg;
            qg += dg * dg;
            let dv = vv - av;
            sv += dv;
            qv += dv * dv;
          }
          x0 = x1;
          x1 = x2;
          x2 = x3;
          x3 = x4;
        }
      } else {
        for (var lo = 0u; lo < in_len; lo++) {
          var vg = 0.0;
          var vv = 0.0;
          let base_i = i32(lo) - i32(pad);
          for (var kk = 0u; kk < kernel; kk++) {
            let li = base_i + i32(kk);
            if (li >= 0 && u32(li) < in_len) {
              let x = gp_x[base + u32(li) * c + ch];
              vg += gp_p[gw_off + kk * c + ch] * x;
              vv += gp_p[vw_off + kk * c + ch] * x;
            }
          }
          if (lo == 0u) {
            ag = vg;
            av = vv;
          } else {
            let dg = vg - ag;
            sg += dg;
            qg += dg * dg;
            let dv = vv - av;
            sv += dv;
            qv += dv * dv;
          }
        }
      }
      let cmg = ag + sg * inv_l;
      let cvg = max(qg - sg * sg * inv_l, 0.0);
      let cmv = av + sv * inv_l;
      let cvv = max(qv - sv * sv * inv_l, 0.0);
      let cl = f32(in_len);
      if (t_n == 0.0) {
        t_n = cl;
        tg_m = cmg;
        tg_v = cvg;
        tv_m = cmv;
        tv_v = cvv;
      } else {
        let tot = t_n + cl;
        let dg = cmg - tg_m;
        tg_m += dg * (cl / tot);
        tg_v += cvg + dg * dg * (t_n * cl / tot);
        let dv = cmv - tv_m;
        tv_m += dv * (cl / tot);
        tv_v += cvv + dv * dv * (t_n * cl / tot);
        t_n = tot;
      }
    }
  }

  let eps = bitcast<f32>(p.e);
  let mg = moments256(t_n, tg_m, tg_v, eps, lid);
  let mv = moments256(t_n, tv_m, tv_v, eps, lid);

  if (valid) {
    for (var ch = lid; ch < c; ch += 256u) {
      let scale_g = mg.y * gp_p[gnw_off + ch];
      let bias_g = gp_p[gnb_off + ch] - mg.x * scale_g;
      let scale_v = mv.y * gp_p[vnw_off + ch];
      let bias_v = gp_p[vnb_off + ch] - mv.x * scale_v;
      if (kernel == 1u) {
        let gw0 = gp_p[gw_off + ch];
        let vw0 = gp_p[vw_off + ch];
        for (var lo = 0u; lo < in_len; lo++) {
          let idx = base + lo * c + ch;
          let x = gp_x[idx];
          gp_g[idx] = sigmoid_safe((gw0 * x) * scale_g + bias_g);
          gp_v[idx] = (vw0 * x) * scale_v + bias_v;
        }
      } else if (kernel == 5u) {
        let gw0 = gp_p[gw_off + ch];
        let gw1 = gp_p[gw_off + c + ch];
        let gw2 = gp_p[gw_off + 2u * c + ch];
        let gw3 = gp_p[gw_off + 3u * c + ch];
        let gw4 = gp_p[gw_off + 4u * c + ch];
        let vw0 = gp_p[vw_off + ch];
        let vw1 = gp_p[vw_off + c + ch];
        let vw2 = gp_p[vw_off + 2u * c + ch];
        let vw3 = gp_p[vw_off + 3u * c + ch];
        let vw4 = gp_p[vw_off + 4u * c + ch];
        var x0 = 0.0;
        var x1 = 0.0;
        var x2 = gp_x[base + ch];
        var x3 = select(0.0, gp_x[base + c + ch], in_len > 1u);
        for (var lo = 0u; lo < in_len; lo++) {
          let x4 = select(0.0, gp_x[base + (lo + 2u) * c + ch], lo + 2u < in_len);
          let idx = base + lo * c + ch;
          gp_g[idx] = sigmoid_safe((gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4) * scale_g + bias_g);
          gp_v[idx] = (vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4) * scale_v + bias_v;
          x0 = x1;
          x1 = x2;
          x2 = x3;
          x3 = x4;
        }
      } else {
        for (var lo = 0u; lo < in_len; lo++) {
          var vg = 0.0;
          var vv = 0.0;
          let base_i = i32(lo) - i32(pad);
          for (var kk = 0u; kk < kernel; kk++) {
            let li = base_i + i32(kk);
            if (li >= 0 && u32(li) < in_len) {
              let x = gp_x[base + u32(li) * c + ch];
              vg += gp_p[gw_off + kk * c + ch] * x;
              vv += gp_p[vw_off + kk * c + ch] * x;
            }
          }
          let idx = base + lo * c + ch;
          gp_g[idx] = sigmoid_safe(vg * scale_g + bias_g);
          gp_v[idx] = vv * scale_v + bias_v;
        }
      }
    }
  }
}

// Fused IMS local depthwise conv (no bias, stride=1, k=1|5) + GlobLN + nearest-upsampled
// gate * normed + val. Two-pass shifted moments write im_out exactly once.
// a: local_len, b: global_len, c: c, d: kernel, e: other_len, f: eps bits.
// Grid: (other.min(65535), ceil(other / 65535), 1).

@group(0) @binding(0) var<storage, read> im_loc: array<f32>;
@group(0) @binding(1) var<storage, read> im_w: array<f32>;
@group(0) @binding(2) var<storage, read> im_nw: array<f32>;
@group(0) @binding(3) var<storage, read> im_nb: array<f32>;
@group(0) @binding(4) var<storage, read> im_gate: array<f32>;
@group(0) @binding(5) var<storage, read> im_val: array<f32>;
@group(0) @binding(6) var<storage, read_write> im_out: array<f32>;

@compute @workgroup_size(256)
fn dw_conv_norm_ims(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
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

  // Pass 1: compute shifted moments straight from im_loc (no write to im_out).
  var t_n = 0.0;
  var t_m = 0.0;
  var t_v = 0.0;
  if (valid) {
    for (var ch = lid; ch < c; ch += 256u) {
      var anchor = 0.0;
      var s = 0.0;
      var q = 0.0;
      if (kernel == 1u) {
        let w0 = im_w[ch];
        for (var lo = 0u; lo < loc_len; lo++) {
          let v = w0 * im_loc[l_base + lo * c + ch];
          if (lo == 0u) {
            anchor = v;
          } else {
            let d = v - anchor;
            s += d;
            q += d * d;
          }
        }
      } else if (kernel == 5u) {
        let w0 = im_w[ch];
        let w1 = im_w[c + ch];
        let w2 = im_w[2u * c + ch];
        let w3 = im_w[3u * c + ch];
        let w4 = im_w[4u * c + ch];
        var x0 = 0.0;
        var x1 = 0.0;
        var x2 = im_loc[l_base + ch];
        var x3 = select(0.0, im_loc[l_base + c + ch], loc_len > 1u);
        for (var lo = 0u; lo < loc_len; lo++) {
          let x4 = select(0.0, im_loc[l_base + (lo + 2u) * c + ch], lo + 2u < loc_len);
          let v = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
          if (lo == 0u) {
            anchor = v;
          } else {
            let d = v - anchor;
            s += d;
            q += d * d;
          }
          x0 = x1;
          x1 = x2;
          x2 = x3;
          x3 = x4;
        }
      } else {
        for (var lo = 0u; lo < loc_len; lo++) {
          var v = 0.0;
          let base_i = i32(lo) - i32(pad);
          for (var kk = 0u; kk < kernel; kk++) {
            let li = base_i + i32(kk);
            if (li >= 0 && u32(li) < loc_len) {
              v += im_w[kk * c + ch] * im_loc[l_base + u32(li) * c + ch];
            }
          }
          if (lo == 0u) {
            anchor = v;
          } else {
            let d = v - anchor;
            s += d;
            q += d * d;
          }
        }
      }
      let cm = anchor + s * inv_l;
      let cv = max(q - s * s * inv_l, 0.0);
      let cl = f32(loc_len);
      if (t_n == 0.0) {
        t_n = cl;
        t_m = cm;
        t_v = cv;
      } else {
        let tot = t_n + cl;
        let delta = cm - t_m;
        t_m += delta * (cl / tot);
        t_v += cv + delta * delta * (t_n * cl / tot);
        t_n = tot;
      }
    }
  }

  let mv = moments256(t_n, t_m, t_v, bitcast<f32>(p.f), lid);
  let mean = mv.x;
  let rstd = mv.y;

  // Pass 2: recompute conv from L1/L2-hot im_loc, fuse norm + gate + val, write im_out once.
  if (valid) {
    for (var ch = lid; ch < c; ch += 256u) {
      let scale = rstd * im_nw[ch];
      let bias = im_nb[ch] - mean * scale;
      if (kernel == 1u) {
        let w0 = im_w[ch];
        for (var lo = 0u; lo < loc_len; lo++) {
          let src_i = min((lo * glo_len) / loc_len, glo_len - 1u);
          let l_idx = l_base + lo * c + ch;
          let g_idx = g_base + src_i * c + ch;
          let normed = (w0 * im_loc[l_idx]) * scale + bias;
          im_out[l_idx] = normed * im_gate[g_idx] + im_val[g_idx];
        }
      } else if (kernel == 5u) {
        let w0 = im_w[ch];
        let w1 = im_w[c + ch];
        let w2 = im_w[2u * c + ch];
        let w3 = im_w[3u * c + ch];
        let w4 = im_w[4u * c + ch];
        var x0 = 0.0;
        var x1 = 0.0;
        var x2 = im_loc[l_base + ch];
        var x3 = select(0.0, im_loc[l_base + c + ch], loc_len > 1u);
        for (var lo = 0u; lo < loc_len; lo++) {
          let x4 = select(0.0, im_loc[l_base + (lo + 2u) * c + ch], lo + 2u < loc_len);
          let v = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4;
          let src_i = min((lo * glo_len) / loc_len, glo_len - 1u);
          let l_idx = l_base + lo * c + ch;
          let g_idx = g_base + src_i * c + ch;
          let normed = v * scale + bias;
          im_out[l_idx] = normed * im_gate[g_idx] + im_val[g_idx];
          x0 = x1;
          x1 = x2;
          x2 = x3;
          x3 = x4;
        }
      } else {
        for (var lo = 0u; lo < loc_len; lo++) {
          var v = 0.0;
          let base_i = i32(lo) - i32(pad);
          for (var kk = 0u; kk < kernel; kk++) {
            let li = base_i + i32(kk);
            if (li >= 0 && u32(li) < loc_len) {
              v += im_w[kk * c + ch] * im_loc[l_base + u32(li) * c + ch];
            }
          }
          let src_i = min((lo * glo_len) / loc_len, glo_len - 1u);
          let l_idx = l_base + lo * c + ch;
          let g_idx = g_base + src_i * c + ch;
          let normed = v * scale + bias;
          im_out[l_idx] = normed * im_gate[g_idx] + im_val[g_idx];
        }
      }
    }
  }
}

// Adaptive average pool 1D summing 5 pyramid levels into global_f [other, dst_len, c].
// a: other_len, b: c, c: dst_len, d: len0, e: len1, f: len2, g: len3, h: len4.
// Grid: (ceil(c / 256), dst_len, other_len).

@group(0) @binding(0) var<storage, read> ap_s0: array<f32>;
@group(0) @binding(1) var<storage, read> ap_s1: array<f32>;
@group(0) @binding(2) var<storage, read> ap_s2: array<f32>;
@group(0) @binding(3) var<storage, read> ap_s3: array<f32>;
@group(0) @binding(4) var<storage, read> ap_s4: array<f32>;
@group(0) @binding(5) var<storage, read_write> ap_out: array<f32>;

@compute @workgroup_size(256)
fn avg_pool5(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let ch = wg.x * 256u + lid;
  let c = p.b;
  if (ch >= c) {
    return;
  }
  let o = wg.z;
  let pos = wg.y;
  let dst_len = p.c;
  var acc = 0.0;

  let b0 = o * p.d * c;
  let st0 = (pos * p.d) / dst_len;
  let en0 = min(((pos + 1u) * p.d + dst_len - 1u) / dst_len, p.d);
  let inv0 = 1.0 / f32(max(en0 - st0, 1u));
  for (var i = st0; i < en0; i++) {
    acc += ap_s0[b0 + i * c + ch] * inv0;
  }

  let b1 = o * p.e * c;
  let st1 = (pos * p.e) / dst_len;
  let en1 = min(((pos + 1u) * p.e + dst_len - 1u) / dst_len, p.e);
  let inv1 = 1.0 / f32(max(en1 - st1, 1u));
  for (var i = st1; i < en1; i++) {
    acc += ap_s1[b1 + i * c + ch] * inv1;
  }

  let b2 = o * p.f * c;
  let st2 = (pos * p.f) / dst_len;
  let en2 = min(((pos + 1u) * p.f + dst_len - 1u) / dst_len, p.f);
  let inv2 = 1.0 / f32(max(en2 - st2, 1u));
  for (var i = st2; i < en2; i++) {
    acc += ap_s2[b2 + i * c + ch] * inv2;
  }

  let b3 = o * p.g * c;
  let st3 = (pos * p.g) / dst_len;
  let en3 = min(((pos + 1u) * p.g + dst_len - 1u) / dst_len, p.g);
  let inv3 = 1.0 / f32(max(en3 - st3, 1u));
  for (var i = st3; i < en3; i++) {
    acc += ap_s3[b3 + i * c + ch] * inv3;
  }

  let b4 = o * p.h * c;
  let st4 = (pos * p.h) / dst_len;
  let en4 = min(((pos + 1u) * p.h + dst_len - 1u) / dst_len, p.h);
  let inv4 = 1.0 / f32(max(en4 - st4, 1u));
  for (var i = st4; i < en4; i++) {
    acc += ap_s4[b4 + i * c + ch] * inv4;
  }

  ap_out[(o * dst_len + pos) * c + ch] = acc;
}

// Generic adaptive average pool 1D add for depth != 5.
// a: other_len, b: c, c: dst_len, d: src_len, e: overwrite (0/1).
// Grid: (ceil(c / 256), dst_len, other_len).

@group(0) @binding(0) var<storage, read> apa_src: array<f32>;
@group(0) @binding(1) var<storage, read_write> apa_out: array<f32>;

@compute @workgroup_size(256)
fn avg_pool_add(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let ch = wg.x * 256u + lid;
  let c = p.b;
  if (ch >= c) {
    return;
  }
  let o = wg.z;
  let pos = wg.y;
  let dst_len = p.c;
  let src_len = p.d;
  let base = o * src_len * c;
  let st = (pos * src_len) / dst_len;
  let en = min(((pos + 1u) * src_len + dst_len - 1u) / dst_len, src_len);
  let inv = 1.0 / f32(max(en - st, 1u));
  var acc = 0.0;
  for (var i = st; i < en; i++) {
    acc += apa_src[base + i * c + ch] * inv;
  }
  let dst_idx = (o * dst_len + pos) * c + ch;
  apa_out[dst_idx] = select(apa_out[dst_idx] + acc, acc, p.e != 0u);
}

// Optional concat_block (PReLU(w * (mix + x) + b)) fused with [d0, d1, d_k] -> [d1, d0, d_k]
// transpose (zero-padding cols [d..d_k)). `mix` has row stride `g` (unpadded `d`).
// a: d0, b: d1, c: d, d: d_k, e: prelu bits, f: do_concat (0/1), g: mix_stride.
// Grid: (d1, d0, 1).

@group(0) @binding(0) var<storage, read> ct_mix: array<f32>;
@group(0) @binding(1) var<storage, read> ct_x: array<f32>;
@group(0) @binding(2) var<storage, read> ct_w: array<f32>;
@group(0) @binding(3) var<storage, read> ct_b: array<f32>;
@group(0) @binding(4) var<storage, read_write> ct_dst: array<f32>;

@compute @workgroup_size(64)
fn concat_transpose(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let j = wg.x;
  let i = wg.y;
  let d0 = p.a;
  let d1 = p.b;
  let d = p.c;
  let d_k = p.d;
  let prelu = bitcast<f32>(p.e);
  let do_concat = p.f != 0u;
  let row_idx = i * d1 + j;
  let mix_base = row_idx * p.g;
  let x_base = row_idx * d_k;
  let dst_base = (j * d0 + i) * d_k;

  for (var ch = lid; ch < d_k; ch += 64u) {
    var v = 0.0;
    if (ch < d) {
      if (do_concat) {
        let sum = ct_mix[mix_base + ch] + ct_x[x_base + ch];
        v = prelu_val(ct_w[ch] * sum + ct_b[ch], prelu);
      } else {
        v = ct_mix[mix_base + ch];
      }
    }
    ct_dst[dst_base + ch] = v;
  }
}

// Residual add and stride pack: dst[r, c] = src[r, c] + res[r, c] (zero-padding c in [d..d_k)).
// src stride is d_n; res and dst stride is d_k.
// a: rows, b: d, c: d_n, d: d_k.
// Grid: (ceil(rows / 4).min(65535), ceil(ceil(rows / 4) / 65535), 1).

@group(0) @binding(0) var<storage, read> ap_src: array<f32>;
@group(0) @binding(1) var<storage, read> ap_res: array<f32>;
@group(0) @binding(2) var<storage, read_write> ap_dst: array<f32>;

@compute @workgroup_size(256)
fn add_pack_res(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let row_in_wg = lid / 64u;
  let lane = lid % 64u;
  let row = (wg.y * 65535u + wg.x) * 4u + row_in_wg;
  if (row >= p.a) {
    return;
  }
  let d = p.b;
  let d_n = p.c;
  let d_k = p.d;
  let s_base = row * d_n;
  let r_base = row * d_k;
  for (var ch = lane; ch < d_k; ch += 64u) {
    var v = 0.0;
    if (ch < d) {
      v = ap_src[s_base + ch] + ap_res[r_base + ch];
    }
    ap_dst[r_base + ch] = v;
  }
}

// Coalesced shared-memory tiled Q/K/V PReLU + LayerNorm4D(eps=1e-5) for head_stride <= 48.
// Reads qp_in ONCE coalesced into qkv_tile [32, 49], normalizes in LDS, writes Q/K, and writes
// V^T [o * vh + c, s] with consecutive lanes writing consecutive `s` (100% coalesced).
// a: seq_len, b: other_len, c: hc, d: vh, e: qkv_all_n, f: qk_dim_p, g: seq_len_k, h: head_idx.
// Grid: (ceil(seq_len / 32), other_len, 1).

@group(0) @binding(0) var<storage, read> qp_in: array<f32>;
@group(0) @binding(1) var<storage, read> qp_hp: array<f32>;
@group(0) @binding(2) var<storage, read_write> qp_q: array<f32>;
@group(0) @binding(3) var<storage, read_write> qp_k: array<f32>;
@group(0) @binding(4) var<storage, read_write> qp_vt: array<f32>;

@compute @workgroup_size(256)
fn qkv_post_tiled(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let seq_len = p.a;
  let other_len = p.b;
  let hc = p.c;
  let vh = p.d;
  let qkv_all_n = p.e;
  let qk_dim_p = p.f;
  let seq_len_k = p.g;
  let head_idx = p.h;
  let head_stride = 2u * hc + vh;
  let h_off = head_idx * head_stride;
  let hp_len = 2u * head_stride + 3u;
  let hp_base = head_idx * hp_len;

  let s0 = wg.x * 32u;
  let o = wg.y;
  let qk_dim = other_len * hc;
  let v_dim = other_len * vh;
  let seq_len_n = ((seq_len + 63u) / 64u) * 64u;
  let v_dim_n = ((v_dim + 63u) / 64u) * 64u;

  // 1. Load per-head norm params and 32 rows of qp_in coalesced into LDS.
  if (lid < hp_len) {
    hp_lds[lid] = qp_hp[hp_base + lid];
  }
  let r_grp = lid / 64u;
  let c_lane = lid % 64u;
  let o_row_base = o * seq_len * qkv_all_n + h_off;
  for (var rb = 0u; rb < 32u; rb += 4u) {
    let r = rb + r_grp;
    let s = s0 + r;
    if (s < seq_len && c_lane < head_stride) {
      qkv_tile[r * 49u + c_lane] = qp_in[o_row_base + s * qkv_all_n + c_lane];
    }
  }
  workgroupBarrier();

  let qw_off = 0u;
  let qb_off = hc;
  let kw_off = 2u * hc;
  let kb_off = 3u * hc;
  let vw_off = 4u * hc;
  let vb_off = vw_off + vh;
  let qp_alpha = hp_lds[vb_off + vh];
  let kp_alpha = hp_lds[vb_off + vh + 1u];
  let vp_alpha = hp_lds[vb_off + vh + 2u];
  let inv_hc = 1.0 / f32(hc);
  let inv_vh = 1.0 / f32(vh);

  // 2. PReLU + LayerNorm4D in LDS: lanes 0..31 handle Q+K, lanes 32..63 handle V (disjoint slices).
  if (lid < 32u) {
    let r = lid;
    if (s0 + r < seq_len) {
      let row_l = r * 49u;
      var q_sum = 0.0;
      for (var ch = 0u; ch < hc; ch++) {
        let v = prelu_val(qkv_tile[row_l + ch], qp_alpha);
        qkv_tile[row_l + ch] = v;
        q_sum += v;
      }
      let q_mean = q_sum * inv_hc;
      var q_sq = 0.0;
      for (var ch = 0u; ch < hc; ch++) {
        let diff = qkv_tile[row_l + ch] - q_mean;
        q_sq += diff * diff;
      }
      let q_rstd = inverseSqrt(q_sq * inv_hc + 1e-5);
      for (var ch = 0u; ch < hc; ch++) {
        qkv_tile[row_l + ch] =
          (qkv_tile[row_l + ch] - q_mean) * q_rstd * hp_lds[qw_off + ch] + hp_lds[qb_off + ch];
      }

      var k_sum = 0.0;
      for (var ch = 0u; ch < hc; ch++) {
        let v = prelu_val(qkv_tile[row_l + hc + ch], kp_alpha);
        qkv_tile[row_l + hc + ch] = v;
        k_sum += v;
      }
      let k_mean = k_sum * inv_hc;
      var k_sq = 0.0;
      for (var ch = 0u; ch < hc; ch++) {
        let diff = qkv_tile[row_l + hc + ch] - k_mean;
        k_sq += diff * diff;
      }
      let k_rstd = inverseSqrt(k_sq * inv_hc + 1e-5);
      for (var ch = 0u; ch < hc; ch++) {
        qkv_tile[row_l + hc + ch] =
          (qkv_tile[row_l + hc + ch] - k_mean) * k_rstd * hp_lds[kw_off + ch] + hp_lds[kb_off + ch];
      }
    }
  } else if (lid < 64u) {
    let r = lid - 32u;
    if (s0 + r < seq_len) {
      let row_l = r * 49u + 2u * hc;
      var v_sum = 0.0;
      for (var ch = 0u; ch < vh; ch++) {
        let v = prelu_val(qkv_tile[row_l + ch], vp_alpha);
        qkv_tile[row_l + ch] = v;
        v_sum += v;
      }
      let v_mean = v_sum * inv_vh;
      var v_sq = 0.0;
      for (var ch = 0u; ch < vh; ch++) {
        let diff = qkv_tile[row_l + ch] - v_mean;
        v_sq += diff * diff;
      }
      let v_rstd = inverseSqrt(v_sq * inv_vh + 1e-5);
      for (var ch = 0u; ch < vh; ch++) {
        qkv_tile[row_l + ch] =
          (qkv_tile[row_l + ch] - v_mean) * v_rstd * hp_lds[vw_off + ch] + hp_lds[vb_off + ch];
      }
    }
  }
  workgroupBarrier();

  // 3. Write Q and K [s, o * hc + ch].
  let r_qk = lid / 32u;
  let c_qk = lid % 32u;
  if (c_qk < hc) {
    for (var rb = 0u; rb < 32u; rb += 8u) {
      let r = rb + r_qk;
      let s = s0 + r;
      if (s < seq_len) {
        let dst = s * qk_dim_p + o * hc + c_qk;
        qp_q[dst] = qkv_tile[r * 49u + c_qk];
        qp_k[dst] = qkv_tile[r * 49u + hc + c_qk];
      }
    }
  }

  // 4. Write V^T [o * vh + ch, s0 + r] with consecutive lanes writing consecutive `s` (coalesced!).
  let r_v = lid % 32u;
  let c_v0 = lid / 32u;
  let s_v = s0 + r_v;
  if (s_v < seq_len) {
    let lds_v_base = r_v * 49u + 2u * hc;
    let vt_o_base = o * vh * seq_len_k + s_v;
    for (var ch = c_v0; ch < vh; ch += 8u) {
      qp_vt[vt_o_base + ch * seq_len_k] = qkv_tile[lds_v_base + ch];
    }
  }

  // Zero tail columns [qk_dim..qk_dim_p) of Q and K once per row block.
  if (o == 0u && qk_dim_p > qk_dim) {
    for (var rb = 0u; rb < 32u; rb += 8u) {
      let s = s0 + rb + r_qk;
      if (s < seq_len) {
        for (var ch = qk_dim + c_qk; ch < qk_dim_p; ch += 32u) {
          let dst = s * qk_dim_p + ch;
          qp_q[dst] = 0.0;
          qp_k[dst] = 0.0;
        }
      }
    }
  }

  // Zero tail columns [seq_len..seq_len_k) of V^T once per o.
  if (s0 + 32u >= seq_len && seq_len_k > seq_len) {
    for (var ch = c_v0; ch < vh; ch += 8u) {
      let row = (o * vh + ch) * seq_len_k;
      for (var sp = seq_len + r_v; sp < seq_len_k; sp += 32u) {
        qp_vt[row + sp] = 0.0;
      }
    }
  }

  // Zero padded K rows [seq_len..seq_len_n) and padded V^T rows [v_dim..v_dim_n).
  let g_idx = (wg.y * nwg.x + wg.x) * 256u + lid;
  let g_stride = nwg.x * nwg.y * 256u;
  let k_pad = (seq_len_n - seq_len) * qk_dim_p;
  let k_pad_off = seq_len * qk_dim_p;
  for (var z = g_idx; z < k_pad; z += g_stride) {
    qp_k[k_pad_off + z] = 0.0;
  }
  let v_pad = (v_dim_n - v_dim) * seq_len_k;
  let v_pad_off = v_dim * seq_len_k;
  for (var z = g_idx; z < v_pad; z += g_stride) {
    qp_vt[v_pad_off + z] = 0.0;
  }
}

// Generic fallback for heads with 2*hc + vh > 48.
@compute @workgroup_size(64)
fn qkv_post(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let seq_len = p.a;
  let other_len = p.b;
  let hc = p.c;
  let vh = p.d;
  let qkv_all_n = p.e;
  let qk_dim_p = p.f;
  let seq_len_k = p.g;
  let head_idx = p.h;
  let total = other_len * seq_len;
  let qk_dim = other_len * hc;
  let v_dim = other_len * vh;
  let seq_len_n = ((seq_len + 63u) / 64u) * 64u;
  let v_dim_n = ((v_dim + 63u) / 64u) * 64u;

  let idx = (wg.y * 65535u + wg.x) * 64u + lid;
  let thread_stride = nwg.x * nwg.y * 64u;

  let head_stride = 2u * hc + vh;
  let h_off = head_idx * head_stride;
  let hp_base = head_idx * (2u * head_stride + 3u);
  let qw_off = hp_base;
  let qb_off = qw_off + hc;
  let kw_off = qb_off + hc;
  let kb_off = kw_off + hc;
  let vw_off = kb_off + hc;
  let vb_off = vw_off + vh;
  let qp_alpha = qp_hp[vb_off + vh];
  let kp_alpha = qp_hp[vb_off + vh + 1u];
  let vp_alpha = qp_hp[vb_off + vh + 2u];

  if (idx < total) {
    let o = idx / seq_len;
    let s = idx - o * seq_len;
    let row_base = idx * qkv_all_n + h_off;
    let inv_hc = 1.0 / f32(hc);
    let inv_vh = 1.0 / f32(vh);

    var q_sum = 0.0;
    for (var ch = 0u; ch < hc; ch++) {
      q_sum += prelu_val(qp_in[row_base + ch], qp_alpha);
    }
    let q_mean = q_sum * inv_hc;
    var q_sq = 0.0;
    for (var ch = 0u; ch < hc; ch++) {
      let d = prelu_val(qp_in[row_base + ch], qp_alpha) - q_mean;
      q_sq += d * d;
    }
    let q_rstd = inverseSqrt(q_sq * inv_hc + 1e-5);
    let q_dst = s * qk_dim_p + o * hc;
    for (var ch = 0u; ch < hc; ch++) {
      let v = prelu_val(qp_in[row_base + ch], qp_alpha);
      qp_q[q_dst + ch] = (v - q_mean) * q_rstd * qp_hp[qw_off + ch] + qp_hp[qb_off + ch];
    }

    var k_sum = 0.0;
    for (var ch = 0u; ch < hc; ch++) {
      k_sum += prelu_val(qp_in[row_base + hc + ch], kp_alpha);
    }
    let k_mean = k_sum * inv_hc;
    var k_sq = 0.0;
    for (var ch = 0u; ch < hc; ch++) {
      let d = prelu_val(qp_in[row_base + hc + ch], kp_alpha) - k_mean;
      k_sq += d * d;
    }
    let k_rstd = inverseSqrt(k_sq * inv_hc + 1e-5);
    for (var ch = 0u; ch < hc; ch++) {
      let v = prelu_val(qp_in[row_base + hc + ch], kp_alpha);
      qp_k[q_dst + ch] = (v - k_mean) * k_rstd * qp_hp[kw_off + ch] + qp_hp[kb_off + ch];
    }

    if (o == 0u) {
      for (var ch = qk_dim; ch < qk_dim_p; ch++) {
        qp_q[s * qk_dim_p + ch] = 0.0;
        qp_k[s * qk_dim_p + ch] = 0.0;
      }
    }

    let v_base = row_base + 2u * hc;
    var v_sum = 0.0;
    for (var ch = 0u; ch < vh; ch++) {
      v_sum += prelu_val(qp_in[v_base + ch], vp_alpha);
    }
    let v_mean = v_sum * inv_vh;
    var v_sq = 0.0;
    for (var ch = 0u; ch < vh; ch++) {
      let d = prelu_val(qp_in[v_base + ch], vp_alpha) - v_mean;
      v_sq += d * d;
    }
    let v_rstd = inverseSqrt(v_sq * inv_vh + 1e-5);
    let vt_col_base = o * vh * seq_len_k + s;
    for (var ch = 0u; ch < vh; ch++) {
      let v = prelu_val(qp_in[v_base + ch], vp_alpha);
      qp_vt[vt_col_base + ch * seq_len_k] =
        (v - v_mean) * v_rstd * qp_hp[vw_off + ch] + qp_hp[vb_off + ch];
    }

    if (s == 0u && seq_len_k > seq_len) {
      for (var ch = 0u; ch < vh; ch++) {
        let row = (o * vh + ch) * seq_len_k;
        for (var sp = seq_len; sp < seq_len_k; sp++) {
          qp_vt[row + sp] = 0.0;
        }
      }
    }
  }

  let k_pad = (seq_len_n - seq_len) * qk_dim_p;
  let k_pad_off = seq_len * qk_dim_p;
  for (var z = idx; z < k_pad; z += thread_stride) {
    qp_k[k_pad_off + z] = 0.0;
  }
  let v_pad = (v_dim_n - v_dim) * seq_len_k;
  let v_pad_off = v_dim * seq_len_k;
  for (var z = idx; z < v_pad; z += thread_stride) {
    qp_vt[v_pad_off + z] = 0.0;
  }
}

// Row softmax over scores [seq_len, scores_ld], scaling valid cols [0..seq_len) and zeroing
// padded cols [seq_len..seq_len_k).
// a: seq_len, b: scores_ld, c: seq_len_k, d: scale bits.
// Grid: (seq_len, 1, 1).

@group(0) @binding(0) var<storage, read_write> sm_s: array<f32>;

@compute @workgroup_size(256)
fn softmax_rows(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let row = wg.x;
  let seq_len = p.a;
  let ld = p.b;
  let seq_len_k = p.c;
  let scale = bitcast<f32>(p.d);
  let base = row * ld;

  var m = -3.0e38;
  for (var i = lid; i < seq_len; i += 256u) {
    m = max(m, sm_s[base + i] * scale);
  }
  let row_max = max256(m, lid);

  var acc = 0.0;
  for (var i = lid; i < seq_len; i += 256u) {
    let e = exp(sm_s[base + i] * scale - row_max);
    sm_s[base + i] = e;
    acc += e;
  }
  let inv = 1.0 / sum256(acc, lid);

  for (var i = lid; i < seq_len; i += 256u) {
    sm_s[base + i] *= inv;
  }
  for (var i = seq_len + lid; i < seq_len_k; i += 256u) {
    sm_s[base + i] = 0.0;
  }
}

// Scatters head context ctx [seq_len, v_dim_n] into concat [other_len, seq_len, d_k] at h * vh,
// zeroing [d..d_k) when is_last != 0.
// a: seq_len, b: other_len, c: vh, d: v_dim_n, e: d_k, f: h_off | (is_last << 16), g: d.
// Grid: (seq_len, other_len, 1).

@group(0) @binding(0) var<storage, read> sc_ctx: array<f32>;
@group(0) @binding(1) var<storage, read_write> sc_out: array<f32>;

@compute @workgroup_size(64)
fn scatter_ctx(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let s = wg.x;
  let o = wg.y;
  let seq_len = p.a;
  let vh = p.c;
  let v_dim_n = p.d;
  let d_k = p.e;
  let h_off = p.f & 0xffffu;
  let is_last = (p.f >> 16u) != 0u;
  let d = p.g;
  let src_base = s * v_dim_n + o * vh;
  let dst_base = (o * seq_len + s) * d_k;

  for (var ch = lid; ch < vh; ch += 64u) {
    sc_out[dst_base + h_off + ch] = sc_ctx[src_base + ch];
  }
  if (is_last) {
    for (var ch = d + lid; ch < d_k; ch += 64u) {
      sc_out[dst_base + ch] = 0.0;
    }
  }
}

// Fused out_proj PReLU + LayerNorm4D(eps=1e-5) + residual add into dst [rows, d_k].
// a: rows, b: d, c: d_n, d: d_k, e: prelu bits.
// Grid: (rows.min(65535), ceil(rows / 65535), 1).

@group(0) @binding(0) var<storage, read> op_src: array<f32>;
@group(0) @binding(1) var<storage, read> op_nw: array<f32>;
@group(0) @binding(2) var<storage, read> op_nb: array<f32>;
@group(0) @binding(3) var<storage, read_write> op_dst: array<f32>;

@compute @workgroup_size(64)
fn out_proj_post(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let row = wg.y * 65535u + wg.x;
  let valid = row < p.a;
  let d = p.b;
  let d_n = p.c;
  let d_k = p.d;
  let alpha = bitcast<f32>(p.e);
  let inv_d = 1.0 / f32(d);
  let s_base = row * d_n;
  let r_base = row * d_k;

  var s = 0.0;
  if (valid) {
    for (var ch = lid; ch < d; ch += 64u) {
      s += prelu_val(op_src[s_base + ch], alpha);
    }
  }
  let mean = sum64(s, lid) * inv_d;

  var sq = 0.0;
  if (valid) {
    for (var ch = lid; ch < d; ch += 64u) {
      let diff = prelu_val(op_src[s_base + ch], alpha) - mean;
      sq += diff * diff;
    }
  }
  let rstd = inverseSqrt(sum64(sq, lid) * inv_d + 1e-5);

  if (valid) {
    for (var ch = lid; ch < d_k; ch += 64u) {
      if (ch < d) {
        let v = prelu_val(op_src[s_base + ch], alpha);
        op_dst[r_base + ch] += (v - mean) * rstd * op_nw[ch] + op_nb[ch];
      } else {
        op_dst[r_base + ch] = 0.0;
      }
    }
  }
}

// LayerNorm4D(src, eps=1e-5) + res written transposed [d0, d1, d_k] -> [d1, d0, d_k].
// a: d0, b: d1, c: d, d: d_k.
// Grid: (d1, d0, 1).

@group(0) @binding(0) var<storage, read> lt_src: array<f32>;
@group(0) @binding(1) var<storage, read> lt_res: array<f32>;
@group(0) @binding(2) var<storage, read> lt_nw: array<f32>;
@group(0) @binding(3) var<storage, read> lt_nb: array<f32>;
@group(0) @binding(4) var<storage, read_write> lt_dst: array<f32>;

@compute @workgroup_size(64)
fn ln_add_res_transpose(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let j = wg.x;
  let i = wg.y;
  let d0 = p.a;
  let d1 = p.b;
  let d = p.c;
  let d_k = p.d;
  let inv_d = 1.0 / f32(d);
  let s_base = (i * d1 + j) * d_k;
  let d_base = (j * d0 + i) * d_k;

  var s = 0.0;
  for (var ch = lid; ch < d; ch += 64u) {
    s += lt_src[s_base + ch];
  }
  let mean = sum64(s, lid) * inv_d;

  var sq = 0.0;
  for (var ch = lid; ch < d; ch += 64u) {
    let diff = lt_src[s_base + ch] - mean;
    sq += diff * diff;
  }
  let rstd = inverseSqrt(sum64(sq, lid) * inv_d + 1e-5);

  for (var ch = lid; ch < d_k; ch += 64u) {
    var v = 0.0;
    if (ch < d) {
      v = lt_res[s_base + ch] + (lt_src[s_base + ch] - mean) * rstd * lt_nw[ch] + lt_nb[ch];
    }
    lt_dst[d_base + ch] = v;
  }
}

// In-place LayerNorm4D(src, eps=1e-5) + dst (final separator iteration, no transpose).
// a: rows, b: d, c: d_k.
// Grid: (rows.min(65535), ceil(rows / 65535), 1).

@group(0) @binding(0) var<storage, read> li_src: array<f32>;
@group(0) @binding(1) var<storage, read> li_nw: array<f32>;
@group(0) @binding(2) var<storage, read> li_nb: array<f32>;
@group(0) @binding(3) var<storage, read_write> li_dst: array<f32>;

@compute @workgroup_size(64)
fn ln_add_res_inplace(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let row = wg.y * 65535u + wg.x;
  let valid = row < p.a;
  let d = p.b;
  let d_k = p.c;
  let inv_d = 1.0 / f32(d);
  let base = row * d_k;

  var s = 0.0;
  if (valid) {
    for (var ch = lid; ch < d; ch += 64u) {
      s += li_src[base + ch];
    }
  }
  let mean = sum64(s, lid) * inv_d;

  var sq = 0.0;
  if (valid) {
    for (var ch = lid; ch < d; ch += 64u) {
      let diff = li_src[base + ch] - mean;
      sq += diff * diff;
    }
  }
  let rstd = inverseSqrt(sum64(sq, lid) * inv_d + 1e-5);

  if (valid) {
    for (var ch = lid; ch < d_k; ch += 64u) {
      if (ch < d) {
        li_dst[base + ch] += (li_src[base + ch] - mean) * rstd * li_nw[ch] + li_nb[ch];
      } else {
        li_dst[base + ch] = 0.0;
      }
    }
  }
}

// Final-iteration LayerNorm4D(src, eps=1e-5) + res written unpadded [rows, d] straight for
// readback (avoids padded readback and CPU unpad copy).
// a: rows, b: d, c: d_k.
// Grid: (rows.min(65535), ceil(rows / 65535), 1).

@group(0) @binding(0) var<storage, read> lp_src: array<f32>;
@group(0) @binding(1) var<storage, read> lp_res: array<f32>;
@group(0) @binding(2) var<storage, read> lp_nw: array<f32>;
@group(0) @binding(3) var<storage, read> lp_nb: array<f32>;
@group(0) @binding(4) var<storage, read_write> lp_dst: array<f32>;

@compute @workgroup_size(64)
fn ln_add_res_pack(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let row = wg.y * 65535u + wg.x;
  let valid = row < p.a;
  let d = p.b;
  let d_k = p.c;
  let inv_d = 1.0 / f32(d);
  let s_base = row * d_k;
  let d_base = row * d;

  var s = 0.0;
  if (valid) {
    for (var ch = lid; ch < d; ch += 64u) {
      s += lp_src[s_base + ch];
    }
  }
  let mean = sum64(s, lid) * inv_d;

  var sq = 0.0;
  if (valid) {
    for (var ch = lid; ch < d; ch += 64u) {
      let diff = lp_src[s_base + ch] - mean;
      sq += diff * diff;
    }
  }
  let rstd = inverseSqrt(sum64(sq, lid) * inv_d + 1e-5);

  if (valid) {
    for (var ch = lid; ch < d; ch += 64u) {
      lp_dst[d_base + ch] =
        lp_res[s_base + ch] + (lp_src[s_base + ch] - mean) * rstd * lp_nw[ch] + lp_nb[ch];
    }
  }
}
