// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Portable FXC-safe kernels for DBS-TIGER-DnR separator (no f16 extension, no subgroups).
// All 1x1 convs and attention Q@K^T / Attn@V GEMMs reuse Pass::gemm.

var<workgroup> red: array<f32, 256>;
var<workgroup> red_n: array<f32, 256>;
var<workgroup> red_m: array<f32, 256>;
var<workgroup> red_v: array<f32, 256>;
// Padded stride 49 eliminates bank conflicts on 32x48 Q/K/V tile transposes (gcd(49, 32) == 1).
var<workgroup> qkv_tile: array<f32, 1568>; // 32 * 49
var<workgroup> hp_lds: array<f32, 99>;     // 2 * 48 + 3

fn chan_merge(acc: vec3<f32>, n2: f32, m2: f32, v2: f32) -> vec3<f32> {
  if (n2 <= 0.0) {
    return acc;
  }
  if (acc.x == 0.0) {
    return vec3(n2, m2, v2);
  }
  let tot = acc.x + n2;
  let delta = m2 - acc.y;
  return vec3(tot, acc.y + delta * (n2 / tot), acc.z + v2 + delta * delta * (acc.x * n2 / tot));
}

fn shifted_step(acc: vec3<f32>, v: f32, lo: u32) -> vec3<f32> {
  if (lo == 0u) {
    return vec3(v, 0.0, 0.0);
  }
  let d = v - acc.x;
  return vec3(acc.x, acc.y + d, acc.z + d * d);
}

fn chan_push_shifted(t: vec3<f32>, s: vec3<f32>, len: u32, inv_l: f32) -> vec3<f32> {
  return chan_merge(t, f32(len), s.x + s.y * inv_l, max(s.z - s.y * s.y * inv_l, 0.0));
}

// Parallel Chan merge of per-thread (count, mean, m2) moments -> vec2(mean, rstd).
fn moments256(n: f32, mean: f32, m2: f32, eps: f32, lid: u32) -> vec2<f32> {
  red_n[lid] = n;
  red_m[lid] = mean;
  red_v[lid] = m2;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) {
      let merged = chan_merge(
        vec3(red_n[lid], red_m[lid], red_v[lid]),
        red_n[lid + s],
        red_m[lid + s],
        red_v[lid + s],
      );
      red_n[lid] = merged.x;
      red_m[lid] = merged.y;
      red_v[lid] = merged.z;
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

  var t_acc = vec3(0.0);
  if (valid) {
    for (var ch = lid; ch < c; ch += 256u) {
      var s_acc = vec3(gln_x[base + ch], 0.0, 0.0);
      for (var t = 1u; t < len; t++) {
        s_acc = shifted_step(s_acc, gln_x[base + t * c + ch], t);
      }
      t_acc = chan_push_shifted(t_acc, s_acc, len, inv_l);
    }
  }
  let mv = moments256(t_acc.x, t_acc.y, t_acc.z, bitcast<f32>(p.c), lid);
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
) -> vec3<f32> {
  let pad = kernel / 2u;
  var acc = vec3(0.0);
  if (kernel == 1u && stride == 1u) {
    let w0 = dw_w[ch];
    for (var lo = 0u; lo < out_len; lo++) {
      acc = shifted_step(acc, w0 * dw_x[in_base + lo * c + ch] + bv, lo);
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
      acc = shifted_step(acc, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, lo);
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
      acc = shifted_step(acc, bv + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4, lo);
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
      acc = shifted_step(acc, v, lo);
    }
  }
  return acc;
}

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
  var t_acc = vec3(0.0);
  if (valid) {
    for (var ch = lid; ch < c; ch += 256u) {
      let bv = select(0.0, dw_b[ch], has_bias);
      let s_acc = dw_pass1_stats(in_base, in_len, out_len, c, ch, kernel, stride, bv);
      t_acc = chan_push_shifted(t_acc, s_acc, out_len, inv_l);
    }
  }

  let mv = moments256(t_acc.x, t_acc.y, t_acc.z, bitcast<f32>(p.e), lid);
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

  var tg_acc = vec3(0.0);
  var tv_acc = vec3(0.0);
  if (valid) {
    for (var ch = lid; ch < c; ch += 256u) {
      var sg_acc = vec3(0.0);
      var sv_acc = vec3(0.0);
      if (kernel == 1u) {
        let gw0 = gp_p[gw_off + ch];
        let vw0 = gp_p[vw_off + ch];
        for (var lo = 0u; lo < in_len; lo++) {
          let x = gp_x[base + lo * c + ch];
          sg_acc = shifted_step(sg_acc, gw0 * x, lo);
          sv_acc = shifted_step(sv_acc, vw0 * x, lo);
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
          sg_acc = shifted_step(sg_acc, gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4, lo);
          sv_acc = shifted_step(sv_acc, vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4, lo);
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
          sg_acc = shifted_step(sg_acc, vg, lo);
          sv_acc = shifted_step(sv_acc, vv, lo);
        }
      }
      tg_acc = chan_push_shifted(tg_acc, sg_acc, in_len, inv_l);
      tv_acc = chan_push_shifted(tv_acc, sv_acc, in_len, inv_l);
    }
  }

  let eps = bitcast<f32>(p.e);
  let mg = moments256(tg_acc.x, tg_acc.y, tg_acc.z, eps, lid);
  let mv = moments256(tv_acc.x, tv_acc.y, tv_acc.z, eps, lid);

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

// Bindings 0 and 1 reuse `dw_x` and `dw_w` so `dw_pass1_stats` is shared with `dw_conv_norm`.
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

  // Pass 1: compute shifted moments straight from dw_x (no write to im_out).
  var t_acc = vec3(0.0);
  if (valid) {
    for (var ch = lid; ch < c; ch += 256u) {
      let s_acc = dw_pass1_stats(l_base, loc_len, loc_len, c, ch, kernel, 1u, 0.0);
      t_acc = chan_push_shifted(t_acc, s_acc, loc_len, inv_l);
    }
  }

  let mv = moments256(t_acc.x, t_acc.y, t_acc.z, bitcast<f32>(p.f), lid);
  let mean = mv.x;
  let rstd = mv.y;

  // Pass 2: recompute conv from L1/L2-hot dw_x, fuse norm + gate + val, write im_out once.
  if (valid) {
    for (var ch = lid; ch < c; ch += 256u) {
      let scale = rstd * im_nw[ch];
      let bias = im_nb[ch] - mean * scale;
      if (kernel == 1u) {
        let w0 = dw_w[ch];
        for (var lo = 0u; lo < loc_len; lo++) {
          let src_i = min((lo * glo_len) / loc_len, glo_len - 1u);
          let l_idx = l_base + lo * c + ch;
          let g_idx = g_base + src_i * c + ch;
          let normed = (w0 * dw_x[l_idx]) * scale + bias;
          im_out[l_idx] = normed * im_gate[g_idx] + im_val[g_idx];
        }
      } else if (kernel == 5u) {
        let w0 = dw_w[ch];
        let w1 = dw_w[c + ch];
        let w2 = dw_w[2u * c + ch];
        let w3 = dw_w[3u * c + ch];
        let w4 = dw_w[4u * c + ch];
        var x0 = 0.0;
        var x1 = 0.0;
        var x2 = dw_x[l_base + ch];
        var x3 = select(0.0, dw_x[l_base + c + ch], loc_len > 1u);
        for (var lo = 0u; lo < loc_len; lo++) {
          let x4 = select(0.0, dw_x[l_base + (lo + 2u) * c + ch], lo + 2u < loc_len);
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
              v += dw_w[kk * c + ch] * dw_x[l_base + u32(li) * c + ch];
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

fn avg_pool_bounds(pos: u32, src_len: u32, dst_len: u32) -> vec2<u32> {
  return vec2((pos * src_len) / dst_len, min(((pos + 1u) * src_len + dst_len - 1u) / dst_len, src_len));
}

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

  let r0 = avg_pool_bounds(pos, p.d, dst_len);
  let inv0 = 1.0 / f32(max(r0.y - r0.x, 1u));
  for (var i = r0.x; i < r0.y; i++) { acc += ap_s0[(o * p.d + i) * c + ch] * inv0; }

  let r1 = avg_pool_bounds(pos, p.e, dst_len);
  let inv1 = 1.0 / f32(max(r1.y - r1.x, 1u));
  for (var i = r1.x; i < r1.y; i++) { acc += ap_s1[(o * p.e + i) * c + ch] * inv1; }

  let r2 = avg_pool_bounds(pos, p.f, dst_len);
  let inv2 = 1.0 / f32(max(r2.y - r2.x, 1u));
  for (var i = r2.x; i < r2.y; i++) { acc += ap_s2[(o * p.f + i) * c + ch] * inv2; }

  let r3 = avg_pool_bounds(pos, p.g, dst_len);
  let inv3 = 1.0 / f32(max(r3.y - r3.x, 1u));
  for (var i = r3.x; i < r3.y; i++) { acc += ap_s3[(o * p.g + i) * c + ch] * inv3; }

  let r4 = avg_pool_bounds(pos, p.h, dst_len);
  let inv4 = 1.0 / f32(max(r4.y - r4.x, 1u));
  for (var i = r4.x; i < r4.y; i++) { acc += ap_s4[(o * p.h + i) * c + ch] * inv4; }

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
  let rng = avg_pool_bounds(pos, src_len, dst_len);
  let inv = 1.0 / f32(max(rng.y - rng.x, 1u));
  var acc = 0.0;
  for (var i = rng.x; i < rng.y; i++) {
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

fn ln_in_lds(row_l: u32, n: u32, inv_n: f32, w_off: u32, b_off: u32, alpha: f32) {
  var sum = 0.0;
  for (var ch = 0u; ch < n; ch++) {
    let v = prelu_val(qkv_tile[row_l + ch], alpha);
    qkv_tile[row_l + ch] = v;
    sum += v;
  }
  let mean = sum * inv_n;
  var sq = 0.0;
  for (var ch = 0u; ch < n; ch++) {
    let diff = qkv_tile[row_l + ch] - mean;
    sq += diff * diff;
  }
  let rstd = inverseSqrt(sq * inv_n + 1e-5);
  for (var ch = 0u; ch < n; ch++) {
    qkv_tile[row_l + ch] = (qkv_tile[row_l + ch] - mean) * rstd * hp_lds[w_off + ch] + hp_lds[b_off + ch];
  }
}

fn qkv_ln_stats(base: u32, len: u32, inv_len: f32, alpha: f32) -> vec2<f32> {
  var sum = 0.0;
  for (var ch = 0u; ch < len; ch++) {
    sum += prelu_val(qp_in[base + ch], alpha);
  }
  let mean = sum * inv_len;
  var sq = 0.0;
  for (var ch = 0u; ch < len; ch++) {
    let d = prelu_val(qp_in[base + ch], alpha) - mean;
    sq += d * d;
  }
  return vec2(mean, inverseSqrt(sq * inv_len + 1e-5));
}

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
    if (s0 + lid < seq_len) {
      let row_l = lid * 49u;
      ln_in_lds(row_l, hc, inv_hc, qw_off, qb_off, qp_alpha);
      ln_in_lds(row_l + hc, hc, inv_hc, kw_off, kb_off, kp_alpha);
    }
  } else if (lid < 64u) {
    let r = lid - 32u;
    if (s0 + r < seq_len) {
      ln_in_lds(r * 49u + 2u * hc, vh, inv_vh, vw_off, vb_off, vp_alpha);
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

    let q_mv = qkv_ln_stats(row_base, hc, inv_hc, qp_alpha);
    let q_dst = s * qk_dim_p + o * hc;
    for (var ch = 0u; ch < hc; ch++) {
      let v = prelu_val(qp_in[row_base + ch], qp_alpha);
      qp_q[q_dst + ch] = (v - q_mv.x) * q_mv.y * qp_hp[qw_off + ch] + qp_hp[qb_off + ch];
    }

    let k_mv = qkv_ln_stats(row_base + hc, hc, inv_hc, kp_alpha);
    for (var ch = 0u; ch < hc; ch++) {
      let v = prelu_val(qp_in[row_base + hc + ch], kp_alpha);
      qp_k[q_dst + ch] = (v - k_mv.x) * k_mv.y * qp_hp[kw_off + ch] + qp_hp[kb_off + ch];
    }

    if (o == 0u) {
      for (var ch = qk_dim; ch < qk_dim_p; ch++) {
        qp_q[s * qk_dim_p + ch] = 0.0;
        qp_k[s * qk_dim_p + ch] = 0.0;
      }
    }

    let v_base = row_base + 2u * hc;
    let v_mv = qkv_ln_stats(v_base, vh, inv_vh, vp_alpha);
    let vt_col_base = o * vh * seq_len_k + s;
    for (var ch = 0u; ch < vh; ch++) {
      let v = prelu_val(qp_in[v_base + ch], vp_alpha);
      qp_vt[vt_col_base + ch * seq_len_k] =
        (v - v_mv.x) * v_mv.y * qp_hp[vw_off + ch] + qp_hp[vb_off + ch];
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
