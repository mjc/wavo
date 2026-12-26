// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

// @section half
// Shared binary16 rounding and packing helpers.

// Rounds to the nearest f16, ties to even, keeping the f32 exponent past binary16's range.
// Written by hand because NVIDIA's Vulkan driver folds unpack2x16float(pack2x16float(x)) into x
// and AMD's truncates. Normal halves keep 10 mantissa bits; subnormals are multiples of 2^-24.
fn to_half(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  let normal = bitcast<f32>((b + 0xfffu + ((b >> 13u) & 1u)) & 0xffffe000u);
  return select(normal, round(x * 0x1p24) * 0x1p-24, abs(x) < 0x1p-14);
}

fn half4(v: vec4<f32>) -> vec4<f32> {
  return vec4(to_half(v.x), to_half(v.y), to_half(v.z), to_half(v.w));
}

fn pack_half2(a: f32, b: f32) -> u32 {
  return pack2x16float(vec2(to_half(a), to_half(b)));
}

// @section half_pack4
// Shared 4×f16 <-> vec2<u32> pack/unpack helpers (kept out of half.wgsl so F32-staged gemm has no
// pack2x16float).

fn pack4(v: vec4<f32>) -> vec2<u32> {
  return vec2(pack2x16float(v.xy), pack2x16float(v.zw));
}

fn unpack4(u: vec2<u32>) -> vec4<f32> {
  return vec4(unpack2x16float(u.x), unpack2x16float(u.y));
}

// @section lane_reduce8
// Shared 8-lane vec2<f32> subgroup reductions for flash_causal, flash_sg, and relative_f16.

fn max_lanes(v: vec2<f32>) -> vec2<f32> {
  var r = max(v, subgroupShuffleXor(v, 1u));
  r = max(r, subgroupShuffleXor(r, 2u));
  return max(r, subgroupShuffleXor(r, 4u));
}

fn sum_lanes(v: vec2<f32>) -> vec2<f32> {
  var r = v + subgroupShuffleXor(v, 1u);
  r += subgroupShuffleXor(r, 2u);
  return r + subgroupShuffleXor(r, 4u);
}

fn vec4_max(v: vec4<f32>) -> f32 {
  return max(max(v.x, v.y), max(v.z, v.w));
}

struct OnlineSoftmax {
  m: vec2<f32>,
  alpha: vec2<f32>,
  e0: vec4<f32>,
  e1: vec4<f32>,
  sum: vec2<f32>,
}

fn online_softmax_exp2(
  m: vec2<f32>,
  sum: vec2<f32>,
  x0: vec4<f32>,
  x1: vec4<f32>,
) -> OnlineSoftmax {
  let row_max = vec2(vec4_max(x0), vec4_max(x1));
  let top = max(m, max_lanes(row_max));
  let alpha = exp2(m - top);
  let e0 = exp2(x0 - top.x);
  let e1 = exp2(x1 - top.y);
  let next_sum = sum * alpha + vec2(dot(e0, vec4(1.0)), dot(e1, vec4(1.0)));
  return OnlineSoftmax(top, alpha, e0, e1, next_sum);
}

// @section flash_sg_tile
// Shared workgroup tiles, query-pair packing, and QK scoring for flash_causal and flash_sg.

// K as [col][key quad], later V as [key][col quad], packed as 4×f16 (4 KiB).
var<workgroup> fk: array<vec2<u32>, 512>;
// Exponentiated block probabilities P[32 keys][16 query pairs] (4 KiB).
var<workgroup> fp: array<vec2<f32>, 512>;

fn pack_q_pair(x: vec4<f32>, y: vec4<f32>) -> vec4<u32> {
  return vec4(
    pack2x16float(vec2(x.x, y.x)),
    pack2x16float(vec2(x.y, y.y)),
    pack2x16float(vec2(x.z, y.z)),
    pack2x16float(vec2(x.w, y.w)),
  );
}

fn score_chunk(qc: vec4<u32>, col_base: u32, row_base: u32, lx: u32) -> array<vec4<f32>, 2> {
  var s0 = vec4(0.0);
  var s1 = vec4(0.0);
  for (var col = 0u; col < 8u; col++) {
    let src = row_base + col;
    let qv = array(
      subgroupShuffle(qc.x, src),
      subgroupShuffle(qc.y, src),
      subgroupShuffle(qc.z, src),
      subgroupShuffle(qc.w, src),
    );
    for (var i = 0u; i < 4u; i++) {
      let c = col_base + col * 4u + i;
      let q = unpack2x16float(qv[i]);
      let k = unpack4(fk[c * 8u + lx]);
      s0 += q.x * k;
      s1 += q.y * k;
    }
  }
  return array(s0, s1);
}

// @section reduce_wg
// Portable `WG`-thread workgroup dynamic reduction (sum or max).

var<workgroup> red: array<f32, WG>;
fn reduce(v: f32, lid: u32, is_max: bool) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s >>= 1u) {
    if (lid < s) {
      if (is_max) { red[lid] = max(red[lid], red[lid + s]); } else { red[lid] += red[lid + s]; }
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

// @section reduce_wg_sg
// Subgroup `WG`-thread workgroup dynamic reduction (sum or max).

var<workgroup> red: array<f32, WG>;
fn reduce(v: f32, lid: u32, is_max: bool) -> f32 {
  let width = subgroupAdd(1u);
  let r = select(subgroupAdd(v), subgroupMax(v), is_max);
  if (width >= WG) {
    workgroupBarrier();
    return r;
  }
  let count = WG / width;
  let sl = lid % width;
  if (sl == 0u) { red[lid / width] = r; }
  workgroupBarrier();
  var t: f32;
  if (count <= width) {
    let p = red[select(0u, sl, sl < count)];
    let pad = select(0.0, -3.0e38, is_max);
    let masked = select(pad, p, sl < count);
    t = select(subgroupAdd(masked), subgroupMax(masked), is_max);
  } else {
    t = red[0];
    for (var i = 1u; i < count; i++) {
      if (is_max) { t = max(t, red[i]); } else { t += red[i]; }
    }
  }
  workgroupBarrier();
  return t;
}

// @section combine_weights
// Shared split-attention part weight calculation for `decode_combine` and `q3b_combine`.

var<workgroup> cb_w: array<f32, 256>;

fn combine_weights_128(base: u32, stride: u32, hd: u32, parts: u32, lid: u32) -> f32 {
  var mc = -3.0e38;
  var lc = 0.0;
  if (lid < parts) {
    let at = base + lid * stride + hd;
    mc = cb_part[at];
    lc = cb_part[at + 1u];
  }
  let m = reduce(mc, lid, true);
  let w = select(0.0, exp(mc - m), lid < parts);
  cb_w[lid] = w;
  return 1.0 / reduce(w * lc, lid, false);
}

fn combine_weights_256(base: u32, stride: u32, hd: u32, parts: u32, lid: u32) {
  if (lid == 0u) {
    var m = -3.0e38;
    for (var c = 0u; c < parts; c++) { m = max(m, cb_part[base + c * stride + hd]); }
    var l = 0.0;
    for (var c = 0u; c < parts; c++) {
      let at = base + c * stride + hd;
      let w = exp(cb_part[at] - m);
      cb_w[c] = w;
      l += w * cb_part[at + 1u];
    }
    let inv = 1.0 / l;
    for (var c = 0u; c < parts; c++) { cb_w[c] *= inv; }
  }
  workgroupBarrier();
}

// @section max64
// Portable 64-thread max reduction (matches emit_reduce("max64", 64, "red", Max, Portable)).

fn max64(v: f32, lid: u32) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (lid < s) {
      red[lid] = max(red[lid], red[lid + s]);
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}

// @section max64_sg
// Subgroup 64-thread max reduction with a 32 B LDS fallback for subgroups < 64 lanes.

fn max64(v: f32, lid: u32) -> f32 {
  let width = subgroupAdd(1u);
  let r = subgroupMax(v);
  if (width >= 64u) {
    return r;
  }
  let count = 64u / width;
  if (lid % width == 0u) { red8[lid / width] = r; }
  workgroupBarrier();
  var t = red8[0];
  for (var i = 1u; i < count; i++) { t = max(t, red8[i]); }
  workgroupBarrier();
  return t;
}

// @section kv_dot_k
// 8-wide unrolled F16 pair K dot product (non-transposed layout, matches emit_kv_dot_k).

fn kv_dot_k(kp: u32, pairs: u32) -> f32 {
  var acc0 = 0.0;
  var i = 0u;
  for (; i + 7u < pairs; i += 8u) {
    let kv0 = unpack2x16float(at_kv[kp + i]);
    let kv1 = unpack2x16float(at_kv[kp + (i + 1u)]);
    let kv2 = unpack2x16float(at_kv[kp + (i + 2u)]);
    let kv3 = unpack2x16float(at_kv[kp + (i + 3u)]);
    let kv4 = unpack2x16float(at_kv[kp + (i + 4u)]);
    let kv5 = unpack2x16float(at_kv[kp + (i + 5u)]);
    let kv6 = unpack2x16float(at_kv[kp + (i + 6u)]);
    let kv7 = unpack2x16float(at_kv[kp + (i + 7u)]);
    acc0 += att_q[2u * i] * kv0.x + att_q[2u * i + 1u] * kv0.y;
    acc0 += att_q[2u * i + 2u] * kv1.x + att_q[2u * i + 3u] * kv1.y;
    acc0 += att_q[2u * i + 4u] * kv2.x + att_q[2u * i + 5u] * kv2.y;
    acc0 += att_q[2u * i + 6u] * kv3.x + att_q[2u * i + 7u] * kv3.y;
    acc0 += att_q[2u * i + 8u] * kv4.x + att_q[2u * i + 9u] * kv4.y;
    acc0 += att_q[2u * i + 10u] * kv5.x + att_q[2u * i + 11u] * kv5.y;
    acc0 += att_q[2u * i + 12u] * kv6.x + att_q[2u * i + 13u] * kv6.y;
    acc0 += att_q[2u * i + 14u] * kv7.x + att_q[2u * i + 15u] * kv7.y;
  }
  for (; i < pairs; i++) {
    let k = unpack2x16float(at_kv[kp + i]);
    acc0 += att_q[2u * i] * k.x + att_q[2u * i + 1u] * k.y;
  }
  return acc0;
}

// @section kv_dot_k_t
// 8-wide unrolled F16 pair K dot product (transposed layout, matches emit_kv_dot_k).

fn kv_dot_k(kp: u32, cols: u32, pairs: u32) -> f32 {
  var acc0 = 0.0;
  var i = 0u;
  for (; i + 7u < pairs; i += 8u) {
    let kv0 = unpack2x16float(at_kv[kp + i * cols]);
    let kv1 = unpack2x16float(at_kv[kp + (i + 1u) * cols]);
    let kv2 = unpack2x16float(at_kv[kp + (i + 2u) * cols]);
    let kv3 = unpack2x16float(at_kv[kp + (i + 3u) * cols]);
    let kv4 = unpack2x16float(at_kv[kp + (i + 4u) * cols]);
    let kv5 = unpack2x16float(at_kv[kp + (i + 5u) * cols]);
    let kv6 = unpack2x16float(at_kv[kp + (i + 6u) * cols]);
    let kv7 = unpack2x16float(at_kv[kp + (i + 7u) * cols]);
    acc0 += att_q[2u * i] * kv0.x + att_q[2u * i + 1u] * kv0.y;
    acc0 += att_q[2u * i + 2u] * kv1.x + att_q[2u * i + 3u] * kv1.y;
    acc0 += att_q[2u * i + 4u] * kv2.x + att_q[2u * i + 5u] * kv2.y;
    acc0 += att_q[2u * i + 6u] * kv3.x + att_q[2u * i + 7u] * kv3.y;
    acc0 += att_q[2u * i + 8u] * kv4.x + att_q[2u * i + 9u] * kv4.y;
    acc0 += att_q[2u * i + 10u] * kv5.x + att_q[2u * i + 11u] * kv5.y;
    acc0 += att_q[2u * i + 12u] * kv6.x + att_q[2u * i + 13u] * kv6.y;
    acc0 += att_q[2u * i + 14u] * kv7.x + att_q[2u * i + 15u] * kv7.y;
  }
  for (; i < pairs; i++) {
    let k = unpack2x16float(at_kv[kp + i * cols]);
    acc0 += att_q[2u * i] * k.x + att_q[2u * i + 1u] * k.y;
  }
  return acc0;
}

// @section kv_v_acc
// 4-wide unrolled F16 V weighted accumulation (matches emit_kv_v_acc).

fn kv_v_acc(vp: u32, v_stride: u32, g: u32, step: u32, n: u32) -> vec2<f32> {
  var o = vec2(0.0);
  var j = g;
  for (; j + 3u * step < n; j += 4u * step) {
    let w0 = unpack2x16float(at_kv[vp + j * v_stride]);
    let w1 = unpack2x16float(at_kv[vp + (j + step) * v_stride]);
    let w2 = unpack2x16float(at_kv[vp + (j + 2u * step) * v_stride]);
    let w3 = unpack2x16float(at_kv[vp + (j + 3u * step) * v_stride]);
    o += att_s[j] * w0 + att_s[j + step] * w1 + att_s[j + 2u * step] * w2 + att_s[j + 3u * step] * w3;
  }
  for (; j < n; j += step) {
    o += att_s[j] * unpack2x16float(at_kv[vp + j * v_stride]);
  }
  return o;
}

// @section lane_phys
// Physical KV/state lane index of a compact row from a `bits`-wide active-lane bitmask.

fn lane_phys(map: u32, lane: u32, bits: u32) -> u32 {
  var seen = 0u;
  for (var i = 0u; i < bits; i++) {
    if (((map >> i) & 1u) != 0u) {
      if (seen == lane) { return i; }
      seen += 1u;
    }
  }
  return 0u;
}

// @section activations
// Shared activation helpers (portable, no extensions).

fn sigmoid(x: f32) -> f32 {
  return 1.0 / (1.0 + exp(-x));
}

fn silu(x: f32) -> f32 {
  return x / (1.0 + exp(-x));
}

fn tanh_f(x: f32) -> f32 {
  // Via exp, so it stays on FXC (DX12), which has no tanh intrinsic; clamp avoids exp overflow.
  let c = clamp(x, -44.0, 44.0);
  return 1.0 - 2.0 / (exp(2.0 * c) + 1.0);
}

fn gelu(x: f32) -> f32 {
  let z = abs(0.70710678118654752440 * x);
  let t = 1.0 / (1.0 + 0.3275911 * z);
  let e = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-z * z);
  return 0.5 * x * (1.0 + sign(x) * e);
}

// GELU tanh approximation (`gelu_pytorch_tanh`).
fn gelu_tanh(x: f32) -> f32 {
  return 0.5 * x * (1.0 + tanh_f(0.7978845608028654 * (x + 0.044715 * x * x * x)));
}

fn swish_r(v: f32) -> f32 {
  return silu(0.683202862739563 * v - 0.31602001190185547) - 0.012898006476461887 * v + 0.133248575988922;
}

fn swish_l(v: f32) -> f32 {
  return silu(0.639521598815918 * v - 2.087040662765503) - 0.021007252857089043 * v + 0.2303316444158554;
}

// @section rope
// Shared rotary-embedding pair rotation helper (portable, no extensions).

fn rope_rot(x0: f32, x1: f32, cs: f32, sn: f32) -> vec2<f32> {
  return vec2(x0 * cs - x1 * sn, x1 * cs + x0 * sn);
}

// @section argmax
// Shared workgroup argmax reduction with lowest-index tie-breaking (portable, FXC-safe).

var<workgroup> am_v: array<f32, 256>;
var<workgroup> am_i: array<u32, 256>;

fn argmax_step(lid: u32, h: u32) {
  if (lid < h) {
    let rv = am_v[lid + h];
    let ri = am_i[lid + h];
    let lv = am_v[lid];
    let li = am_i[lid];
    if (rv > lv || (rv == lv && ri < li)) {
      am_v[lid] = rv;
      am_i[lid] = ri;
    }
  }
}

fn argmax_reduce256(best_v: f32, best_i: u32, lid: u32) {
  am_v[lid] = best_v;
  am_i[lid] = best_i;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h >>= 1u) {
    argmax_step(lid, h);
    workgroupBarrier();
  }
}

// @section argmax_scan
// Shared strided argmax scan helper reading `am_x`, `p.t`, and `argmax_reduce256`.

fn argmax_scan(base: u32, start: u32, step: u32, lid: u32) {
  var best_v = -3.0e38;
  var best_i = 0xffffffffu;
  for (var i = start; i < p.t; i += step) {
    let v = am_x[base + i];
    if (v > best_v || (v == best_v && i < best_i)) {
      best_v = v;
      best_i = i;
    }
  }
  argmax_reduce256(best_v, best_i, lid);
}

// @section norm_helper
// Shared LayerNorm element helper reading `norm_x`, `norm_g`, `norm_b`, and `p.ch`.

fn normalized(t: u32, i: u32, st: vec2<f32>) -> f32 {
  return (norm_x[t * p.ch + i] - st.x) * st.y * norm_g[i] + norm_b[i];
}

// @section conv_glu_helper
// Shared Conformer conv_glu accumulator reading `conv_h`, `conv_w`, `conv_b`, and `p.{t,ch,kernel}`.

fn conv_glu_acc(t: u32, i: u32, pad: u32) -> f32 {
  var acc = conv_b[i];
  for (var k = 0u; k < p.kernel; k++) {
    // Source frame plus the padding.
    let src = t + k;
    if (src >= pad && src - pad < p.t) {
      let base = (src - pad) * 2u * p.ch;
      acc += conv_w[i * p.kernel + k] * conv_h[base + i] / (1.0 + exp(-conv_h[base + p.ch + i]));
    }
  }
  return acc;
}

// @section pv_acc
// Dynamic-key P×V accumulator over a selected `pv_load_v(idx)` value loader.

fn pv_acc_fk(n_keys: u32, lx: u32, ly: u32) -> PvOut {
  var a0 = vec4(0.0);
  var b0 = vec4(0.0);
  var a1 = vec4(0.0);
  var b1 = vec4(0.0);
  for (var j = 0u; j < n_keys; j++) {
    let pj = fp[j * 16u + ly];
    let va = pv_load_v(j * 16u + lx);
    let vb = pv_load_v(j * 16u + 8u + lx);
    a0 += pj.x * va;
    b0 += pj.x * vb;
    a1 += pj.y * va;
    b1 += pj.y * vb;
  }
  return PvOut(a0, b0, a1, b1);
}
