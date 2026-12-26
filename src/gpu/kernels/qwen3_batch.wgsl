// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

// @section q3b_max32
// Portable max over each 32-thread half of a 64-thread workgroup (expects `red`).

fn max32_fallback(v: f32, lid: u32) -> f32 {
  red[lid] = v;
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
  return r;
}

// @section q3b_max32_sg
// Subgroup max over each 32-thread half of a 64-thread workgroup (uses `max32_fallback`).

fn max32(v: f32, lid: u32) -> f32 {
  let width = subgroupAdd(1u);
  if (width == 32u) { return subgroupMax(v); }
  if (width >= 64u) {
    var t = max(v, subgroupShuffleXor(v, 16u));
    t = max(t, subgroupShuffleXor(t, 8u));
    t = max(t, subgroupShuffleXor(t, 4u));
    t = max(t, subgroupShuffleXor(t, 2u));
    return max(t, subgroupShuffleXor(t, 1u));
  }
  return max32_fallback(v, lid);
}

// @section q3b_reduce256_pair
// Portable paired 256-thread dynamic reduction (expects `red` and `red2`).

fn reduce256_pair(v0: f32, v1: f32, lid: u32, is_max: bool) -> vec2<f32> {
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
}

// @section q3b_reduce256_pair_sg
// Subgroup paired 256-thread dynamic reduction (expects `red` and `red2`).

fn reduce256_pair(v0: f32, v1: f32, lid: u32, is_max: bool) -> vec2<f32> {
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
}

// @section q3b_norm_rope
// Shared Q/K RMSNorm + RoPE helper for `q3b_qkv_norm_pack*` (expects `qnp_*`, `sum64`, `rope_rot`).

var<workgroup> qnp_tmp: array<f32, 256>;

fn qnp_norm_rope(
  head: u32,
  is_k: bool,
  compact: u32,
  pos: u32,
  heads: u32,
  hd: u32,
  rope_dim: u32,
  stride: u32,
  eps: f32,
  rope_first: bool,
  no_norm: bool,
  lid: u32,
) -> bool {
  let base = compact * stride + head * hd;
  let w_off = select(0u, hd, is_k);

  if (hd == 128u && rope_dim == 128u) {
    let i0 = select(lid, 2u * lid, no_norm);
    let i1 = select(lid + 64u, 2u * lid + 1u, no_norm);
    let x0 = qnp_x[base + i0];
    let x1 = qnp_x[base + i1];
    let inv = select(inverseSqrt(sum64(x0 * x0 + x1 * x1, lid) / 128.0 + eps), 1.0, no_norm);
    let tbl = pos * 128u;
    let co = qnp_rope[tbl + lid];
    let si = qnp_rope[tbl + 64u + lid];
    let w0 = select(qnp_w[w_off + lid], 1.0, no_norm);
    let w1 = select(qnp_w[w_off + 64u + lid], 1.0, no_norm);
    var r0: f32;
    var r1: f32;
    if (rope_first) {
      let rot = rope_rot(x0 * inv, x1 * inv, co, si);
      r0 = rot.x * w0;
      r1 = rot.y * w1;
    } else {
      let rot = rope_rot(x0 * inv * w0, x1 * inv * w1, co, si);
      r0 = rot.x;
      r1 = rot.y;
    }
    if (!is_k) {
      qnp_x[base + i0] = r0;
      qnp_x[base + i1] = r1;
    } else {
      qnp_tmp[i0] = r0;
      qnp_tmp[i1] = r1;
      workgroupBarrier();
    }
  } else {
    var ss = 0.0;
    for (var i = lid; i < hd; i += 64u) {
      let v = qnp_x[base + i];
      qnp_tmp[i] = v;
      ss += v * v;
    }
    let inv = select(inverseSqrt(sum64(ss, lid) / f32(hd) + eps), 1.0, no_norm);
    workgroupBarrier();

    let half = rope_dim / 2u;
    let tbl = pos * rope_dim;
    if (rope_first) {
      for (var i = lid; i < hd; i += 64u) {
        qnp_tmp[i] *= inv;
      }
    } else {
      for (var i = lid; i < hd; i += 64u) {
        qnp_tmp[i] = qnp_tmp[i] * inv * select(qnp_w[w_off + i], 1.0, no_norm);
      }
    }
    workgroupBarrier();
    for (var i = lid; i < half; i += 64u) {
      let i0 = select(i, 2u * i, no_norm);
      let i1 = select(i + half, 2u * i + 1u, no_norm);
      let rot = rope_rot(qnp_tmp[i0], qnp_tmp[i1], qnp_rope[tbl + i], qnp_rope[tbl + half + i]);
      qnp_tmp[i0] = rot.x;
      qnp_tmp[i1] = rot.y;
    }
    workgroupBarrier();
    if (rope_first) {
      for (var i = lid; i < hd; i += 64u) {
        let v = qnp_tmp[i] * select(qnp_w[w_off + i], 1.0, no_norm);
        qnp_tmp[i] = v;
        if (!is_k) {
          qnp_x[base + i] = v;
        }
      }
    } else if (!is_k) {
      for (var i = lid; i < hd; i += 64u) {
        qnp_x[base + i] = qnp_tmp[i];
      }
    }
    if (is_k) {
      workgroupBarrier();
    }
  }
  return is_k;
}

// @section q3b_q8_pack
// Shared per-32-element Q8_0 KV quantization helper (expects `to_half`, `max32`).

// Clamps to finite binary16 max so extreme outliers never pack `inf` scales and poison softmax.
fn half_scale(amax: f32) -> f32 {
  return to_half(min(amax / 127.0, 65504.0));
}

fn pack_i8x4(a: i32, b: i32, c: i32, d: i32) -> u32 {
  return (u32(a) & 0xffu)
    | ((u32(b) & 0xffu) << 8u)
    | ((u32(c) & 0xffu) << 16u)
    | ((u32(d) & 0xffu) << 24u);
}

var<workgroup> q8_abs: array<f32, 64>;
var<workgroup> q8_q: array<i32, 64>;

fn q8_quantize_pair(val: f32, lid: u32) {
  let sc = half_scale(max32(abs(val), lid));
  let inv = select(0.0, 1.0 / sc, sc > 0.0);
  q8_q[lid] = clamp(i32(round(val * inv)), -127, 127);
  if ((lid & 31u) == 0u) {
    q8_abs[lid & 32u] = sc;
  }
  workgroupBarrier();
}

fn q8_pack_quad(lid: u32) -> u32 {
  return pack_i8x4(q8_q[4u * lid], q8_q[4u * lid + 1u], q8_q[4u * lid + 2u], q8_q[4u * lid + 3u]);
}

fn q8_pack_scales(dim0: u32, hd: u32) -> u32 {
  return pack2x16float(vec2(q8_abs[0], select(0.0, q8_abs[32], dim0 + 32u < hd)));
}

// @section q3b_kv_dot_k_pair
// Paired 8-wide unrolled F16 pair K dot product sharing KV loads across `att_q` and `q1`.

fn kv_dot_k_pair(kp: u32, cols: u32, pairs: u32) -> vec2<f32> {
  var acc0 = 0.0;
  var acc1 = 0.0;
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
    acc1 += q1[2u * i] * kv0.x + q1[2u * i + 1u] * kv0.y;
    acc1 += q1[2u * i + 2u] * kv1.x + q1[2u * i + 3u] * kv1.y;
    acc1 += q1[2u * i + 4u] * kv2.x + q1[2u * i + 5u] * kv2.y;
    acc1 += q1[2u * i + 6u] * kv3.x + q1[2u * i + 7u] * kv3.y;
    acc1 += q1[2u * i + 8u] * kv4.x + q1[2u * i + 9u] * kv4.y;
    acc1 += q1[2u * i + 10u] * kv5.x + q1[2u * i + 11u] * kv5.y;
    acc1 += q1[2u * i + 12u] * kv6.x + q1[2u * i + 13u] * kv6.y;
    acc1 += q1[2u * i + 14u] * kv7.x + q1[2u * i + 15u] * kv7.y;
  }
  for (; i < pairs; i++) {
    let k = unpack2x16float(at_kv[kp + i * cols]);
    acc0 += att_q[2u * i] * k.x + att_q[2u * i + 1u] * k.y;
    acc1 += q1[2u * i] * k.x + q1[2u * i + 1u] * k.y;
  }
  return vec2(acc0, acc1);
}

// @section q3b_kv_v_acc_pair
// Paired 4-wide unrolled F16 V accumulation sharing V loads across `att_s` and `s1`.

fn kv_v_acc_pair(vp: u32, v_stride: u32, g: u32, step: u32, n: u32) -> vec4<f32> {
  var o0 = vec2(0.0);
  var o1 = vec2(0.0);
  var j = g;
  for (; j + 3u * step < n; j += 4u * step) {
    let w0 = unpack2x16float(at_kv[vp + j * v_stride]);
    let w1 = unpack2x16float(at_kv[vp + (j + step) * v_stride]);
    let w2 = unpack2x16float(at_kv[vp + (j + 2u * step) * v_stride]);
    let w3 = unpack2x16float(at_kv[vp + (j + 3u * step) * v_stride]);
    o0 += att_s[j] * w0 + att_s[j + step] * w1 + att_s[j + 2u * step] * w2 + att_s[j + 3u * step] * w3;
    o1 += s1[j] * w0 + s1[j + step] * w1 + s1[j + 2u * step] * w2 + s1[j + 3u * step] * w3;
  }
  for (; j < n; j += step) {
    let wv = unpack2x16float(at_kv[vp + j * v_stride]);
    o0 += att_s[j] * wv;
    o1 += s1[j] * wv;
  }
  return vec4(o0, o1);
}

// @section q3b_qkv_pack_f16
// F16 KV cache pack hook for `q3b_qkv_norm_pack`.

fn qnp_pack_kv(
  head: u32,
  is_v: bool,
  compact: u32,
  phys: u32,
  pos: u32,
  heads: u32,
  kv_heads: u32,
  hd: u32,
  cols: u32,
  stride: u32,
  lid: u32,
) {
  let pairs = hd / 2u;
  let kv_pairs = kv_heads * pairs;
  let kv_lane = phys * 2u * kv_pairs * cols;
  if (is_v) {
    let vh = head - (heads + kv_heads);
    let src = compact * stride + (heads + kv_heads + vh) * hd;
    let dst = kv_lane + kv_pairs * cols + pos * kv_pairs + vh * pairs;
    for (var i = lid; i < pairs; i += 64u) {
      qnp_kv[dst + i] = pack_half2(qnp_x[src + 2u * i], qnp_x[src + 2u * i + 1u]);
    }
  } else {
    let kh = head - heads;
    let dst_base = kv_lane + kh * pairs * cols + pos;
    for (var i = lid; i < pairs; i += 64u) {
      qnp_kv[dst_base + i * cols] = pack_half2(qnp_tmp[2u * i], qnp_tmp[2u * i + 1u]);
    }
  }
}

// @section q3b_qkv_pack_q8
// Per-32-element Q8_0 KV cache pack hook for `q3b_qkv_norm_pack`.

fn qnp_pack_kv(
  head: u32,
  is_v: bool,
  compact: u32,
  phys: u32,
  pos: u32,
  heads: u32,
  kv_heads: u32,
  hd: u32,
  cols: u32,
  stride: u32,
  lid: u32,
) {
  let quads = hd / 4u;
  let kv_quads = kv_heads * quads;
  let blocks = hd / 32u;
  let sc_pairs = (blocks + 1u) / 2u;
  let kv_lane = phys * 2u * kv_quads * cols;
  let sc_lane = phys * 2u * kv_heads * sc_pairs * cols;
  let idx = select(head - heads, head - (heads + kv_heads), is_v);
  let v_src = compact * stride + (heads + kv_heads + idx) * hd;
  let dst = select(
    kv_lane + idx * quads * cols + pos,
    kv_lane + kv_quads * cols + pos * kv_quads + idx * quads,
    is_v,
  );
  let d_stride = select(cols, 1u, is_v);
  let s_dst = select(
    sc_lane + idx * sc_pairs * cols + pos,
    sc_lane + kv_heads * sc_pairs * cols + (pos * kv_heads + idx) * sc_pairs,
    is_v,
  );
  let s_stride = select(cols, 1u, is_v);
  for (var sp = 0u; sp < sc_pairs; sp++) {
    let dim0 = sp * 64u;
    var val = 0.0;
    if ((dim0 + lid) < hd) {
      val = select(qnp_tmp[dim0 + lid], qnp_x[v_src + dim0 + lid], is_v);
    }
    q8_quantize_pair(val, lid);
    let q_base = sp * 16u;
    if (lid < 16u && q_base + lid < quads) {
      qnp_kv[dst + (q_base + lid) * d_stride] = q8_pack_quad(lid);
    }
    if (lid == 0u) {
      qnp_sc[s_dst + sp * s_stride] = q8_pack_scales(dim0, hd);
    }
    if (sp + 1u < sc_pairs) {
      workgroupBarrier();
    }
  }
}

// @section q3b_qkv_norm_pack
// Batched Q/K RMSNorm + RoPE (in place on compact `qnp_x`) parameterized by `qnp_pack_kv`.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let heads = p.heads;
  let kv_heads = p.kv_heads;
  let hd = p.hd;
  let cols = p.cols;
  let stride = p.stride;
  let rope_first = q3b_rs_rope_first(p.rope) != 0u;
  let no_norm = q3b_rs_no_norm(p.rope) != 0u;
  let rope_dim = q3b_rs_rope_dim(p.rope);
  let compact = wg.y;
  let phys = lane_phys(p.lane_map, compact, 16u);
  let head = wg.x;
  let pos = qnp_pos[phys];

  let is_v = head >= heads + kv_heads;
  var need_pack = is_v;
  if (!is_v) {
    need_pack = qnp_norm_rope(
      head,
      head >= heads,
      compact,
      pos,
      heads,
      hd,
      rope_dim,
      stride,
      p.eps,
      rope_first,
      no_norm,
      lid,
    );
  }
  if (need_pack) {
    qnp_pack_kv(head, is_v, compact, phys, pos, heads, kv_heads, hd, cols, stride, lid);
  }
}

// @section q3b_attend_io_f16
// F16 KV cache loader/store hooks for `q3b_attend`.

alias AttVec = vec2<f32>;
const ATT_VEC_LEN: u32 = 2u;
const ATT_M_UNSCALE: f32 = 1.0;

var<workgroup> att_q: array<f32, 128>;
var<workgroup> q1: array<f32, 128>;

struct AttCtx {
  k0: u32,
  v0: u32,
  kv_width: u32,
  cols: u32,
}

fn att_scale(s: f32) -> f32 { return s; }
fn att_exp(x: f32) -> f32 { return exp(x); }

fn att_ctx(phys: u32, kv: u32, kv_heads: u32, width: u32, cols: u32) -> AttCtx {
  let kv_width = kv_heads * width;
  let kv_lane = phys * 2u * kv_width * cols;
  return AttCtx(kv_lane + kv * width * cols, kv_lane + kv_width * cols + kv * width, kv_width, cols);
}

fn att_load_q_pair(qb0: u32, qb1: u32, hd: u32, lid: u32) {
  for (var i = lid; i < hd; i += 256u) {
    att_q[i] = to_half(at_q[qb0 + i]);
    q1[i] = to_half(at_q[qb1 + i]);
  }
}

fn att_load_q_single(qb: u32, hd: u32, lid: u32) {
  for (var i = lid; i < hd; i += 256u) {
    att_q[i] = to_half(at_q[qb + i]);
  }
}

fn att_score_pair(ctx: AttCtx, key_idx: u32, width: u32, scale: f32) -> vec2<f32> {
  return kv_dot_k_pair(ctx.k0 + key_idx, ctx.cols, width) * scale;
}

fn att_score_single(ctx: AttCtx, key_idx: u32, width: u32, scale: f32) -> f32 {
  return kv_dot_k(ctx.k0 + key_idx, ctx.cols, width) * scale;
}

fn att_v_pair(ctx: AttCtx, j0: u32, c: u32, g: u32, groups: u32, n: u32) -> array<AttVec, 2> {
  let oo = kv_v_acc_pair(ctx.v0 + j0 * ctx.kv_width + c, ctx.kv_width, g, groups, n);
  return array<AttVec, 2>(oo.xy, oo.zw);
}

fn att_v_single(ctx: AttCtx, j0: u32, c: u32, g: u32, groups: u32, n: u32) -> AttVec {
  return kv_v_acc(ctx.v0 + j0 * ctx.kv_width + c, ctx.kv_width, g, groups, n);
}

fn att_write_o(base: u32, t: AttVec, l: f32) {
  at_o[base] = t.x / l;
  at_o[base + 1u] = t.y / l;
}

fn att_write_p(base: u32, t: AttVec) {
  at_part[base] = t.x;
  at_part[base + 1u] = t.y;
}

// @section q3b_attend_io_q8
// Per-32-element Q8_0 KV cache loader/store hooks for `q3b_attend`.

alias AttVec = vec4<f32>;
const ATT_VEC_LEN: u32 = 4u;
// Scores stay in log2 domain for `exp2`; max is written back in natural domain for `q3b_combine`.
const ATT_M_UNSCALE: f32 = 0.6931471805599453;

var<workgroup> q0v: array<vec4<f32>, 32>;
var<workgroup> q1v: array<vec4<f32>, 32>;
var<workgroup> vsc: array<vec2<u32>, 256>;

struct AttCtx {
  k0: u32,
  v0: u32,
  kv_width: u32,
  cols: u32,
  ks0: u32,
  vs0: u32,
  vs_stride: u32,
  sc_pairs: u32,
}

fn att_scale(s: f32) -> f32 { return s * 1.4426950408889634; }
fn att_exp(x: f32) -> f32 { return exp2(x); }

fn att_ctx(phys: u32, kv: u32, kv_heads: u32, width: u32, cols: u32) -> AttCtx {
  let kv_width = kv_heads * width;
  let kv_lane = phys * 2u * kv_width * cols;
  let sc_pairs = (width / 8u + 1u) / 2u;
  let sc_lane = phys * 2u * kv_heads * sc_pairs * cols;
  let vs_stride = kv_heads * sc_pairs;
  return AttCtx(
    kv_lane + kv * width * cols,
    kv_lane + kv_width * cols + kv * width,
    kv_width,
    cols,
    sc_lane + kv * sc_pairs * cols,
    sc_lane + kv_heads * sc_pairs * cols + kv * sc_pairs,
    vs_stride,
    sc_pairs,
  );
}

fn load_q4(qb: u32, lid: u32) -> vec4<f32> {
  let d = 4u * lid;
  return half4(vec4(at_q[qb + d], at_q[qb + d + 1u], at_q[qb + d + 2u], at_q[qb + d + 3u]));
}

fn att_load_q_pair(qb0: u32, qb1: u32, hd: u32, lid: u32) {
  if (lid < hd / 4u) {
    q0v[lid] = load_q4(qb0, lid);
    q1v[lid] = load_q4(qb1, lid);
  }
}

fn att_load_q_single(qb: u32, hd: u32, lid: u32) {
  if (lid < hd / 4u) {
    q0v[lid] = load_q4(qb, lid);
  }
}

fn load_vsc(ctx: AttCtx, key_idx: u32) -> vec2<u32> {
  let vsp = ctx.vs0 + key_idx * ctx.vs_stride;
  let vs01 = at_sc[vsp];
  var vs23 = 0u;
  if (ctx.sc_pairs > 1u) {
    vs23 = at_sc[vsp + 1u];
  }
  return vec2(vs01, vs23);
}

fn q8_dot8_pair(kp: u32, cols: u32, q_base: u32) -> vec2<f32> {
  let k0w = vec4<f32>(unpack4xI8(at_kv[kp + q_base * cols]));
  let k1w = vec4<f32>(unpack4xI8(at_kv[kp + (q_base + 1u) * cols]));
  let k2w = vec4<f32>(unpack4xI8(at_kv[kp + (q_base + 2u) * cols]));
  let k3w = vec4<f32>(unpack4xI8(at_kv[kp + (q_base + 3u) * cols]));
  let k4w = vec4<f32>(unpack4xI8(at_kv[kp + (q_base + 4u) * cols]));
  let k5w = vec4<f32>(unpack4xI8(at_kv[kp + (q_base + 5u) * cols]));
  let k6w = vec4<f32>(unpack4xI8(at_kv[kp + (q_base + 6u) * cols]));
  let k7w = vec4<f32>(unpack4xI8(at_kv[kp + (q_base + 7u) * cols]));
  let b0 = dot(q0v[q_base], k0w) + dot(q0v[q_base + 1u], k1w)
    + dot(q0v[q_base + 2u], k2w) + dot(q0v[q_base + 3u], k3w)
    + dot(q0v[q_base + 4u], k4w) + dot(q0v[q_base + 5u], k5w)
    + dot(q0v[q_base + 6u], k6w) + dot(q0v[q_base + 7u], k7w);
  let b1 = dot(q1v[q_base], k0w) + dot(q1v[q_base + 1u], k1w)
    + dot(q1v[q_base + 2u], k2w) + dot(q1v[q_base + 3u], k3w)
    + dot(q1v[q_base + 4u], k4w) + dot(q1v[q_base + 5u], k5w)
    + dot(q1v[q_base + 6u], k6w) + dot(q1v[q_base + 7u], k7w);
  return vec2(b0, b1);
}

fn q8_dot8_single(kp: u32, cols: u32, q_base: u32) -> f32 {
  var b = 0.0;
  for (var i = 0u; i < 8u; i++) {
    b += dot(q0v[q_base + i], vec4<f32>(unpack4xI8(at_kv[kp + (q_base + i) * cols])));
  }
  return b;
}

fn att_score_pair(ctx: AttCtx, key_idx: u32, width: u32, scale: f32) -> vec2<f32> {
  let kp = ctx.k0 + key_idx;
  let ksp = ctx.ks0 + key_idx;
  var acc0 = 0.0;
  var acc1 = 0.0;
  for (var sp = 0u; sp < ctx.sc_pairs; sp++) {
    let ks = unpack2x16float(at_sc[ksp + sp * ctx.cols]);
    let q_lo = sp * 16u;
    let lo = q8_dot8_pair(kp, ctx.cols, q_lo);
    acc0 += lo.x * ks.x;
    acc1 += lo.y * ks.x;
    if (q_lo + 8u < width) {
      let hi = q8_dot8_pair(kp, ctx.cols, q_lo + 8u);
      acc0 += hi.x * ks.y;
      acc1 += hi.y * ks.y;
    }
  }
  vsc[key_idx % KEYS] = load_vsc(ctx, key_idx);
  return vec2(acc0, acc1) * scale;
}

fn att_score_single(ctx: AttCtx, key_idx: u32, width: u32, scale: f32) -> f32 {
  let kp = ctx.k0 + key_idx;
  let ksp = ctx.ks0 + key_idx;
  var acc = 0.0;
  for (var sp = 0u; sp < ctx.sc_pairs; sp++) {
    let ks = unpack2x16float(at_sc[ksp + sp * ctx.cols]);
    let q_lo = sp * 16u;
    acc += q8_dot8_single(kp, ctx.cols, q_lo) * ks.x;
    if (q_lo + 8u < width) {
      acc += q8_dot8_single(kp, ctx.cols, q_lo + 8u) * ks.y;
    }
  }
  vsc[key_idx % KEYS] = load_vsc(ctx, key_idx);
  return acc * scale;
}

fn att_v_pair(ctx: AttCtx, j0: u32, c: u32, g: u32, groups: u32, n: u32) -> array<AttVec, 2> {
  let vp = ctx.v0 + j0 * ctx.kv_width + c;
  let blk_v = c >> 3u;
  let v_word = blk_v >> 1u;
  let v_lane = blk_v & 1u;
  var o0 = vec4(0.0);
  var o1 = vec4(0.0);
  var j = g;
  for (; j + 3u * groups < n; j += 4u * groups) {
    let w0 = vec4<f32>(unpack4xI8(at_kv[vp + j * ctx.kv_width]));
    let w1 = vec4<f32>(unpack4xI8(at_kv[vp + (j + groups) * ctx.kv_width]));
    let w2 = vec4<f32>(unpack4xI8(at_kv[vp + (j + 2u * groups) * ctx.kv_width]));
    let w3 = vec4<f32>(unpack4xI8(at_kv[vp + (j + 3u * groups) * ctx.kv_width]));
    let sc0 = unpack2x16float(vsc[j][v_word])[v_lane];
    let sc1 = unpack2x16float(vsc[j + groups][v_word])[v_lane];
    let sc2 = unpack2x16float(vsc[j + 2u * groups][v_word])[v_lane];
    let sc3 = unpack2x16float(vsc[j + 3u * groups][v_word])[v_lane];
    o0 += (att_s[j] * sc0) * w0
      + (att_s[j + groups] * sc1) * w1
      + (att_s[j + 2u * groups] * sc2) * w2
      + (att_s[j + 3u * groups] * sc3) * w3;
    o1 += (s1[j] * sc0) * w0
      + (s1[j + groups] * sc1) * w1
      + (s1[j + 2u * groups] * sc2) * w2
      + (s1[j + 3u * groups] * sc3) * w3;
  }
  for (; j < n; j += groups) {
    let wv = vec4<f32>(unpack4xI8(at_kv[vp + j * ctx.kv_width]));
    let sc = unpack2x16float(vsc[j][v_word])[v_lane];
    o0 += (att_s[j] * sc) * wv;
    o1 += (s1[j] * sc) * wv;
  }
  return array<AttVec, 2>(o0, o1);
}

fn att_v_single(ctx: AttCtx, j0: u32, c: u32, g: u32, groups: u32, n: u32) -> AttVec {
  let vp = ctx.v0 + j0 * ctx.kv_width + c;
  let blk_v = c >> 3u;
  let v_word = blk_v >> 1u;
  let v_lane = blk_v & 1u;
  var o = vec4(0.0);
  for (var j = g; j < n; j += groups) {
    let wv = vec4<f32>(unpack4xI8(at_kv[vp + j * ctx.kv_width]));
    let sc = unpack2x16float(vsc[j][v_word])[v_lane];
    o += (att_s[j] * sc) * wv;
  }
  return o;
}

fn att_write_o(base: u32, t: AttVec, l: f32) {
  let inv = 1.0 / l;
  at_o[base] = t.x * inv;
  at_o[base + 1u] = t.y * inv;
  at_o[base + 2u] = t.z * inv;
  at_o[base + 3u] = t.w * inv;
}

fn att_write_p(base: u32, t: AttVec) {
  at_part[base] = t.x;
  at_part[base + 1u] = t.y;
  at_part[base + 2u] = t.z;
  at_part[base + 3u] = t.w;
}

// @section q3b_attend
// GQA-paired batched attention parameterized by `q3b_attend_io_{f16,q8}`.

var<workgroup> rv0: array<AttVec, 256>;
var<workgroup> rv1: array<AttVec, 256>;

fn online_merge(m: f32, l: f32, mt: f32, lt: f32) -> vec3<f32> {
  let nm = max(m, mt);
  let a = select(0.0, att_exp(m - nm), l > 0.0);
  let b = select(0.0, att_exp(mt - nm), lt > 0.0);
  return vec3(nm, a, b);
}

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let lane = wg.z;
  let phys = lane_phys(p.lane_map, lane, 16u);
  let hd = p.hd;
  let width = hd / ATT_VEC_LEN;
  let scale = att_scale(p.scale);
  let cols = p.cols;
  let group = max(p.group, 1u);
  let stride = p.stride;
  let heads = q3b_ht_heads(p.heads_tpw);
  let tpw = max(q3b_ht_tpw(p.heads_tpw), 1u);
  let ctx = att_ctx(phys, wg.y, num_workgroups.y, width, cols);
  let part_keys = tpw * KEYS;
  let part_start = wg.x * part_keys;
  let keys = at_pos[phys] + 1u;
  let parts = (p.max_n + part_keys - 1u) / part_keys;

  let groups = 256u / width;
  let c = lid % width;
  let g = lid / width;

  if (group == 2u) {
    let h0 = wg.y * 2u;
    let h1 = h0 + 1u;
    att_load_q_pair(lane * stride + h0 * hd, lane * stride + h1 * hd, hd, lid);
    workgroupBarrier();

    var m0 = -3.0e38;
    var l0 = 0.0;
    var m1 = -3.0e38;
    var l1 = 0.0;
    var acc_o0 = AttVec(0.0);
    var acc_o1 = AttVec(0.0);

    for (var t = 0u; t < tpw; t++) {
      let j0 = part_start + t * KEYS;
      if (j0 >= keys) {
        break;
      }
      let n = min(keys - j0, KEYS);
      var x0 = -3.0e38;
      var x1 = -3.0e38;
      if (lid < n) {
        let xs = att_score_pair(ctx, j0 + lid, width, scale);
        x0 = xs.x;
        x1 = xs.y;
      }

      let mv = reduce256_pair(x0, x1, lid, true);
      let mt0 = mv.x;
      let mt1 = mv.y;
      let e0 = select(0.0, att_exp(x0 - mt0), lid < n);
      let e1 = select(0.0, att_exp(x1 - mt1), lid < n);
      att_s[lid] = e0;
      s1[lid] = e1;
      let lv = reduce256_pair(e0, e1, lid, false);
      let lt0 = lv.x;
      let lt1 = lv.y;

      var o0 = AttVec(0.0);
      var o1 = AttVec(0.0);
      if (g < groups) {
        let oo = att_v_pair(ctx, j0, c, g, groups, n);
        o0 = oo[0];
        o1 = oo[1];
      }

      if (t == 0u) {
        m0 = mt0;
        l0 = lt0;
        acc_o0 = o0;
        m1 = mt1;
        l1 = lt1;
        acc_o1 = o1;
      } else {
        let m0_next = online_merge(m0, l0, mt0, lt0);
        acc_o0 = acc_o0 * m0_next.y + o0 * m0_next.z;
        l0 = l0 * m0_next.y + lt0 * m0_next.z;
        m0 = m0_next.x;

        let m1_next = online_merge(m1, l1, mt1, lt1);
        acc_o1 = acc_o1 * m1_next.y + o1 * m1_next.z;
        l1 = l1 * m1_next.y + lt1 * m1_next.z;
        m1 = m1_next.x;
      }
      if (t + 1u < tpw) {
        workgroupBarrier();
      }
    }
    rv0[lid] = acc_o0;
    rv1[lid] = acc_o1;
    workgroupBarrier();

    let p0 = ((lane * heads + h0) * parts + wg.x) * (hd + 2u);
    let p1 = ((lane * heads + h1) * parts + wg.x) * (hd + 2u);
    if (lid < width) {
      var t0 = AttVec(0.0);
      var t1 = AttVec(0.0);
      for (var k = 0u; k < groups; k++) {
        t0 += rv0[k * width + lid];
        t1 += rv1[k * width + lid];
      }
      if (parts == 1u) {
        att_write_o((lane * heads + h0) * hd + ATT_VEC_LEN * lid, t0, l0);
        att_write_o((lane * heads + h1) * hd + ATT_VEC_LEN * lid, t1, l1);
      } else {
        att_write_p(p0 + ATT_VEC_LEN * lid, t0);
        att_write_p(p1 + ATT_VEC_LEN * lid, t1);
      }
    }
    if (lid == 0u) {
      at_part[p0 + hd] = m0 * ATT_M_UNSCALE;
      at_part[p0 + hd + 1u] = l0;
      at_part[p1 + hd] = m1 * ATT_M_UNSCALE;
      at_part[p1 + hd + 1u] = l1;
    }
  } else {
    for (var qh = 0u; qh < group; qh++) {
      let h = wg.y * group + qh;
      att_load_q_single(lane * stride + h * hd, hd, lid);
      workgroupBarrier();
      var m = -3.0e38;
      var l = 0.0;
      var acc_o = AttVec(0.0);
      for (var t = 0u; t < tpw; t++) {
        let j0 = part_start + t * KEYS;
        if (j0 >= keys) {
          break;
        }
        let n = min(keys - j0, KEYS);
        var x = -3.0e38;
        if (lid < n) {
          x = att_score_single(ctx, j0 + lid, width, scale);
        }
        let mt = reduce(x, lid, true);
        let e = select(0.0, att_exp(x - mt), lid < n);
        att_s[lid] = e;
        let lt = reduce(e, lid, false);
        var o = AttVec(0.0);
        if (g < groups) {
          o = att_v_single(ctx, j0, c, g, groups, n);
        }
        if (t == 0u) {
          m = mt;
          l = lt;
          acc_o = o;
        } else {
          let mn = online_merge(m, l, mt, lt);
          acc_o = acc_o * mn.y + o * mn.z;
          l = l * mn.y + lt * mn.z;
          m = mn.x;
        }
        if (t + 1u < tpw) {
          workgroupBarrier();
        }
      }
      rv0[lid] = acc_o;
      workgroupBarrier();
      let part = ((lane * heads + h) * parts + wg.x) * (hd + 2u);
      if (lid < width) {
        var t_sum = AttVec(0.0);
        for (var k = 0u; k < groups; k++) {
          t_sum += rv0[k * width + lid];
        }
        if (parts == 1u) {
          att_write_o((lane * heads + h) * hd + ATT_VEC_LEN * lid, t_sum, l);
        } else {
          att_write_p(part + ATT_VEC_LEN * lid, t_sum);
        }
      }
      if (lid == 0u) {
        at_part[part + hd] = m * ATT_M_UNSCALE;
        at_part[part + hd + 1u] = l;
      }
      workgroupBarrier();
    }
  }
}

// @section q3b_combine
// Split-attention combine for `q3b_attend` and `q3b_attend_q8`.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hd = p.hd;
  let part_keys = max(q3b_ht_tpw(p.heads_tpw), 1u) * KEYS;
  let parts = (p.max_n + part_keys - 1u) / part_keys;
  let head = wg.y * num_workgroups.x + wg.x;
  let stride = hd + 2u;
  let base = head * parts * stride;
  let out_base = head * hd;
  if (parts <= 128u) {
    let inv = combine_weights_wg(base, stride, hd, parts, lid);
    for (var i = lid; i < hd; i += 128u) {
      cb_o[out_base + i] = combine_sum(base, stride, parts, i, true) * inv;
    }
  } else {
    combine_weights_256(base, stride, hd, parts, lid);
    for (var i = lid; i < hd; i += 128u) {
      cb_o[out_base + i] = combine_sum(base, stride, parts, i, true);
    }
  }
}

// @section q3b_pack_q8_at
// Quantizes `p.rows` of F32 K/V rows into per-32-element Q8_0 KV cache for `p.lane`.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let kv_heads = p.kv_heads;
  let hd = p.hd;
  let cols = p.cols;
  let pos = p.pos + wg.x;
  let src_off = p.src_off;
  let stride = p.stride;
  let lane = p.lane;
  let quads = hd / 4u;
  let kv_quads = kv_heads * quads;
  let blocks = hd / 32u;
  let sc_pairs = (blocks + 1u) / 2u;
  let total_k = kv_heads * sc_pairs;
  let is_v = wg.y >= total_k;
  let y = select(wg.y, wg.y - total_k, is_v);
  let kh = y / sc_pairs;
  let sp = y % sc_pairs;
  let dim0 = sp * 64u;
  let row_base = wg.x * stride + src_off + select(0u, kv_heads * hd, is_v) + kh * hd;
  var val = 0.0;
  if ((dim0 + lid) < hd) {
    val = pq8_x[row_base + dim0 + lid];
  }
  q8_quantize_pair(val, lid);

  let kv_lane = lane * 2u * kv_quads * cols;
  let sc_lane = lane * 2u * kv_heads * sc_pairs * cols;
  let q_base = sp * 16u;
  if (lid < 16u && q_base + lid < quads) {
    let word = q8_pack_quad(lid);
    if (!is_v) {
      pq8_kv[kv_lane + kh * quads * cols + (q_base + lid) * cols + pos] = word;
    } else {
      pq8_kv[kv_lane + kv_quads * cols + pos * kv_quads + kh * quads + q_base + lid] = word;
    }
  }
  if (lid == 0u) {
    let packed = q8_pack_scales(dim0, hd);
    if (!is_v) {
      pq8_sc[sc_lane + kh * sc_pairs * cols + sp * cols + pos] = packed;
    } else {
      pq8_sc[sc_lane + kv_heads * sc_pairs * cols + (pos * kv_heads + kh) * sc_pairs + sp] =
        packed;
    }
  }
}
