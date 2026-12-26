// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

// @section tiger_common
// Shared portable helpers for DBS-TIGER-DnR separator kernels (FXC-safe, no f16/subgroups).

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

fn chan_push_shifted(t: vec3<f32>, s: vec3<f32>, len: u32, inv_l: f32) -> vec3<f32> {
  return chan_merge(t, f32(len), s.x + s.y * inv_l, max(s.z - s.y * s.y * inv_l, 0.0));
}

fn pack_f16x2(v: vec2<f32>) -> u32 {
  return pack2x16float(clamp(v, vec2(-65504.0), vec2(65504.0)));
}

// Collapse 2 equal-length shifted channel accumulators (len, inv_l) -> vec2(mean, m2).
fn collapse_vec2_moments(anchor: vec2<f32>, s1: vec2<f32>, s2: vec2<f32>, len: u32, inv_l: f32) -> vec2<f32> {
  let m = anchor + s1 * inv_l;
  let v = max(s2 - s1 * s1 * inv_l, vec2(0.0));
  let d = m.y - m.x;
  return vec2(0.5 * (m.x + m.y), v.x + v.y + (0.5 * f32(len)) * (d * d));
}

fn sigmoid_safe(x: f32) -> f32 {
  return sigmoid(clamp(x, -88.0, 88.0));
}

fn sigmoid_vec2(x: vec2<f32>) -> vec2<f32> {
  return vec2(1.0) / (vec2(1.0) + exp(-clamp(x, vec2(-88.0), vec2(88.0))));
}

fn prelu_val(x: f32, alpha: f32) -> f32 {
  return select(x * alpha, x, x >= 0.0);
}

fn prelu_vec2(x: vec2<f32>, alpha: f32) -> vec2<f32> {
  return select(x * alpha, x, x >= vec2(0.0));
}

// @section tiger_moments
// Workgroup Chan/Welford moment reductions parameterized by `WG` (128 or 256).

var<workgroup> red_n: array<f32, WG>;
var<workgroup> red_m: array<f32, WG>;
var<workgroup> red_v: array<f32, WG>;

fn moments_eq(len: u32, mean: f32, m2: f32, eps: f32, lid: u32) -> vec2<f32> {
  red_m[lid] = mean;
  red_v[lid] = m2;
  workgroupBarrier();
  var half_n = f32(256u / WG) * 0.5 * f32(len);
  for (var s = WG / 2u; s > 0u; s >>= 1u) {
    if (lid < s) {
      let ma = red_m[lid];
      let mb = red_m[lid + s];
      let d = mb - ma;
      red_m[lid] = 0.5 * (ma + mb);
      red_v[lid] = red_v[lid] + red_v[lid + s] + half_n * (d * d);
    }
    half_n *= 2.0;
    workgroupBarrier();
  }
  let g_mean = red_m[0];
  let g_var = max(red_v[0] / f32(256u * max(len, 1u)), 0.0);
  let rstd = inverseSqrt(g_var + eps);
  workgroupBarrier();
  return vec2(g_mean, rstd);
}

fn moments(n: f32, mean: f32, m2: f32, eps: f32, lid: u32) -> vec2<f32> {
  red_n[lid] = n;
  red_m[lid] = mean;
  red_v[lid] = m2;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s >>= 1u) {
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

// @section tiger_moments_pair
// Paired equal-length Chan/Welford moment reduction parameterized by `WG` (128 or 256).

var<workgroup> red_m2: array<f32, WG>;
var<workgroup> red_v2: array<f32, WG>;

fn moments_pair_eq(len: u32, mg: f32, vg: f32, mv: f32, vv: f32, eps: f32, lid: u32) -> vec4<f32> {
  red_m[lid] = mg;
  red_v[lid] = vg;
  red_m2[lid] = mv;
  red_v2[lid] = vv;
  workgroupBarrier();
  var half_n = f32(256u / WG) * 0.5 * f32(len);
  for (var s = WG / 2u; s > 0u; s >>= 1u) {
    if (lid < s) {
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
    }
    half_n *= 2.0;
    workgroupBarrier();
  }
  let inv_tot = 1.0 / f32(256u * max(len, 1u));
  let gm = red_m[0];
  let gr = inverseSqrt(max(red_v[0] * inv_tot, 0.0) + eps);
  let vm = red_m2[0];
  let vr = inverseSqrt(max(red_v2[0] * inv_tot, 0.0) + eps);
  workgroupBarrier();
  return vec4(gm, gr, vm, vr);
}

// @section tiger_avg_pool
// Shared adaptive average pool 1D source range helper.

fn avg_pool_bounds(pos: u32, src_len: u32, dst_len: u32) -> vec2<u32> {
  return vec2(
    (pos * src_len) / dst_len,
    min(((pos + 1u) * src_len + dst_len - 1u) / dst_len, src_len),
  );
}

// @section tiger_qkv_common
// Shared Q/K/V padding zeroer for `qkv_post` and `qkv_post_tiled`.

fn zero_qkv_pad(
  start: u32,
  stride: u32,
  seq_len: u32,
  seq_len_n: u32,
  qk_dim_p: u32,
  v_dim: u32,
  v_dim_n: u32,
  seq_len_k: u32,
) {
  let k_pad = (seq_len_n - seq_len) * qk_dim_p;
  let k_pad_off = seq_len * qk_dim_p;
  for (var z = start; z < k_pad; z += stride) {
    qp_k[k_pad_off + z] = 0.0;
  }
  let v_pad = (v_dim_n - v_dim) * seq_len_k;
  let v_pad_off = v_dim * seq_len_k;
  for (var z = start; z < v_pad; z += stride) {
    qp_vt[v_pad_off + z] = 0.0;
  }
}

// @section tiger_ln_stats
// Shared 64-thread LayerNorm4D(eps=1e-5) moments helper for Tiger residual kernels.

fn ln_stats64(
  s_base: u32,
  d: u32,
  inv_d: f32,
  alpha: f32,
  do_prelu: bool,
  valid: bool,
  lid: u32,
) -> vec2<f32> {
  var s = 0.0;
  if (valid) {
    for (var ch = lid; ch < d; ch += 64u) {
      let x = ln_src[s_base + ch];
      s += select(x, prelu_val(x, alpha), do_prelu);
    }
  }
  let mean = sum64(s, lid) * inv_d;
  var sq = 0.0;
  if (valid) {
    for (var ch = lid; ch < d; ch += 64u) {
      let x = ln_src[s_base + ch];
      let diff = select(x, prelu_val(x, alpha), do_prelu) - mean;
      sq += diff * diff;
    }
  }
  let rstd = inverseSqrt(sum64(sq, lid) * inv_d + 1e-5);
  return vec2(mean, rstd);
}

// @section tiger_glob_ln
// Per-sequence GlobLN (GroupNorm(1, C, eps)) in place over x [other, len, c], optional PReLU.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let o = wg.y * 65535u + wg.x;
  let valid = o < p.other_len;
  let len = p.len;
  let c = p.c;
  let base = o * len * c;
  let inv_l = 1.0 / f32(max(len, 1u));

  var mv: vec2<f32>;
  if (c == 256u) {
    var m_ch = 0.0;
    var v_ch = 0.0;
    if (valid) {
      let anchor = gln_x[base + lid];
      var s1 = 0.0;
      var s2 = 0.0;
      for (var t = 1u; t < len; t++) {
        let d = gln_x[base + t * c + lid] - anchor;
        s1 += d;
        s2 += d * d;
      }
      m_ch = anchor + s1 * inv_l;
      v_ch = max(s2 - s1 * s1 * inv_l, 0.0);
    }
    mv = moments_eq(len, m_ch, v_ch, p.eps, lid);
  } else {
    var t_acc = vec3(0.0);
    if (valid) {
      for (var ch = lid; ch < c; ch += 256u) {
        let anchor = gln_x[base + ch];
        var s1 = 0.0;
        var s2 = 0.0;
        for (var t = 1u; t < len; t++) {
          let d = gln_x[base + t * c + ch] - anchor;
          s1 += d;
          s2 += d * d;
        }
        t_acc = chan_push_shifted(t_acc, vec3(anchor, s1, s2), len, inv_l);
      }
    }
    mv = moments(t_acc.x, t_acc.y, t_acc.z, p.eps, lid);
  }
  let mean = mv.x;
  let rstd = mv.y;
  let do_prelu = p.do_prelu != 0u;
  let alpha = p.prelu_alpha;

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

// @section tiger_glob_ln_to_h
// Per-sequence GlobLN + optional PReLU reading F32 [other, len, c] and writing packed F16x2 u32.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let o = wg.y * 65535u + wg.x;
  let valid = o < p.other_len;
  let len = p.len;
  let c = p.c;
  let cp = c / 2u;
  let base_h = o * len * cp;
  let inv_l = 1.0 / f32(max(len, 1u));

  var mv: vec2<f32>;
  if (cp == 128u) {
    var mc = vec2(0.0);
    if (valid) {
      let anchor = gh_x[base_h + lid];
      var s1 = vec2(0.0);
      var s2 = vec2(0.0);
      for (var t = 1u; t < len; t++) {
        let d = gh_x[base_h + t * cp + lid] - anchor;
        s1 += d;
        s2 += d * d;
      }
      mc = collapse_vec2_moments(anchor, s1, s2, len, inv_l);
    }
    mv = moments_eq(len, mc.x, mc.y, p.eps, lid);
  } else {
    var t_acc = vec3(0.0);
    if (valid) {
      for (var hp = lid; hp < cp; hp += 128u) {
        let anchor = gh_x[base_h + hp];
        var s1 = vec2(0.0);
        var s2 = vec2(0.0);
        for (var t = 1u; t < len; t++) {
          let d = gh_x[base_h + t * cp + hp] - anchor;
          s1 += d;
          s2 += d * d;
        }
        let mc = collapse_vec2_moments(anchor, s1, s2, len, inv_l);
        t_acc = chan_merge(t_acc, f32(2u * len), mc.x, mc.y);
      }
    }
    mv = moments(t_acc.x, t_acc.y, t_acc.z, p.eps, lid);
  }
  if (valid) {
    let mean = mv.x;
    let rstd = mv.y;
    let do_prelu = p.do_prelu != 0u;
    let alpha = p.prelu_alpha;
    for (var hp = lid; hp < cp; hp += 128u) {
      let scale = rstd * gh_w[hp];
      let bias = gh_b[hp] - mean * scale;
      for (var t = 0u; t < len; t++) {
        let idx = base_h + t * cp + hp;
        var y = gh_x[idx] * scale + bias;
        if (do_prelu) {
          y = prelu_vec2(y, alpha);
        }
        gh_out[idx] = pack_f16x2(y);
      }
    }
  }
}

// @section tiger_avg_pool5_h
// Adaptive average pool 1D summing 5 packed F16x2 pyramid levels into F32 global_f.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hp = wg.x * WG + lid;
  let cp = p.c / 2u;
  if (hp >= cp) {
    return;
  }
  let o = wg.z;
  let pos = wg.y;
  let dst_len = p.dst_len;
  var acc = vec2(0.0);

  let r0 = avg_pool_bounds(pos, p.len0, dst_len);
  let inv0 = 1.0 / f32(max(r0.y - r0.x, 1u));
  for (var i = r0.x; i < r0.y; i++) { acc += unpack2x16float(aph_s0[(o * p.len0 + i) * cp + hp]) * inv0; }

  let r1 = avg_pool_bounds(pos, p.len1, dst_len);
  let inv1 = 1.0 / f32(max(r1.y - r1.x, 1u));
  for (var i = r1.x; i < r1.y; i++) { acc += unpack2x16float(aph_s1[(o * p.len1 + i) * cp + hp]) * inv1; }

  let r2 = avg_pool_bounds(pos, p.len2, dst_len);
  let inv2 = 1.0 / f32(max(r2.y - r2.x, 1u));
  for (var i = r2.x; i < r2.y; i++) { acc += unpack2x16float(aph_s2[(o * p.len2 + i) * cp + hp]) * inv2; }

  let r3 = avg_pool_bounds(pos, p.len3, dst_len);
  let inv3 = 1.0 / f32(max(r3.y - r3.x, 1u));
  for (var i = r3.x; i < r3.y; i++) { acc += unpack2x16float(aph_s3[(o * p.len3 + i) * cp + hp]) * inv3; }

  let r4 = avg_pool_bounds(pos, p.len4, dst_len);
  let inv4 = 1.0 / f32(max(r4.y - r4.x, 1u));
  for (var i = r4.x; i < r4.y; i++) { acc += unpack2x16float(aph_s4[(o * p.len4 + i) * cp + hp]) * inv4; }

  aph_out[(o * dst_len + pos) * cp + hp] = acc;
}

// @section tiger_avg_pool_add_h
// Generic adaptive average pool 1D add for depth != 5 (packed F16x2 source -> F32 dst).

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hp = wg.x * WG + lid;
  let cp = p.c / 2u;
  if (hp >= cp) {
    return;
  }
  let o = wg.z;
  let pos = wg.y;
  let dst_len = p.dst_len;
  let src_len = p.src_len;
  let base = o * src_len * cp;
  let rng = avg_pool_bounds(pos, src_len, dst_len);
  let inv = 1.0 / f32(max(rng.y - rng.x, 1u));
  var acc = vec2(0.0);
  for (var i = rng.x; i < rng.y; i++) {
    acc += unpack2x16float(apa_src[base + i * cp + hp]) * inv;
  }
  let dst_idx = (o * dst_len + pos) * cp + hp;
  if (p.overwrite != 0u) {
    apa_out[dst_idx] = acc;
  } else {
    apa_out[dst_idx] += acc;
  }
}

// @section tiger_concat_transpose
// Optional concat_block (PReLU(w * (mix + x) + b)) fused with [d0, d1, d_k] -> [d1, d0, d_k].

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let row_in_wg = lid / 64u;
  let lane = lid % 64u;
  let j = wg.x * 4u + row_in_wg;
  let i = wg.y;
  let d0 = p.d0;
  let d1 = p.d1;
  if (j >= d1) {
    return;
  }
  let d = p.d;
  let d_k = p.d_k;
  let prelu = p.prelu_alpha;
  let do_concat = p.do_concat != 0u;
  let row_idx = i * d1 + j;
  let mix_base = row_idx * p.mix_stride;
  let x_base = row_idx * d_k;
  let dst_base = (j * d0 + i) * d_k;

  for (var ch = lane; ch < d_k; ch += 64u) {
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

// @section tiger_add_pack_res
// Residual add and stride pack: dst[r, c] = src[r, c] + res[r, c] (zero-padding [d..d_k)).

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let row_in_wg = lid / 64u;
  let lane = lid % 64u;
  let row = (wg.y * 65535u + wg.x) * 4u + row_in_wg;
  if (row >= p.rows) {
    return;
  }
  let d = p.d;
  let d_n = p.d_n;
  let d_k = p.d_k;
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

// @section tiger_qkv_post_tiled
// Coalesced shared-memory tiled Q/K/V PReLU + LayerNorm4D(eps=1e-5) for head_stride <= 48.

// Padded stride 49 eliminates bank conflicts on 32x48 Q/K/V tile transposes (gcd(49, 32) == 1).
var<workgroup> qkv_tile: array<f32, 1568>; // 32 * 49
var<workgroup> hp_lds: array<f32, 99>;     // 2 * 48 + 3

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

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let seq_len = p.seq_len;
  let other_len = p.other_len;
  let hc = p.hc;
  let vh = p.vh;
  let qkv_all_n = p.qkv_all_n;
  let qk_dim_p = p.qk_dim_p;
  let seq_len_k = p.seq_len_k;
  let head_idx = p.head_idx;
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

  if (lid < 32u) {
    if (s0 + lid < seq_len) {
      ln_in_lds(lid * 49u, hc, inv_hc, qw_off, qb_off, qp_alpha);
    }
  } else if (lid < 64u) {
    let r = lid - 32u;
    if (s0 + r < seq_len) {
      ln_in_lds(r * 49u + hc, hc, inv_hc, kw_off, kb_off, kp_alpha);
    }
  } else if (lid < 96u) {
    let r = lid - 64u;
    if (s0 + r < seq_len) {
      ln_in_lds(r * 49u + 2u * hc, vh, inv_vh, vw_off, vb_off, vp_alpha);
    }
  }
  workgroupBarrier();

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

  if (s0 + 32u >= seq_len && seq_len_k > seq_len) {
    for (var ch = c_v0; ch < vh; ch += 8u) {
      let row = (o * vh + ch) * seq_len_k;
      for (var sp = seq_len + r_v; sp < seq_len_k; sp += 32u) {
        qp_vt[row + sp] = 0.0;
      }
    }
  }

  zero_qkv_pad(
    (wg.y * nwg.x + wg.x) * WG + lid,
    nwg.x * nwg.y * WG,
    seq_len,
    seq_len_n,
    qk_dim_p,
    v_dim,
    v_dim_n,
    seq_len_k,
  );
}

// @section tiger_qkv_post
// Generic fallback for Q/K/V PReLU + LayerNorm4D(eps=1e-5) when 2*hc + vh > 48.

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

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let seq_len = p.seq_len;
  let other_len = p.other_len;
  let hc = p.hc;
  let vh = p.vh;
  let qkv_all_n = p.qkv_all_n;
  let qk_dim_p = p.qk_dim_p;
  let seq_len_k = p.seq_len_k;
  let head_idx = p.head_idx;
  let total = other_len * seq_len;
  let qk_dim = other_len * hc;
  let v_dim = other_len * vh;
  let seq_len_n = ((seq_len + 63u) / 64u) * 64u;
  let v_dim_n = ((v_dim + 63u) / 64u) * 64u;

  let idx = (wg.y * 65535u + wg.x) * WG + lid;
  let thread_stride = nwg.x * nwg.y * WG;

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

  zero_qkv_pad(idx, thread_stride, seq_len, seq_len_n, qk_dim_p, v_dim, v_dim_n, seq_len_k);
}

// @section tiger_softmax_rows
// Row softmax over scores [seq_len, scores_ld], scaling [0..seq_len) and zeroing [seq_len..seq_len_k).

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let row = wg.x;
  let seq_len = p.seq_len;
  let ld = p.scores_ld;
  let seq_len_k = p.seq_len_k;
  let scale = p.scale;
  let base = row * ld;

  var m = -3.0e38;
  for (var i = lid; i < seq_len; i += WG) {
    m = max(m, sm_s[base + i] * scale);
  }
  let row_max = reduce(m, lid, true);

  var acc = 0.0;
  for (var i = lid; i < seq_len; i += WG) {
    let e = exp(sm_s[base + i] * scale - row_max);
    sm_s[base + i] = e;
    acc += e;
  }
  let inv = 1.0 / reduce(acc, lid, false);

  for (var i = lid; i < seq_len; i += WG) {
    sm_s[base + i] *= inv;
  }
  for (var i = seq_len + lid; i < seq_len_k; i += WG) {
    sm_s[base + i] = 0.0;
  }
}

// @section tiger_scatter_ctx
// Scatters head context ctx [seq_len, v_dim_n] into concat [other_len, seq_len, d_k] at h * vh.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let row_in_wg = lid / 64u;
  let lane = lid % 64u;
  let s = wg.x * 4u + row_in_wg;
  let o = wg.y;
  let seq_len = p.seq_len;
  if (s >= seq_len) {
    return;
  }
  let vh = p.vh;
  let v_dim_n = p.v_dim_n;
  let d_k = p.d_k;
  let h_off = tsc_h_off(p.head_flag);
  let is_last = tsc_is_last(p.head_flag) != 0u;
  let d = p.d;
  let src_base = s * v_dim_n + o * vh;
  let dst_base = (o * seq_len + s) * d_k;

  for (var ch = lane; ch < vh; ch += 64u) {
    sc_out[dst_base + h_off + ch] = sc_ctx[src_base + ch];
  }
  if (is_last) {
    for (var ch = d + lane; ch < d_k; ch += 64u) {
      sc_out[dst_base + ch] = 0.0;
    }
  }
}

// @section tiger_out_proj_post
// Fused out_proj PReLU + LayerNorm4D(eps=1e-5) + residual add into ln_dst.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let row = wg.y * 65535u + wg.x;
  let valid = row < p.rows;
  let d = p.d;
  let d_n = p.d_n;
  let d_k = p.d_k;
  let alpha = p.prelu_alpha;
  let inv_d = 1.0 / f32(d);
  let s_base = row * d_n;
  let r_base = row * d_k;
  let mv = ln_stats64(s_base, d, inv_d, alpha, true, valid, lid);
  if (valid) {
    for (var ch = lid; ch < d_k; ch += 64u) {
      if (ch < d) {
        let v = prelu_val(ln_src[s_base + ch], alpha);
        ln_dst[r_base + ch] += (v - mv.x) * mv.y * ln_nw[ch] + ln_nb[ch];
      } else {
        ln_dst[r_base + ch] = 0.0;
      }
    }
  }
}

// @section tiger_ln_add_res_transpose
// LayerNorm4D(ln_src, eps=1e-5) + ln_res written transposed [d0, d1, d_k] -> [d1, d0, d_k].

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let j = wg.x;
  let i = wg.y;
  let d0 = p.d0;
  let d1 = p.d1;
  let d = p.d;
  let d_k = p.d_k;
  let inv_d = 1.0 / f32(d);
  let s_base = (i * d1 + j) * d_k;
  let d_base = (j * d0 + i) * d_k;
  let mv = ln_stats64(s_base, d, inv_d, 0.0, false, true, lid);
  for (var ch = lid; ch < d_k; ch += 64u) {
    var v = 0.0;
    if (ch < d) {
      v = ln_res[s_base + ch] + (ln_src[s_base + ch] - mv.x) * mv.y * ln_nw[ch] + ln_nb[ch];
    }
    ln_dst[d_base + ch] = v;
  }
}

// @section tiger_ln_add_res_inplace
// In-place ln_dst += LayerNorm4D(ln_src, eps=1e-5) (intermediate separator iterations).

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let row = wg.y * 65535u + wg.x;
  let valid = row < p.rows;
  let d = p.d;
  let d_k = p.d_k;
  let inv_d = 1.0 / f32(d);
  let base = row * d_k;
  let mv = ln_stats64(base, d, inv_d, 0.0, false, valid, lid);
  if (valid) {
    for (var ch = lid; ch < d_k; ch += 64u) {
      if (ch < d) {
        let v = ln_src[base + ch];
        ln_dst[base + ch] += (v - mv.x) * mv.y * ln_nw[ch] + ln_nb[ch];
      } else {
        ln_dst[base + ch] = 0.0;
      }
    }
  }
}

// @section tiger_ln_add_res_pack
// Final-iteration ln_dst = ln_res + LayerNorm4D(ln_src, eps=1e-5) written unpadded [rows, d].

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let row = wg.y * 65535u + wg.x;
  let valid = row < p.rows;
  let d = p.d;
  let d_k = p.d_k;
  let inv_d = 1.0 / f32(d);
  let s_base = row * d_k;
  let d_base = row * d;
  let mv = ln_stats64(s_base, d, inv_d, 0.0, false, valid, lid);
  if (valid) {
    for (var ch = lid; ch < d; ch += 64u) {
      ln_dst[d_base + ch] =
        ln_res[s_base + ch] + (ln_src[s_base + ch] - mv.x) * mv.y * ln_nw[ch] + ln_nb[ch];
    }
  }
}
