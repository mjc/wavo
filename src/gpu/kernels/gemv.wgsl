// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

// @section gemv_b8_rms_helpers
// Shared RMS tile staging and inverse-RMS finalization for `gemv_b8_rms*` kernels.

fn rms_stage_tile(
  q_in: vec4<f32>,
  r0: u32,
  m: u32,
  a_stride: u32,
  tile_q: u32,
  l_row: u32,
  l_col: u32,
  col_h: u32,
  plane: u32,
) -> vec4<f32> {
  var q = q_in;
  let load_ok = (tile_q + l_col) < a_stride;
  var nw = vec4<f32>(0.0);
  if (load_ok) { nw = norm_w4[tile_q + l_col]; }
  if (l_row < m && load_ok) {
    let rr = l_row;
    let xv = a4[(r0 + rr) * a_stride + tile_q + l_col];
    q.x += dot(xv, xv);
    a_lds[plane + rr * 32u + col_h] = xv * nw;
  }
  if (M_MAX > 2u && (2u + l_row) < m && load_ok) {
    let rr = 2u + l_row;
    let xv = a4[(r0 + rr) * a_stride + tile_q + l_col];
    q.y += dot(xv, xv);
    a_lds[plane + rr * 32u + col_h] = xv * nw;
  }
  if (M_MAX > 4u && (4u + l_row) < m && load_ok) {
    let rr = 4u + l_row;
    let xv = a4[(r0 + rr) * a_stride + tile_q + l_col];
    q.z += dot(xv, xv);
    a_lds[plane + rr * 32u + col_h] = xv * nw;
  }
  if (M_MAX > 6u && (6u + l_row) < m && load_ok) {
    let rr = 6u + l_row;
    let xv = a4[(r0 + rr) * a_stride + tile_q + l_col];
    q.w += dot(xv, xv);
    a_lds[plane + rr * 32u + col_h] = xv * nw;
  }
  return q;
}

fn rms_finish(q: vec4<f32>, lid: u32, lane: u32, grp: u32) {
  let gq0 = group_sum(q.x, lid);
  if (lane == 0u) { q_red[grp] = gq0; }
  if (M_MAX > 2u) {
    let gq1 = group_sum(q.y, lid);
    if (lane == 0u) { q_red[1u * 4u + grp] = gq1; }
  }
  if (M_MAX > 4u) {
    let gq2 = group_sum(q.z, lid);
    if (lane == 0u) { q_red[2u * 4u + grp] = gq2; }
  }
  if (M_MAX > 6u) {
    let gq3 = group_sum(q.w, lid);
    if (lane == 0u) { q_red[3u * 4u + grp] = gq3; }
  }
  workgroupBarrier();
  let inv_k = 1.0 / f32(p.k);
  if (lid < M_MAX) {
    let ss = q_red[lid * 2u] + q_red[lid * 2u + 1u];
    q_red[16u + lid] = inverseSqrt(ss * inv_k + p.alpha);
  }
  workgroupBarrier();
}

fn b8_stage_tile(
  q: vec4<f32>, r0: u32, m: u32, a_stride: u32, tile_q: u32,
  l_row: u32, l_col: u32, col_h: u32, plane: u32,
) -> vec4<f32> {
  return rms_stage_tile(q, r0, m, a_stride, tile_q, l_row, l_col, col_h, plane);
}

fn b8_finish(q: vec4<f32>, lid: u32, lane: u32, grp: u32) {
  rms_finish(q, lid, lane, grp);
}

fn b8_fallback(_r0: u32, _m: u32, _a_stride: u32, _r0w: u32, _r1w: u32, _lane: u32) -> B8Acc {
  return B8Acc();
}

// @section gemv
// c[offset + n] = epilogue(a·W[n] + bias[n]) for one row of a: 8 groups of 32 threads, 1 row of W
// per group, each thread over 8 weights at a time (8 contiguous words per 4 threads and row).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = lid % 32u;
  let row = wg.x * 8u + lid / 32u;
  var s = 0.0;
  let nj = p.k / 8u;
  var j = lane;
  for (; j + 96u < nj; j += 128u) {
    s += dot8(row, j, a4[2u * j], a4[2u * j + 1u]);
    let j1 = j + 32u;
    s += dot8(row, j1, a4[2u * j1], a4[2u * j1 + 1u]);
    let j2 = j + 64u;
    s += dot8(row, j2, a4[2u * j2], a4[2u * j2 + 1u]);
    let j3 = j + 96u;
    s += dot8(row, j3, a4[2u * j3], a4[2u * j3 + 1u]);
  }
  for (; j < nj; j += 32u) {
    s += dot8(row, j, a4[2u * j], a4[2u * j + 1u]);
  }
  let t = group_sum(s, lid);
  if (lane == 0u) {
    store_one(p.offset + row, t + bias[row]);
  }
}

// @section gemv_wide
// One row per 64-thread workgroup for small-N matrices (more workgroups across CUs, single
// Wave64 subgroup reduction).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let row = wg.x;
  var s = 0.0;
  let nj = p.k / 8u;
  var j = lid;
  for (; j + 64u < nj; j += 128u) {
    s += dot8(row, j, a4[2u * j], a4[2u * j + 1u]);
    let j1 = j + 64u;
    s += dot8(row, j1, a4[2u * j1], a4[2u * j1 + 1u]);
  }
  for (; j < nj; j += 64u) {
    s += dot8(row, j, a4[2u * j], a4[2u * j + 1u]);
  }
  let t = sum64(s, lid);
  if (lid == 0u) {
    store_one(p.offset + row, t + bias[row]);
  }
}

// @section gemv_k
// K-quant GEMV for k % 256 == 0 and cols % 32 == 0: 8 groups of 32 lanes, 4 rows per group
// (32 rows per workgroup), 16 weights per lane. Hoists `a`, `sum_a`, and column-derived scale
// and high-bit offsets across all 4 rows, looping `ri = 0..4` to keep VGPR pressure low.

struct KCol {
  bl: u32,
  ql_off: u32,
  qh_off: u32,
  qh_sh: u32,
  g_off: u32,
  g_sh: u32,
  s_off: u32,
  s_sh: u32,
}

fn k_col(col: u32) -> KCol {
  let local = col & 255u;
  let g = (local >> 4u) + 2u;
  let sub = local >> 5u;
  return KCol(
    col >> 8u,
    local >> 3u,
    32u + select(sub, local >> 4u, WTYPE == 8u),
    (local >> 2u) & 4u,
    g >> 2u,
    (g & 3u) * 8u,
    sub >> 2u,
    (sub & 3u) * 8u,
  );
}

fn dot_k16(row: u32, bpr: u32, kc: KCol,
           a0: vec4<f32>, a1: vec4<f32>, a2: vec4<f32>, a3: vec4<f32>, sum_a: f32) -> f32 {
  let block = row * bpr + kc.bl;
  let sb = block * 5u;
  switch WTYPE {
    case 7u: {
      let q = block * 32u + kc.ql_off;
      let s = q4k_q5k_dm_at(sb, kc.s_off, kc.s_sh);
      return dot_k16_codes(q4k_u8x16(w[q], w[q + 1u]), a0, a1, a2, a3) * s.x - sum_a * s.y;
    }
    case 8u: {
      let bw = block * 48u;
      let q = bw + kc.ql_off;
      let d_sc = q6k_scale_at(sb, kc.g_off, kc.g_sh);
      let d = dot_k16_codes(q6k_u8x16(w[q], w[q + 1u], w[bw + kc.qh_off]), a0, a1, a2, a3);
      return (d - 32.0 * sum_a) * d_sc;
    }
    default: {
      let bw = block * 40u;
      let q = bw + kc.ql_off;
      let qh = w[bw + kc.qh_off] >> kc.qh_sh;
      let s = q4k_q5k_dm_at(sb, kc.s_off, kc.s_sh);
      return dot_k16_codes(q5k_u8x16(w[q], w[q + 1u], qh), a0, a1, a2, a3) * s.x - sum_a * s.y;
    }
  }
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = lid & 31u;
  let row0 = (wg.x * 8u + (lid >> 5u)) * 4u;
  let nj = p.k >> 4u;
  let bpr = p.k >> 8u;
  var acc0 = 0.0;
  var acc1 = 0.0;
  var acc2 = 0.0;
  var acc3 = 0.0;
  for (var j = lane; j < nj; j += 32u) {
    let a0 = a4[4u * j];
    let a1 = a4[4u * j + 1u];
    let a2 = a4[4u * j + 2u];
    let a3 = a4[4u * j + 3u];
    let sa = (a0 + a1) + (a2 + a3);
    let sum_a = sa.x + sa.y + sa.z + sa.w;
    let kc = k_col(j << 4u);
    var r0 = row0;
    for (var ri = 0u; ri < 4u; ri++) {
      let v = dot_k16(r0, bpr, kc, a0, a1, a2, a3, sum_a);
      if (ri == 0u) {
        acc0 += v;
      } else if (ri == 1u) {
        acc1 += v;
      } else if (ri == 2u) {
        acc2 += v;
      } else {
        acc3 += v;
      }
      r0 += 1u;
    }
  }
  let t0 = group_sum(acc0, lid);
  let t1 = group_sum(acc1, lid);
  let t2 = group_sum(acc2, lid);
  let t3 = group_sum(acc3, lid);
  if (lane == 0u) {
    store_one(p.offset + row0, t0 + bias[row0]);
    store_one(p.offset + row0 + 1u, t1 + bias[row0 + 1u]);
    store_one(p.offset + row0 + 2u, t2 + bias[row0 + 2u]);
    store_one(p.offset + row0 + 3u, t3 + bias[row0 + 3u]);
  }
}

// @section gemv_wide_rms
// Fused RMS norm (eps in p.alpha, no bias) + 64-thread GEMV (optional interleaved SwiGLU).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let r0 = select(wg.x, wg.x * 2u, WIDE_SWIGLU);
  let r1 = r0 + 1u;
  let nj = p.k / 8u;
  var s0 = 0.0;
  var s1 = 0.0;
  if (nj == 128u) {
    let j0 = lid;
    let j1 = lid + 64u;
    let x0 = a4[2u * j0];
    let x1 = a4[2u * j0 + 1u];
    let x2 = a4[2u * j1];
    let x3 = a4[2u * j1 + 1u];
    let sq = (dot(x0, x0) + dot(x1, x1)) + (dot(x2, x2) + dot(x3, x3));
    let r = inverseSqrt(sum64(sq, lid) / f32(p.k) + p.alpha);
    let a0 = x0 * r * norm_w4[2u * j0];
    let a1 = x1 * r * norm_w4[2u * j0 + 1u];
    let a2 = x2 * r * norm_w4[2u * j1];
    let a3 = x3 * r * norm_w4[2u * j1 + 1u];
    s0 = dot8(r0, j0, a0, a1) + dot8(r0, j1, a2, a3);
    if (WIDE_SWIGLU) {
      s1 = dot8(r1, j0, a0, a1) + dot8(r1, j1, a2, a3);
    }
  } else {
    var sq = 0.0;
    for (var j = lid; j < nj; j += 64u) {
      let x0 = a4[2u * j];
      let x1 = a4[2u * j + 1u];
      sq += dot(x0, x0) + dot(x1, x1);
    }
    let r = inverseSqrt(sum64(sq, lid) / f32(p.k) + p.alpha);
    for (var j = lid; j < nj; j += 64u) {
      let a0 = a4[2u * j] * r * norm_w4[2u * j];
      let a1 = a4[2u * j + 1u] * r * norm_w4[2u * j + 1u];
      s0 += dot8(r0, j, a0, a1);
      if (WIDE_SWIGLU) {
        s1 += dot8(r1, j, a0, a1);
      }
    }
  }
  let t0 = sum64(s0, lid);
  if (WIDE_SWIGLU) {
    let t1 = sum64(s1, lid);
    if (lid == 0u) {
      c[p.offset + wg.x] = t1 / (1.0 + exp(-t1)) * t0;
    }
  } else if (lid == 0u) {
    c[p.offset + r0] = t0;
  }
}

// @section gemv_b8_io_plain
// Plain biased epilogue hooks for `gemv_b8`.

const B8_RMS: bool = false;

fn b8_rows(wg: vec3<u32>, grp: u32) -> vec2<u32> {
  let row0 = (wg.y * 65535u + wg.x) * 8u + grp * 2u;
  return vec2(row0, row0 + 1u);
}

fn b8_clamp_rows(rows: vec2<u32>, n: u32) -> vec2<u32> {
  return vec2(min(rows.x, n - 1u), min(rows.y, n - 1u));
}

fn b8_valid(row0: u32, n: u32) -> vec2<bool> {
  return vec2(row0 < n, row0 + 1u < n);
}

fn b8_stage_tile(
  q: vec4<f32>, r0: u32, m: u32, a_stride: u32, tile_q: u32,
  l_row: u32, l_col: u32, col_h: u32, plane: u32,
) -> vec4<f32> {
  let load_ok = (tile_q + l_col) < a_stride;
  for (var mr = 0u; mr < M_MAX; mr += 2u) {
    let rr = mr + l_row;
    if (rr < m && load_ok) {
      a_lds[plane + rr * 32u + col_h] = a4[(r0 + rr) * a_stride + tile_q + l_col];
    }
  }
  return q;
}

fn b8_finish(_q: vec4<f32>, _lid: u32, _lane: u32, _grp: u32) {}

fn b8_fallback(r0: u32, m: u32, a_stride: u32, r0w: u32, r1w: u32, lane: u32) -> B8Acc {
  var acc = B8Acc();
  let nq = p.k / 4u;
  for (var j = lane; j < nq; j += 32u) {
    let w0 = load_w4(r0w, j);
    let w1 = load_w4(r1w, j);
    let a0 = a4[r0 * a_stride + j];
    acc.s0_0 += dot(w0, a0); acc.s1_0 += dot(w1, a0);
    if (M_MAX > 1u && m > 1u) { let av = a4[(r0 + 1u) * a_stride + j]; acc.s0_1 += dot(w0, av); acc.s1_1 += dot(w1, av); }
    if (M_MAX > 2u && m > 2u) { let av = a4[(r0 + 2u) * a_stride + j]; acc.s0_2 += dot(w0, av); acc.s1_2 += dot(w1, av); }
    if (M_MAX > 3u && m > 3u) { let av = a4[(r0 + 3u) * a_stride + j]; acc.s0_3 += dot(w0, av); acc.s1_3 += dot(w1, av); }
    if (M_MAX > 4u && m > 4u) { let av = a4[(r0 + 4u) * a_stride + j]; acc.s0_4 += dot(w0, av); acc.s1_4 += dot(w1, av); }
    if (M_MAX > 5u && m > 5u) { let av = a4[(r0 + 5u) * a_stride + j]; acc.s0_5 += dot(w0, av); acc.s1_5 += dot(w1, av); }
    if (M_MAX > 6u && m > 6u) { let av = a4[(r0 + 6u) * a_stride + j]; acc.s0_6 += dot(w0, av); acc.s1_6 += dot(w1, av); }
    if (M_MAX > 7u && m > 7u) { let av = a4[(r0 + 7u) * a_stride + j]; acc.s0_7 += dot(w0, av); acc.s1_7 += dot(w1, av); }
  }
  return acc;
}

fn b8_emit_row(
  ri: u32, r0: u32, valid0: bool, valid1: bool, r0w: u32, r1w: u32, c_stride: u32,
  s0: f32, s1: f32, lid: u32, lane: u32,
) {
  let bv0 = bias[r0w];
  let bv1 = bias[r1w];
  let t0 = group_sum(s0, lid);
  let t1 = group_sum(s1, lid);
  if (lane == 0u) {
    if (valid0) { store_one((r0 + ri) * c_stride + r0w, t0 + bv0); }
    if (valid1) { store_one((r0 + ri) * c_stride + r1w, t1 + bv1); }
  }
}

// @section gemv_b8_io_rms
// Fused RMSNorm hooks for `gemv_b8_rms`.

const B8_RMS: bool = true;

fn b8_rows(wg: vec3<u32>, grp: u32) -> vec2<u32> {
  let row0 = (wg.y * 65535u + wg.x) * 8u + grp * 2u;
  return vec2(row0, row0 + 1u);
}

fn b8_clamp_rows(rows: vec2<u32>, n: u32) -> vec2<u32> {
  return vec2(min(rows.x, n - 1u), min(rows.y, n - 1u));
}

fn b8_valid(row0: u32, n: u32) -> vec2<bool> {
  return vec2(row0 < n, row0 + 1u < n);
}

fn b8_emit_row(
  ri: u32, r0: u32, valid0: bool, valid1: bool, r0w: u32, r1w: u32, c_stride: u32,
  s0: f32, s1: f32, lid: u32, lane: u32,
) {
  let iv = q_red[16u + ri];
  let t0 = group_sum(s0, lid) * iv;
  let t1 = group_sum(s1, lid) * iv;
  if (lane == 0u) {
    if (valid0) { c[(r0 + ri) * c_stride + r0w] = t0; }
    if (valid1) { c[(r0 + ri) * c_stride + r1w] = t1; }
  }
}

// @section gemv_b8_io_rms_swiglu
// Fused RMSNorm + interleaved [up, gate] SwiGLU hooks for `gemv_b8_rms_swiglu`.

const B8_RMS: bool = true;

fn b8_rows(wg: vec3<u32>, grp: u32) -> vec2<u32> {
  let pair = (wg.y * 65535u + wg.x) * 4u + grp;
  let up = 2u * pair;
  return vec2(up, up + 1u);
}

fn b8_clamp_rows(rows: vec2<u32>, n: u32) -> vec2<u32> {
  let pw = min(rows.x / 2u, n - 1u);
  let up = 2u * pw;
  return vec2(up, up + 1u);
}

fn b8_valid(row0: u32, n: u32) -> vec2<bool> {
  let ok = (row0 / 2u) < n;
  return vec2(ok, ok);
}

fn b8_emit_row(
  ri: u32, r0: u32, valid0: bool, _valid1: bool, r0w: u32, _r1w: u32, _c_stride: u32,
  s0: f32, s1: f32, lid: u32, lane: u32,
) {
  let iv = q_red[16u + ri];
  let t = group_sum(s0, lid) * iv;
  let v = group_sum(s1, lid) * iv;
  if (lane == 0u && valid0) {
    c[(r0 + ri) * p.n + r0w / 2u] = (v / (1.0 + exp(-v))) * t;
  }
}

// @section gemv_b8
// Batched 8-row unrolled GEMV parameterized by `gemv_b8_io_{plain,rms,rms_swiglu}`.

struct B8Acc {
  s0_0: f32, s0_1: f32, s0_2: f32, s0_3: f32, s0_4: f32, s0_5: f32, s0_6: f32, s0_7: f32,
  s1_0: f32, s1_1: f32, s1_2: f32, s1_3: f32, s1_4: f32, s1_5: f32, s1_6: f32, s1_7: f32,
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = lid % 32u;
  let grp = lid / 32u;
  let rows = b8_rows(wg, grp);
  let valid = b8_valid(rows.x, p.n);
  let rw = b8_clamp_rows(rows, p.n);
  let r0w = rw.x;
  let r1w = rw.y;
  let m = min(p.m, 8u);
  let r0 = p.offset;
  let a_stride = p.k / 4u;
  // The high plane of `a_lds` starts after all `M_MAX` low rows.
  let hi_off = 32u * M_MAX;
  let c_stride = p.n + p.dual;
  var acc = B8Acc();
  var q = vec4<f32>(0.0);
  if (B8_RMS || WTYPE >= 2u) {
    let nj = p.k / 8u;
    let r0_w2 = r0w * nj;
    let r1_w2 = r1w * nj;
    let l_row = lid >> 6u;
    let l_col = lid & 63u;
    let col_h = l_col >> 1u;
    let plane = (l_col & 1u) * hi_off;
    for (var base = 0u; base < nj; base += 32u) {
      q = b8_stage_tile(q, r0, m, a_stride, 2u * base, l_row, l_col, col_h, plane);
      workgroupBarrier();
      let j = base + lane;
      if (j < nj) {
        let ww0 = load_w8_fast(r0w, r0_w2, j);
        let ww1 = load_w8_fast(r1w, r1_w2, j);
        let w0a = ww0.a; let w0b = ww0.b;
        let w1a = ww1.a; let w1b = ww1.b;
        let va0 = a_lds[lane]; let vb0 = a_lds[hi_off + lane];
        acc.s0_0 += dot(w0a, va0) + dot(w0b, vb0);
        acc.s1_0 += dot(w1a, va0) + dot(w1b, vb0);
        if (M_MAX > 1u && m > 1u) {
          let va = a_lds[32u + lane]; let vb = a_lds[hi_off + 32u + lane];
          acc.s0_1 += dot(w0a, va) + dot(w0b, vb);
          acc.s1_1 += dot(w1a, va) + dot(w1b, vb);
        }
        if (M_MAX > 2u && m > 2u) {
          let va = a_lds[64u + lane]; let vb = a_lds[hi_off + 64u + lane];
          acc.s0_2 += dot(w0a, va) + dot(w0b, vb);
          acc.s1_2 += dot(w1a, va) + dot(w1b, vb);
        }
        if (M_MAX > 3u && m > 3u) {
          let va = a_lds[96u + lane]; let vb = a_lds[hi_off + 96u + lane];
          acc.s0_3 += dot(w0a, va) + dot(w0b, vb);
          acc.s1_3 += dot(w1a, va) + dot(w1b, vb);
        }
        if (M_MAX > 4u && m > 4u) {
          let va = a_lds[128u + lane]; let vb = a_lds[hi_off + 128u + lane];
          acc.s0_4 += dot(w0a, va) + dot(w0b, vb);
          acc.s1_4 += dot(w1a, va) + dot(w1b, vb);
        }
        if (M_MAX > 5u && m > 5u) {
          let va = a_lds[160u + lane]; let vb = a_lds[hi_off + 160u + lane];
          acc.s0_5 += dot(w0a, va) + dot(w0b, vb);
          acc.s1_5 += dot(w1a, va) + dot(w1b, vb);
        }
        if (M_MAX > 6u && m > 6u) {
          let va = a_lds[192u + lane]; let vb = a_lds[hi_off + 192u + lane];
          acc.s0_6 += dot(w0a, va) + dot(w0b, vb);
          acc.s1_6 += dot(w1a, va) + dot(w1b, vb);
        }
        if (M_MAX > 7u && m > 7u) {
          let va = a_lds[224u + lane]; let vb = a_lds[hi_off + 224u + lane];
          acc.s0_7 += dot(w0a, va) + dot(w0b, vb);
          acc.s1_7 += dot(w1a, va) + dot(w1b, vb);
        }
      }
      if (base + 32u < nj) { workgroupBarrier(); }
    }
  } else {
    acc = b8_fallback(r0, m, a_stride, r0w, r1w, lane);
  }
  b8_finish(q, lid, lane, grp);
  b8_emit_row(0u, r0, valid.x, valid.y, r0w, r1w, c_stride, acc.s0_0, acc.s1_0, lid, lane);
  if (M_MAX > 1u && m > 1u) { b8_emit_row(1u, r0, valid.x, valid.y, r0w, r1w, c_stride, acc.s0_1, acc.s1_1, lid, lane); }
  if (M_MAX > 2u && m > 2u) { b8_emit_row(2u, r0, valid.x, valid.y, r0w, r1w, c_stride, acc.s0_2, acc.s1_2, lid, lane); }
  if (M_MAX > 3u && m > 3u) { b8_emit_row(3u, r0, valid.x, valid.y, r0w, r1w, c_stride, acc.s0_3, acc.s1_3, lid, lane); }
  if (M_MAX > 4u && m > 4u) { b8_emit_row(4u, r0, valid.x, valid.y, r0w, r1w, c_stride, acc.s0_4, acc.s1_4, lid, lane); }
  if (M_MAX > 5u && m > 5u) { b8_emit_row(5u, r0, valid.x, valid.y, r0w, r1w, c_stride, acc.s0_5, acc.s1_5, lid, lane); }
  if (M_MAX > 6u && m > 6u) { b8_emit_row(6u, r0, valid.x, valid.y, r0w, r1w, c_stride, acc.s0_6, acc.s1_6, lid, lane); }
  if (M_MAX > 7u && m > 7u) { b8_emit_row(7u, r0, valid.x, valid.y, r0w, r1w, c_stride, acc.s0_7, acc.s1_7, lid, lane); }
}
