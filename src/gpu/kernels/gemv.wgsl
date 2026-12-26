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
// Fused RMS norm (eps in p.alpha, no bias) + gemv_wide: one row per 64-thread workgroup.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let row = wg.x;
  let nj = p.k / 8u;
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
    let s = dot8(row, j0, a0, a1) + dot8(row, j1, a2, a3);
    let t = sum64(s, lid);
    if (lid == 0u) {
      c[p.offset + row] = t;
    }
  } else {
    var sq = 0.0;
    for (var j = lid; j < nj; j += 64u) {
      let x0 = a4[2u * j];
      let x1 = a4[2u * j + 1u];
      sq += dot(x0, x0) + dot(x1, x1);
    }
    let r = inverseSqrt(sum64(sq, lid) / f32(p.k) + p.alpha);
    var s = 0.0;
    for (var j = lid; j < nj; j += 64u) {
      let a0 = a4[2u * j] * r * norm_w4[2u * j];
      let a1 = a4[2u * j + 1u] * r * norm_w4[2u * j + 1u];
      s += dot8(row, j, a0, a1);
    }
    let t = sum64(s, lid);
    if (lid == 0u) {
      c[p.offset + row] = t;
    }
  }
}

// @section gemv_wide_rms_swiglu
// Fused RMS norm + interleaved [up, gate] SwiGLU: one 64-thread workgroup per output element.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let r0 = wg.x * 2u;
  let r1 = r0 + 1u;
  let nj = p.k / 8u;
  var s0 = 0.0;
  var s1 = 0.0;
  if (nj == 128u) {
    let j0 = lid;
    let j1 = lid + 64u;
    let x0 = a4[2u * j0];
    let x1 = a4[2u * j0 + 1u];
    var sq = dot(x0, x0) + dot(x1, x1);
    {
      let x2 = a4[2u * j1];
      let x3 = a4[2u * j1 + 1u];
      sq += dot(x2, x2) + dot(x3, x3);
    }
    let r = inverseSqrt(sum64(sq, lid) / f32(p.k) + p.alpha);
    let a0 = x0 * r * norm_w4[2u * j0];
    let a1 = x1 * r * norm_w4[2u * j0 + 1u];
    s0 = dot8(r0, j0, a0, a1);
    s1 = dot8(r1, j0, a0, a1);
    let a2 = a4[2u * j1] * r * norm_w4[2u * j1];
    let a3 = a4[2u * j1 + 1u] * r * norm_w4[2u * j1 + 1u];
    s0 += dot8(r0, j1, a2, a3);
    s1 += dot8(r1, j1, a2, a3);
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
      s1 += dot8(r1, j, a0, a1);
    }
  }
  let t0 = sum64(s0, lid);
  let t1 = sum64(s1, lid);
  if (lid == 0u) {
    c[p.offset + wg.x] = t1 / (1.0 + exp(-t1)) * t0;
  }
}

// @section gemv_b8
// Batched 8-row unrolled GEMV (matches emit_gemv_b8(B8Kind::Plain)).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = lid % 32u;
  let grp = lid / 32u;
  let row0 = (wg.y * 65535u + wg.x) * 8u + grp * 2u;
  let row1 = row0 + 1u;
  let valid0 = row0 < p.n;
  let valid1 = row1 < p.n;
  let r0w = min(row0, p.n - 1u);
  let r1w = min(row1, p.n - 1u);
  let m = min(p.m, 8u);
  let r0 = p.offset;
  let a_stride = p.k / 4u;
  // The high plane of `a_lds` starts after all `M_MAX` low rows.
  let hi_off = 32u * M_MAX;
  let c_stride = p.n + p.dual;
  var s0_0 = 0.0; var s0_1 = 0.0; var s0_2 = 0.0; var s0_3 = 0.0; var s0_4 = 0.0; var s0_5 = 0.0; var s0_6 = 0.0; var s0_7 = 0.0;
  var s1_0 = 0.0; var s1_1 = 0.0; var s1_2 = 0.0; var s1_3 = 0.0; var s1_4 = 0.0; var s1_5 = 0.0; var s1_6 = 0.0; var s1_7 = 0.0;
  if (WTYPE >= 2u) {
    let nj = p.k / 8u;
    let r0_w2 = r0w * nj;
    let r1_w2 = r1w * nj;
    let l_row = lid >> 6u;
    let l_col = lid & 63u;
    let col_h = l_col >> 1u;
    let plane = (l_col & 1u) * hi_off;
    for (var base = 0u; base < nj; base += 32u) {
      let tile_q = 2u * base;
      let load_ok = (tile_q + l_col) < a_stride;
      for (var mr = 0u; mr < M_MAX; mr += 2u) {
        let rr = mr + l_row;
        if (rr < m && load_ok) {
          let xv = a4[(r0 + rr) * a_stride + tile_q + l_col];
          a_lds[plane + rr * 32u + col_h] = xv;
        }
      }
      workgroupBarrier();
      let j = base + lane;
      if (j < nj) {
        let ww0 = load_w8_fast(r0w, r0_w2, j);
        let ww1 = load_w8_fast(r1w, r1_w2, j);
        let w0a = ww0.a; let w0b = ww0.b;
        let w1a = ww1.a; let w1b = ww1.b;
        let va0 = a_lds[lane]; let vb0 = a_lds[hi_off + lane];
        s0_0 += dot(w0a, va0) + dot(w0b, vb0);
        s1_0 += dot(w1a, va0) + dot(w1b, vb0);
        if (M_MAX > 1u && m > 1u) {
          let va = a_lds[32u + lane]; let vb = a_lds[hi_off + 32u + lane];
          s0_1 += dot(w0a, va) + dot(w0b, vb);
          s1_1 += dot(w1a, va) + dot(w1b, vb);
        }
        if (M_MAX > 2u && m > 2u) {
          let va = a_lds[64u + lane]; let vb = a_lds[hi_off + 64u + lane];
          s0_2 += dot(w0a, va) + dot(w0b, vb);
          s1_2 += dot(w1a, va) + dot(w1b, vb);
        }
        if (M_MAX > 3u && m > 3u) {
          let va = a_lds[96u + lane]; let vb = a_lds[hi_off + 96u + lane];
          s0_3 += dot(w0a, va) + dot(w0b, vb);
          s1_3 += dot(w1a, va) + dot(w1b, vb);
        }
        if (M_MAX > 4u && m > 4u) {
          let va = a_lds[128u + lane]; let vb = a_lds[hi_off + 128u + lane];
          s0_4 += dot(w0a, va) + dot(w0b, vb);
          s1_4 += dot(w1a, va) + dot(w1b, vb);
        }
        if (M_MAX > 5u && m > 5u) {
          let va = a_lds[160u + lane]; let vb = a_lds[hi_off + 160u + lane];
          s0_5 += dot(w0a, va) + dot(w0b, vb);
          s1_5 += dot(w1a, va) + dot(w1b, vb);
        }
        if (M_MAX > 6u && m > 6u) {
          let va = a_lds[192u + lane]; let vb = a_lds[hi_off + 192u + lane];
          s0_6 += dot(w0a, va) + dot(w0b, vb);
          s1_6 += dot(w1a, va) + dot(w1b, vb);
        }
        if (M_MAX > 7u && m > 7u) {
          let va = a_lds[224u + lane]; let vb = a_lds[hi_off + 224u + lane];
          s0_7 += dot(w0a, va) + dot(w0b, vb);
          s1_7 += dot(w1a, va) + dot(w1b, vb);
        }
      }
      if (base + 32u < nj) { workgroupBarrier(); }
    }
  } else {
    let nq = p.k / 4u;
    for (var j = lane; j < nq; j += 32u) {
      let w0 = load_w4(r0w, j);
      let w1 = load_w4(r1w, j);
      let a0 = a4[r0 * a_stride + j];
      s0_0 += dot(w0, a0); s1_0 += dot(w1, a0);
      if (M_MAX > 1u && m > 1u) { let av = a4[(r0 + 1u) * a_stride + j]; s0_1 += dot(w0, av); s1_1 += dot(w1, av); }
      if (M_MAX > 2u && m > 2u) { let av = a4[(r0 + 2u) * a_stride + j]; s0_2 += dot(w0, av); s1_2 += dot(w1, av); }
      if (M_MAX > 3u && m > 3u) { let av = a4[(r0 + 3u) * a_stride + j]; s0_3 += dot(w0, av); s1_3 += dot(w1, av); }
      if (M_MAX > 4u && m > 4u) { let av = a4[(r0 + 4u) * a_stride + j]; s0_4 += dot(w0, av); s1_4 += dot(w1, av); }
      if (M_MAX > 5u && m > 5u) { let av = a4[(r0 + 5u) * a_stride + j]; s0_5 += dot(w0, av); s1_5 += dot(w1, av); }
      if (M_MAX > 6u && m > 6u) { let av = a4[(r0 + 6u) * a_stride + j]; s0_6 += dot(w0, av); s1_6 += dot(w1, av); }
      if (M_MAX > 7u && m > 7u) { let av = a4[(r0 + 7u) * a_stride + j]; s0_7 += dot(w0, av); s1_7 += dot(w1, av); }
    }
  }
  let bv0 = bias[r0w];
  let bv1 = bias[r1w];
  let t0 = group_sum(s0_0, lid); let t1 = group_sum(s1_0, lid);
  if (lane == 0u) {
    if (valid0) { store_one(r0 * c_stride + row0, t0 + bv0); }
    if (valid1) { store_one(r0 * c_stride + row1, t1 + bv1); }
  }
  if (M_MAX > 1u && m > 1u) {
    let t0 = group_sum(s0_1, lid); let t1 = group_sum(s1_1, lid);
    if (lane == 0u) {
      if (valid0) { store_one((r0 + 1u) * c_stride + row0, t0 + bv0); }
      if (valid1) { store_one((r0 + 1u) * c_stride + row1, t1 + bv1); }
    }
  }
  if (M_MAX > 2u && m > 2u) {
    let t0 = group_sum(s0_2, lid); let t1 = group_sum(s1_2, lid);
    if (lane == 0u) {
      if (valid0) { store_one((r0 + 2u) * c_stride + row0, t0 + bv0); }
      if (valid1) { store_one((r0 + 2u) * c_stride + row1, t1 + bv1); }
    }
  }
  if (M_MAX > 3u && m > 3u) {
    let t0 = group_sum(s0_3, lid); let t1 = group_sum(s1_3, lid);
    if (lane == 0u) {
      if (valid0) { store_one((r0 + 3u) * c_stride + row0, t0 + bv0); }
      if (valid1) { store_one((r0 + 3u) * c_stride + row1, t1 + bv1); }
    }
  }
  if (M_MAX > 4u && m > 4u) {
    let t0 = group_sum(s0_4, lid); let t1 = group_sum(s1_4, lid);
    if (lane == 0u) {
      if (valid0) { store_one((r0 + 4u) * c_stride + row0, t0 + bv0); }
      if (valid1) { store_one((r0 + 4u) * c_stride + row1, t1 + bv1); }
    }
  }
  if (M_MAX > 5u && m > 5u) {
    let t0 = group_sum(s0_5, lid); let t1 = group_sum(s1_5, lid);
    if (lane == 0u) {
      if (valid0) { store_one((r0 + 5u) * c_stride + row0, t0 + bv0); }
      if (valid1) { store_one((r0 + 5u) * c_stride + row1, t1 + bv1); }
    }
  }
  if (M_MAX > 6u && m > 6u) {
    let t0 = group_sum(s0_6, lid); let t1 = group_sum(s1_6, lid);
    if (lane == 0u) {
      if (valid0) { store_one((r0 + 6u) * c_stride + row0, t0 + bv0); }
      if (valid1) { store_one((r0 + 6u) * c_stride + row1, t1 + bv1); }
    }
  }
  if (M_MAX > 7u && m > 7u) {
    let t0 = group_sum(s0_7, lid); let t1 = group_sum(s1_7, lid);
    if (lane == 0u) {
      if (valid0) { store_one((r0 + 7u) * c_stride + row0, t0 + bv0); }
      if (valid1) { store_one((r0 + 7u) * c_stride + row1, t1 + bv1); }
    }
  }
}

// @section gemv_b8_rms
// Batched 8-row unrolled RMSNorm+GEMV (matches emit_gemv_b8(B8Kind::Rms)).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = lid % 32u;
  let grp = lid / 32u;
  let row0 = (wg.y * 65535u + wg.x) * 8u + grp * 2u;
  let row1 = row0 + 1u;
  let valid0 = row0 < p.n;
  let valid1 = row1 < p.n;
  let r0w = min(row0, p.n - 1u);
  let r1w = min(row1, p.n - 1u);
  let m = min(p.m, 8u);
  let r0 = p.offset;
  let a_stride = p.k / 4u;
  // The high plane of `a_lds` starts after all `M_MAX` low rows.
  let hi_off = 32u * M_MAX;
  let c_stride = p.n + p.dual;
  var q = vec4<f32>(0.0);
  var s0_0 = 0.0; var s0_1 = 0.0; var s0_2 = 0.0; var s0_3 = 0.0; var s0_4 = 0.0; var s0_5 = 0.0; var s0_6 = 0.0; var s0_7 = 0.0;
  var s1_0 = 0.0; var s1_1 = 0.0; var s1_2 = 0.0; var s1_3 = 0.0; var s1_4 = 0.0; var s1_5 = 0.0; var s1_6 = 0.0; var s1_7 = 0.0;
  let nj = p.k / 8u;
  let r0_w2 = r0w * nj;
  let r1_w2 = r1w * nj;
  let l_row = lid >> 6u;
  let l_col = lid & 63u;
  let col_h = l_col >> 1u;
  let plane = (l_col & 1u) * hi_off;
  for (var base = 0u; base < nj; base += 32u) {
    let tile_q = 2u * base;
    q = rms_stage_tile(q, r0, m, a_stride, tile_q, l_row, l_col, col_h, plane);
    workgroupBarrier();
    let j = base + lane;
    if (j < nj) {
      let ww0 = load_w8_fast(r0w, r0_w2, j);
      let ww1 = load_w8_fast(r1w, r1_w2, j);
      let w0a = ww0.a; let w0b = ww0.b;
      let w1a = ww1.a; let w1b = ww1.b;
      let va0 = a_lds[lane]; let vb0 = a_lds[hi_off + lane];
      s0_0 += dot(w0a, va0) + dot(w0b, vb0);
      s1_0 += dot(w1a, va0) + dot(w1b, vb0);
      if (M_MAX > 1u && m > 1u) {
        let va = a_lds[32u + lane]; let vb = a_lds[hi_off + 32u + lane];
        s0_1 += dot(w0a, va) + dot(w0b, vb);
        s1_1 += dot(w1a, va) + dot(w1b, vb);
      }
      if (M_MAX > 2u && m > 2u) {
        let va = a_lds[64u + lane]; let vb = a_lds[hi_off + 64u + lane];
        s0_2 += dot(w0a, va) + dot(w0b, vb);
        s1_2 += dot(w1a, va) + dot(w1b, vb);
      }
      if (M_MAX > 3u && m > 3u) {
        let va = a_lds[96u + lane]; let vb = a_lds[hi_off + 96u + lane];
        s0_3 += dot(w0a, va) + dot(w0b, vb);
        s1_3 += dot(w1a, va) + dot(w1b, vb);
      }
      if (M_MAX > 4u && m > 4u) {
        let va = a_lds[128u + lane]; let vb = a_lds[hi_off + 128u + lane];
        s0_4 += dot(w0a, va) + dot(w0b, vb);
        s1_4 += dot(w1a, va) + dot(w1b, vb);
      }
      if (M_MAX > 5u && m > 5u) {
        let va = a_lds[160u + lane]; let vb = a_lds[hi_off + 160u + lane];
        s0_5 += dot(w0a, va) + dot(w0b, vb);
        s1_5 += dot(w1a, va) + dot(w1b, vb);
      }
      if (M_MAX > 6u && m > 6u) {
        let va = a_lds[192u + lane]; let vb = a_lds[hi_off + 192u + lane];
        s0_6 += dot(w0a, va) + dot(w0b, vb);
        s1_6 += dot(w1a, va) + dot(w1b, vb);
      }
      if (M_MAX > 7u && m > 7u) {
        let va = a_lds[224u + lane]; let vb = a_lds[hi_off + 224u + lane];
        s0_7 += dot(w0a, va) + dot(w0b, vb);
        s1_7 += dot(w1a, va) + dot(w1b, vb);
      }
    }
    if (base + 32u < nj) { workgroupBarrier(); }
  }
  rms_finish(q, lid, lane, grp);
  let iv = q_red[16u];
  let t0 = group_sum(s0_0, lid) * iv; let t1 = group_sum(s1_0, lid) * iv;
  if (lane == 0u) {
    if (valid0) { c[r0 * c_stride + row0] = t0; }
    if (valid1) { c[r0 * c_stride + row1] = t1; }
  }
  if (M_MAX > 1u && m > 1u) {
    let iv = q_red[17u];
    let t0 = group_sum(s0_1, lid) * iv; let t1 = group_sum(s1_1, lid) * iv;
    if (lane == 0u) {
      if (valid0) { c[(r0 + 1u) * c_stride + row0] = t0; }
      if (valid1) { c[(r0 + 1u) * c_stride + row1] = t1; }
    }
  }
  if (M_MAX > 2u && m > 2u) {
    let iv = q_red[18u];
    let t0 = group_sum(s0_2, lid) * iv; let t1 = group_sum(s1_2, lid) * iv;
    if (lane == 0u) {
      if (valid0) { c[(r0 + 2u) * c_stride + row0] = t0; }
      if (valid1) { c[(r0 + 2u) * c_stride + row1] = t1; }
    }
  }
  if (M_MAX > 3u && m > 3u) {
    let iv = q_red[19u];
    let t0 = group_sum(s0_3, lid) * iv; let t1 = group_sum(s1_3, lid) * iv;
    if (lane == 0u) {
      if (valid0) { c[(r0 + 3u) * c_stride + row0] = t0; }
      if (valid1) { c[(r0 + 3u) * c_stride + row1] = t1; }
    }
  }
  if (M_MAX > 4u && m > 4u) {
    let iv = q_red[20u];
    let t0 = group_sum(s0_4, lid) * iv; let t1 = group_sum(s1_4, lid) * iv;
    if (lane == 0u) {
      if (valid0) { c[(r0 + 4u) * c_stride + row0] = t0; }
      if (valid1) { c[(r0 + 4u) * c_stride + row1] = t1; }
    }
  }
  if (M_MAX > 5u && m > 5u) {
    let iv = q_red[21u];
    let t0 = group_sum(s0_5, lid) * iv; let t1 = group_sum(s1_5, lid) * iv;
    if (lane == 0u) {
      if (valid0) { c[(r0 + 5u) * c_stride + row0] = t0; }
      if (valid1) { c[(r0 + 5u) * c_stride + row1] = t1; }
    }
  }
  if (M_MAX > 6u && m > 6u) {
    let iv = q_red[22u];
    let t0 = group_sum(s0_6, lid) * iv; let t1 = group_sum(s1_6, lid) * iv;
    if (lane == 0u) {
      if (valid0) { c[(r0 + 6u) * c_stride + row0] = t0; }
      if (valid1) { c[(r0 + 6u) * c_stride + row1] = t1; }
    }
  }
  if (M_MAX > 7u && m > 7u) {
    let iv = q_red[23u];
    let t0 = group_sum(s0_7, lid) * iv; let t1 = group_sum(s1_7, lid) * iv;
    if (lane == 0u) {
      if (valid0) { c[(r0 + 7u) * c_stride + row0] = t0; }
      if (valid1) { c[(r0 + 7u) * c_stride + row1] = t1; }
    }
  }
}

// @section gemv_b8_rms_swiglu
// Batched 8-row unrolled RMSNorm+SwiGLU GEMV (matches emit_gemv_b8(B8Kind::RmsSwiGlu)).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = lid % 32u;
  let grp = lid / 32u;
  let pair = (wg.y * 65535u + wg.x) * 4u + grp;
  let valid = pair < p.n;
  let pw = min(pair, p.n - 1u);
  let up_row = 2u * pw;
  let gate_row = up_row + 1u;
  let m = min(p.m, 8u);
  let r0 = p.offset;
  let a_stride = p.k / 4u;
  // The high plane of `a_lds` starts after all `M_MAX` low rows.
  let hi_off = 32u * M_MAX;
  var q = vec4<f32>(0.0);
  var u0 = 0.0; var u1 = 0.0; var u2 = 0.0; var u3 = 0.0; var u4 = 0.0; var u5 = 0.0; var u6 = 0.0; var u7 = 0.0;
  var g0 = 0.0; var g1 = 0.0; var g2 = 0.0; var g3 = 0.0; var g4 = 0.0; var g5 = 0.0; var g6 = 0.0; var g7 = 0.0;
  let nj = p.k / 8u;
  let up_w2 = up_row * nj;
  let gate_w2 = gate_row * nj;
  let l_row = lid >> 6u;
  let l_col = lid & 63u;
  let col_h = l_col >> 1u;
  let plane = (l_col & 1u) * hi_off;
  for (var base = 0u; base < nj; base += 32u) {
    let tile_q = 2u * base;
    q = rms_stage_tile(q, r0, m, a_stride, tile_q, l_row, l_col, col_h, plane);
    workgroupBarrier();
    let j = base + lane;
    if (j < nj) {
      let ww0 = load_w8_fast(up_row, up_w2, j);
      let ww1 = load_w8_fast(gate_row, gate_w2, j);
      let wua = ww0.a; let wub = ww0.b;
      let wga = ww1.a; let wgb = ww1.b;
      let va0 = a_lds[lane]; let vb0 = a_lds[hi_off + lane];
      u0 += dot(wua, va0) + dot(wub, vb0);
      g0 += dot(wga, va0) + dot(wgb, vb0);
      if (M_MAX > 1u && m > 1u) {
        let va = a_lds[32u + lane]; let vb = a_lds[hi_off + 32u + lane];
        u1 += dot(wua, va) + dot(wub, vb);
        g1 += dot(wga, va) + dot(wgb, vb);
      }
      if (M_MAX > 2u && m > 2u) {
        let va = a_lds[64u + lane]; let vb = a_lds[hi_off + 64u + lane];
        u2 += dot(wua, va) + dot(wub, vb);
        g2 += dot(wga, va) + dot(wgb, vb);
      }
      if (M_MAX > 3u && m > 3u) {
        let va = a_lds[96u + lane]; let vb = a_lds[hi_off + 96u + lane];
        u3 += dot(wua, va) + dot(wub, vb);
        g3 += dot(wga, va) + dot(wgb, vb);
      }
      if (M_MAX > 4u && m > 4u) {
        let va = a_lds[128u + lane]; let vb = a_lds[hi_off + 128u + lane];
        u4 += dot(wua, va) + dot(wub, vb);
        g4 += dot(wga, va) + dot(wgb, vb);
      }
      if (M_MAX > 5u && m > 5u) {
        let va = a_lds[160u + lane]; let vb = a_lds[hi_off + 160u + lane];
        u5 += dot(wua, va) + dot(wub, vb);
        g5 += dot(wga, va) + dot(wgb, vb);
      }
      if (M_MAX > 6u && m > 6u) {
        let va = a_lds[192u + lane]; let vb = a_lds[hi_off + 192u + lane];
        u6 += dot(wua, va) + dot(wub, vb);
        g6 += dot(wga, va) + dot(wgb, vb);
      }
      if (M_MAX > 7u && m > 7u) {
        let va = a_lds[224u + lane]; let vb = a_lds[hi_off + 224u + lane];
        u7 += dot(wua, va) + dot(wub, vb);
        g7 += dot(wga, va) + dot(wgb, vb);
      }
    }
    if (base + 32u < nj) { workgroupBarrier(); }
  }
  rms_finish(q, lid, lane, grp);
  let iv = q_red[16u];
  let t = group_sum(u0, lid) * iv; let v = group_sum(g0, lid) * iv;
  if (lane == 0u && valid) { c[r0 * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  if (M_MAX > 1u && m > 1u) {
    let iv = q_red[17u];
    let t = group_sum(u1, lid) * iv; let v = group_sum(g1, lid) * iv;
    if (lane == 0u && valid) { c[(r0 + 1u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
  if (M_MAX > 2u && m > 2u) {
    let iv = q_red[18u];
    let t = group_sum(u2, lid) * iv; let v = group_sum(g2, lid) * iv;
    if (lane == 0u && valid) { c[(r0 + 2u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
  if (M_MAX > 3u && m > 3u) {
    let iv = q_red[19u];
    let t = group_sum(u3, lid) * iv; let v = group_sum(g3, lid) * iv;
    if (lane == 0u && valid) { c[(r0 + 3u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
  if (M_MAX > 4u && m > 4u) {
    let iv = q_red[20u];
    let t = group_sum(u4, lid) * iv; let v = group_sum(g4, lid) * iv;
    if (lane == 0u && valid) { c[(r0 + 4u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
  if (M_MAX > 5u && m > 5u) {
    let iv = q_red[21u];
    let t = group_sum(u5, lid) * iv; let v = group_sum(g5, lid) * iv;
    if (lane == 0u && valid) { c[(r0 + 5u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
  if (M_MAX > 6u && m > 6u) {
    let iv = q_red[22u];
    let t = group_sum(u6, lid) * iv; let v = group_sum(g6, lid) * iv;
    if (lane == 0u && valid) { c[(r0 + 6u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
  if (M_MAX > 7u && m > 7u) {
    let iv = q_red[23u];
    let t = group_sum(u7, lid) * iv; let v = group_sum(g7, lid) * iv;
    if (lane == 0u && valid) { c[(r0 + 7u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
}
