// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

// @section f16_gemm_helpers
// Shared F16 GEMM helpers (bindings are emitted by `interface!`).

fn scale_from_pair(sp_raw: u32, s_idx: u32) -> f32 {
  let sp = unpack2x16float(sp_raw);
  return select(sp.x, sp.y, (s_idx & 1u) != 0u);
}

fn dequant_i8x4(word: u32, s: f32) -> vec4<f32> {
  return vec4<f32>(unpack4xI8(word)) * s;
}

fn store_row_strided(m: u32, col0: u32, step: u32, acc: vec4<f32>) {
  if (m < p.m) {
    let row_offset = m * (p.n + p.dual);
    epilogue(row_offset, col0, acc.x);
    epilogue(row_offset, col0 + step, acc.y);
    epilogue(row_offset, col0 + 2u * step, acc.z);
    epilogue(row_offset, col0 + 3u * step, acc.w);
  }
}

// @section f16_q8_helpers
// Shared Q8_0 dequantization helper for gemm_f16*.wgsl (expects `w2` and `scales_u32`).

fn q8_scale(s_idx: u32) -> f32 {
  return scale_from_pair(scales_u32[s_idx >> 1u], s_idx);
}

fn q8_dequant_at(col: u32, q: u32) -> vec4<f32> {
  let wb = w2[col * (p.k >> 3u) + (q >> 1u)];
  let word = select(wb.x, wb.y, (q & 1u) != 0u);
  let s_idx = col * (p.k >> 5u) + (q >> 3u);
  return dequant_i8x4(word, q8_scale(s_idx));
}

// @section gemm_f16_tile
// Shared tile staging, FMA, and overflow check for gemm_f16_{q8,f16,f32}.wgsl.

override ROWS: u32 = 64u;

var<workgroup> at: array<vec4<f16>, 1024>;
var<workgroup> wt: array<vec4<f16>, 1024>;

// Any activation outside binary16's finite range (>= 65520) converts to ±inf in f16, making any
// dot product on that row ±inf or NaN (including inf * 0 = NaN). Summing all accumulator lanes
// preserves non-finiteness in the exponent bits with zero work inside the K loop.
fn acc_non_finite(acc: Acc) -> bool {
  var s = acc.c0 + acc.c1;
  if (ROWS == 64u) {
    s += acc.c2 + acc.c3;
  }
  let t = (s.x + s.y) + (s.z + s.w);
  return (bitcast<u32>(t) & 0x7f800000u) == 0x7f800000u;
}

fn tile_origin(wg: vec3<u32>) -> vec2<u32> {
  var column = wg.x;
  var row = wg.y;
  if (ROWS == 64u && p.n >= 1024u && p.k >= 1024u) {
    let columns = (p.n + 63u) >> 6u;
    let rows = (p.m + ROWS - 1u) / ROWS;
    let first = wg.y & ~1u;
    if (first + 1u < rows) {
      let i = (wg.y & 1u) * columns + wg.x;
      column = i >> 1u;
      row = first + (i & 1u);
    }
  }
  return vec2(column * 64u, row * ROWS);
}

struct Acc {
  c0: vec4<f32>,
  c1: vec4<f32>,
  c2: vec4<f32>,
  c3: vec4<f32>,
}

struct ActPair {
  a0: vec4<f32>,
  a1: vec4<f32>,
}

fn load_a(r: u32, a_row0: u32, a_row1: u32, off: u32) -> ActPair {
  var a0 = vec4<f32>(0.0);
  var a1 = vec4<f32>(0.0);
  if (r < p.m) {
    a0 = a4[a_row0 + off];
  }
  if (ROWS == 64u && r + 32u < p.m) {
    a1 = a4[a_row1 + off];
  }
  return ActPair(a0, a1);
}

fn stage_a(buf: u32, ar: u32, ak: u32, v: ActPair) {
  at[buf + (ar << 3u) + ak] = vec4<f16>(v.a0);
  if (ROWS == 64u) {
    at[buf + ((ar + 32u) << 3u) + ak] = vec4<f16>(v.a1);
  }
}

fn stage_w(buf: u32, kw: u32, col: u32, w0: vec4<f16>, w1: vec4<f16>) {
  wt[buf + (2u * kw) * 64u + col] = w0;
  wt[buf + (2u * kw + 1u) * 64u + col] = w1;
}

fn fma_tile(cur: u32, at_row: u32, tx: u32, init: Acc) -> Acc {
  var c0 = init.c0;
  var c1 = init.c1;
  var c2 = init.c2;
  var c3 = init.c3;
  for (var kq = 0u; kq < 8u; kq++) {
    let a_k = cur + at_row + kq;
    let a0 = vec4<f32>(at[a_k]);
    let a1 = vec4<f32>(at[a_k + 128u]);
    var a2: vec4<f32>;
    var a3: vec4<f32>;
    if (ROWS == 64u) {
      a2 = vec4<f32>(at[a_k + 256u]);
      a3 = vec4<f32>(at[a_k + 384u]);
    }
    let w_k = cur + kq * 64u + tx;
    let b0 = vec4<f32>(wt[w_k]);
    c0.x += dot(a0, b0);
    c1.x += dot(a1, b0);
    if (ROWS == 64u) { c2.x += dot(a2, b0); c3.x += dot(a3, b0); }
    let b1 = vec4<f32>(wt[w_k + 16u]);
    c0.y += dot(a0, b1);
    c1.y += dot(a1, b1);
    if (ROWS == 64u) { c2.y += dot(a2, b1); c3.y += dot(a3, b1); }
    let b2 = vec4<f32>(wt[w_k + 32u]);
    c0.z += dot(a0, b2);
    c1.z += dot(a1, b2);
    if (ROWS == 64u) { c2.z += dot(a2, b2); c3.z += dot(a3, b2); }
    let b3 = vec4<f32>(wt[w_k + 48u]);
    c0.w += dot(a0, b3);
    c1.w += dot(a1, b3);
    if (ROWS == 64u) { c2.w += dot(a2, b3); c3.w += dot(a3, b3); }
  }
  return Acc(c0, c1, c2, c3);
}

fn store_tile(m0: u32, n0: u32, tx: u32, ty: u32, acc: Acc) {
  store_row_strided(m0 + ty, n0 + tx, 16u, acc.c0);
  store_row_strided(m0 + ty + 16u, n0 + tx, 16u, acc.c1);
  if (ROWS == 64u) {
    store_row_strided(m0 + ty + 32u, n0 + tx, 16u, acc.c2);
    store_row_strided(m0 + ty + 48u, n0 + tx, 16u, acc.c3);
  }
}

// @section gemm_f16_q8
// Portable F16-staged Q8_0 GEMM on non-cooperative GPUs with shader-f16.

fn exact_row_q8(row: u32, n0: u32, tx: u32) -> vec4<f32> {
  if (row >= p.m) {
    return vec4<f32>(0.0);
  }
  let k4 = p.k >> 2u;
  let a_off = row * k4;
  var out = vec4<f32>(0.0);
  for (var ci = 0u; ci < 4u; ci++) {
    let col = n0 + tx + ci * 16u;
    if (col < p.n) {
      var sum = 0.0;
      for (var q = 0u; q < k4; q++) {
        sum += dot(half4(a4[a_off + q]), half4(q8_dequant_at(col, q)));
      }
      out[ci] = sum;
    }
  }
  return out;
}

fn exact_acc_q8(m0: u32, n0: u32, tx: u32, ty: u32) -> Acc {
  var acc: Acc;
  acc.c0 = exact_row_q8(m0 + ty, n0, tx);
  acc.c1 = exact_row_q8(m0 + ty + 16u, n0, tx);
  if (ROWS == 64u) {
    acc.c2 = exact_row_q8(m0 + ty + 32u, n0, tx);
    acc.c3 = exact_row_q8(m0 + ty + 48u, n0, tx);
  }
  return acc;
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let total_steps = p.k >> 5u;
  if (total_steps == 0u) {
    return;
  }
  let origin = tile_origin(wg);
  let n0 = origin.x;
  let m0 = origin.y;
  let tx = lid % 16u;
  let ty = lid / 16u;
  let ar = lid / 8u;
  let ak = lid % 8u;
  let r = m0 + ar;
  let a_row0 = r * (p.k >> 2u) + ak;
  let a_row1 = (r + 32u) * (p.k >> 2u) + ak;
  let col = lid / 4u;
  let kw = lid % 4u;
  let w_base = (n0 + col) * (p.k >> 3u) + kw;
  let s_base = (n0 + col) * (p.k >> 5u);
  let at_row = ty << 3u;
  // Prefetch step 0 into buffer 0 before the loop so each iteration runs one barrier.
  stage_a(0u, ar, ak, load_a(r, a_row0, a_row1, 0u));
  let wb0 = w2[w_base];
  var sp_raw = scales_u32[s_base >> 1u];
  let s0 = scale_from_pair(sp_raw, s_base);
  stage_w(0u, kw, col, vec4<f16>(dequant_i8x4(wb0.x, s0)), vec4<f16>(dequant_i8x4(wb0.y, s0)));
  workgroupBarrier();
  var acc: Acc;
  // Peel the final step so the loop skips both next_step guards and the trailing barrier.
  let last_step = total_steps - 1u;
  for (var k_step = 0u; k_step < last_step; k_step++) {
    let cur = (k_step & 1u) << 9u;
    let nxt = cur ^ 512u;
    let next_step = k_step + 1u;
    let nav = load_a(r, a_row0, a_row1, next_step << 3u);
    let nwb = w2[w_base + (next_step << 2u)];
    let s_idx = s_base + next_step;
    if ((s_idx & 1u) == 0u) {
      sp_raw = scales_u32[s_idx >> 1u];
    }
    acc = fma_tile(cur, at_row, tx, acc);
    stage_a(nxt, ar, ak, nav);
    let ns = scale_from_pair(sp_raw, s_idx);
    stage_w(nxt, kw, col, vec4<f16>(dequant_i8x4(nwb.x, ns)), vec4<f16>(dequant_i8x4(nwb.y, ns)));
    workgroupBarrier();
  }
  acc = fma_tile((last_step & 1u) << 9u, at_row, tx, acc);
  if (acc_non_finite(acc)) {
    acc = exact_acc_q8(m0, n0, tx, ty);
  }
  store_tile(m0, n0, tx, ty, acc);
}

// @section gemm_f16_dense
// Shared F16-staged dense (F16/F32) GEMM body parameterized by `load_w_f16` and `load_w_exact`.

fn exact_row(row: u32, n0: u32, tx: u32) -> vec4<f32> {
  if (row >= p.m) {
    return vec4<f32>(0.0);
  }
  let k4 = p.k >> 2u;
  let a_off = row * k4;
  var out = vec4<f32>(0.0);
  for (var ci = 0u; ci < 4u; ci++) {
    let col = n0 + tx + ci * 16u;
    if (col < p.n) {
      let w_off = col * k4;
      var sum = 0.0;
      for (var q = 0u; q < k4; q++) {
        sum += dot(half4(a4[a_off + q]), load_w_exact(w_off + q));
      }
      out[ci] = sum;
    }
  }
  return out;
}

fn exact_acc(m0: u32, n0: u32, tx: u32, ty: u32) -> Acc {
  var acc: Acc;
  acc.c0 = exact_row(m0 + ty, n0, tx);
  acc.c1 = exact_row(m0 + ty + 16u, n0, tx);
  if (ROWS == 64u) {
    acc.c2 = exact_row(m0 + ty + 32u, n0, tx);
    acc.c3 = exact_row(m0 + ty + 48u, n0, tx);
  }
  return acc;
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let total_steps = p.k >> 5u;
  if (total_steps == 0u) {
    return;
  }
  let origin = tile_origin(wg);
  let n0 = origin.x;
  let m0 = origin.y;
  let tx = lid % 16u;
  let ty = lid / 16u;
  let ar = lid / 8u;
  let ak = lid % 8u;
  let r = m0 + ar;
  let a_row0 = r * (p.k >> 2u) + ak;
  let a_row1 = (r + 32u) * (p.k >> 2u) + ak;
  let col = lid / 4u;
  let kw = lid % 4u;
  let w_base = (n0 + col) * (p.k >> 2u) + (kw << 1u);
  let at_row = ty << 3u;
  stage_a(0u, ar, ak, load_a(r, a_row0, a_row1, 0u));
  stage_w(0u, kw, col, load_w_f16(w_base), load_w_f16(w_base + 1u));
  workgroupBarrier();
  var acc: Acc;
  let last_step = total_steps - 1u;
  for (var k_step = 0u; k_step < last_step; k_step++) {
    let cur = (k_step & 1u) << 9u;
    let nxt = cur ^ 512u;
    let a_off = (k_step + 1u) << 3u;
    let nav = load_a(r, a_row0, a_row1, a_off);
    let nw0 = load_w_f16(w_base + a_off);
    let nw1 = load_w_f16(w_base + a_off + 1u);
    acc = fma_tile(cur, at_row, tx, acc);
    stage_a(nxt, ar, ak, nav);
    stage_w(nxt, kw, col, nw0, nw1);
    workgroupBarrier();
  }
  acc = fma_tile((last_step & 1u) << 9u, at_row, tx, acc);
  if (acc_non_finite(acc)) {
    acc = exact_acc(m0, n0, tx, ty);
  }
  store_tile(m0, n0, tx, ty, acc);
}
