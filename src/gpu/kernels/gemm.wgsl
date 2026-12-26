// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

// @section gemm_epilogue
// Shared epilogue for gemm.wgsl, gemm_fast.wgsl, and gemm_f16*.wgsl (expects `p`, `bias`, and `c`).

fn store_one(i: u32, v: f32) {
  switch p.mode {
    case 1u: { c[i] = v / (1.0 + exp(-v)); }
    case 2u: { c[i] = max(v, 0.0); }
    case 3u: { c[i] += p.alpha * v; }
    case 4u: { c[i] = gelu(v); }
    case 5u: { c[i] += gelu(v); }
    // Portable via exp (FXC/DX12 lacks a tanh intrinsic); clamp in tanh_f avoids overflow/NaN.
    case 6u: { c[i] = tanh_f(v); }
    case 7u: { c[i] = swish_r(v); }
    case 8u: { c[i] = swish_l(v); }
    default: { c[i] = v; }
  }
}

fn epilogue(row_offset: u32, n: u32, acc: f32) {
  if (n >= p.n) {
    return;
  }
  let i = row_offset + n;
  store_one(i, acc + bias[n]);
  if (n < p.dual) {
    c[i + p.n] = acc + bias[p.n + n];
  }
}

// @section staging_f16
// F16-packed A and W workgroup staging for gemm.wgsl (12.5 KiB total at 64×128, fitting two
// workgroups per 32 KiB core). Activation overflow (`|a| >= 65520`, ±inf, or NaN) is flagged on
// IEEE-754 bits before `pack2x16float` — never inferred from ±inf/NaN, because drivers like RADV
// truncate `pack2x16float(65536.0)` to finite `65504.0` — and recomputed via `exact_dot` in F32.
// Values in (65504, 65520) round to ±65504 in `to_half` and pack cleanly.

var<workgroup> at16: array<vec2<u32>, AT>;
var<workgroup> wt16: array<vec2<u32>, WT>;
var<workgroup> a_ovf: atomic<u32>;

// Exact for normals already passed through `to_half`, whose low 13 mantissa bits are zero (so
// truncation and round-to-even agree). Subnormals (< 2^-14) rely on hardware f16 denorms; HLSL's
// `f32tof16` flushes them if the driver does not preserve denorms.
fn store_at(i: u32, v: vec4<f32>) {
  at16[i] = pack4(v);
}

fn load_at(i: u32) -> vec4<f32> {
  return unpack4(at16[i]);
}

fn store_wt(i: u32, v: vec4<f32>) {
  wt16[i] = pack4(v);
}

fn load_wt(i: u32) -> vec4<f32> {
  return unpack4(wt16[i]);
}

fn reset_a_ovf(lid: u32) {
  if (lid == 0u) {
    atomicStore(&a_ovf, 0u);
  }
}

fn flag_a_ovf(v: vec4<f32>) -> bool {
  return any((bitcast<vec4<u32>>(v) & vec4(0x7fffffffu)) >= vec4(0x477ff000u));
}

fn resolve_a_ovf(ovf: bool) -> bool {
  if (ovf) {
    atomicStore(&a_ovf, 1u);
  }
  workgroupBarrier();
  return atomicLoad(&a_ovf) != 0u;
}

// @section staging_f32
// Full F32 A and W workgroup staging for gemm.wgsl (preserves exponents past binary16 range).

var<workgroup> at: array<vec4<f32>, AT>;
var<workgroup> wt: array<vec4<f32>, WT>;

fn store_at(i: u32, v: vec4<f32>) {
  at[i] = v;
}

fn load_at(i: u32) -> vec4<f32> {
  return at[i];
}

fn store_wt(i: u32, v: vec4<f32>) {
  wt[i] = v;
}

fn load_wt(i: u32) -> vec4<f32> {
  return wt[i];
}

fn reset_a_ovf(_lid: u32) {}

fn flag_a_ovf(_v: vec4<f32>) -> bool {
  return false;
}

fn resolve_a_ovf(_ovf: bool) -> bool {
  return false;
}

// @section gemm_dot_k
// Shared K-quant integer dot-product helpers for GEMV kernels.

fn dot_k8(c: vec2<u32>, a0: vec4<f32>, a1: vec4<f32>) -> f32 {
  return dot(vec4<f32>(unpack4xU8(c.x)), a0) + dot(vec4<f32>(unpack4xU8(c.y)), a1);
}

fn dot_k16_codes(c: vec4<u32>, a0: vec4<f32>, a1: vec4<f32>, a2: vec4<f32>, a3: vec4<f32>) -> f32 {
  return dot_k8(c.xy, a0, a1) + dot_k8(c.zw, a2, a3);
}

// @section gemm_dot8
// a[8j..8j + 8]·W[row][8j..8j + 8]. Q8_0 scales the int8 sum once per 8 weights, as ggml's
// `mul_mv` does; Q4 and Q5 dequantize each code. W is not rounded.

fn dot8(row: u32, j: u32, a0: vec4<f32>, a1: vec4<f32>) -> f32 {
  let x = row * p.k + 8u * j;
  switch WTYPE {
    case 0u: {
      let w0 = vec4(w[x], w[x + 1u], w[x + 2u], w[x + 3u]);
      let w1 = vec4(w[x + 4u], w[x + 5u], w[x + 6u], w[x + 7u]);
      return dot(bitcast<vec4<f32>>(w0), a0) + dot(bitcast<vec4<f32>>(w1), a1);
    }
    case 1u: {
      let h = x / 2u;
      let w0 = vec4(unpack2x16float(w[h]), unpack2x16float(w[h + 1u]));
      return dot(w0, a0) + dot(vec4(unpack2x16float(w[h + 2u]), unpack2x16float(w[h + 3u])), a1);
    }
    case 2u: {
      let q = x / 4u;
      let d = dot(vec4<f32>(unpack4xI8(w[q])), a0) + dot(vec4<f32>(unpack4xI8(w[q + 1u])), a1);
      return d * scale(x / 32u);
    }
    case 7u: {
      // x is a multiple of 8: one interleaved word holds all eight nibbles.
      let c = q4k_u8x8(w[x >> 3u]);
      let s = q4k_q5k_dm(x);
      let sa = a0 + a1;
      return dot_k8(c, a0, a1) * s.x - (sa.x + sa.y + sa.z + sa.w) * s.y;
    }
    case 8u: {
      // x is a multiple of 8: one interleaved low word and 16 high bits hold the eight codes.
      let block = x >> 8u;
      let local = x & 255u;
      let base_w = block * 48u;
      let qh = w[base_w + 32u + (local >> 4u)] >> ((local & 8u) >> 1u);
      let c = q6k_u8x8(w[base_w + (local >> 3u)], qh);
      let sa = a0 + a1;
      return (dot_k8(c, a0, a1) - 32.0 * (sa.x + sa.y + sa.z + sa.w)) * q6k_scale(x);
    }
    case 9u: {
      // x is a multiple of 8: one interleaved low word and 8 high bits hold the eight codes.
      let block = x >> 8u;
      let local = x & 255u;
      let base_w = block * 40u;
      let qh = w[base_w + 32u + (local >> 5u)] >> ((local >> 2u) & 6u);
      let c = q5k_u8x8(w[base_w + (local >> 3u)], qh);
      let s = q4k_q5k_dm(x);
      let sa = a0 + a1;
      return dot_k8(c, a0, a1) * s.x - (sa.x + sa.y + sa.z + sa.w) * s.y;
    }
    default: {
      return dot(packed_at(row, 8u * j, p.src_k), a0) + dot(packed_at(row, 8u * j + 4u, p.src_k), a1);
    }
  }
}

// @section gemm_w_words
// Shared 4-weight loader and f16-rounding helper for gemm_tile.wgsl and gemm_cpu.wgsl.

// The words of W[n][k..k + 4]; for Q8_0 one, the word of its block's scale and the block's
// parity. Q4 and Q5 return the four dequantized weights as bits. Zeros from row p.n on.
fn w_words(n: u32, k: u32) -> vec4<u32> {
  if (n >= p.n) {
    return vec4(0u);
  }
  let x = n * p.k + k;
  switch WTYPE {
    case 0u: { return vec4(w[x], w[x + 1u], w[x + 2u], w[x + 3u]); }
    case 1u: { return vec4(w[x / 2u], w[x / 2u + 1u], 0u, 0u); }
    case 2u: { return vec4(w[x / 4u], scales[x / 64u], (x / 32u) & 1u, 0u); }
    default: { return bitcast<vec4<u32>>(packed_at(n, k, p.src_k)); }
  }
}

// The 4 weights of `w_words`, rounded. A packed type arrives already dequantized as f32 bits.
fn w_floats(v: vec4<u32>) -> vec4<f32> {
  var x = bitcast<vec4<f32>>(v);
  if WTYPE == 1u {
    x = vec4(unpack2x16float(v.x), unpack2x16float(v.y));
  } else if WTYPE == 2u {
    let s = unpack2x16float(v.y);
    x = vec4<f32>(unpack4xI8(v.x)) * select(s.x, s.y, v.z == 1u);
  }
  return half4(x);
}

// @section gemm_load_w8
// Shared 4- and 8-weight loaders through `w2` (vec2<u32>) for batched `gemv_b8*` kernels.

// Loads 4 weights of row `row` at vec4 index `j` (element offset `4*j`) for F32/F16 via `w2`.
fn load_w4(row: u32, j: u32) -> vec4<f32> {
  let nq = p.k / 4u;
  let idx = row * nq + j;
  switch WTYPE {
    case 0u: {
      let a = w2[2u * idx];
      let b = w2[2u * idx + 1u];
      return bitcast<vec4<f32>>(vec4(a.x, a.y, b.x, b.y));
    }
    default: {
      let h = w2[idx];
      return vec4(unpack2x16float(h.x), unpack2x16float(h.y));
    }
  }
}

struct W8 {
  a: vec4<f32>,
  b: vec4<f32>,
}

fn w2_word(i: u32) -> u32 {
  let v = w2[i >> 1u];
  return select(v.x, v.y, (i & 1u) != 0u);
}

// The eight nibbles of one word in weight order: the low four weights, then the high four.
fn nibbles8(raw: u32) -> W8 {
  let v = vec4<u32>(raw);
  return W8(
    vec4<f32>((v >> vec4(0u, 4u, 8u, 12u)) & vec4(15u)),
    vec4<f32>((v >> vec4(16u, 20u, 24u, 28u)) & vec4(15u)),
  );
}

// The two 20-bit groups that hold the eight 5-bit codes at x (a multiple of 8). They start at bit
// (x % 32) / 4 · 20, at most 8 bits into a word, so one pair of words spans all 40 bits.
fn q5_groups8(x: u32) -> vec2<u32> {
  let q = (x >> 3u) & 3u;
  let i = (x >> 5u) * 6u + q;
  let s = q * 8u;
  let w0 = w2_word(i);
  let w1 = w2_word(i + 1u);
  let lo = (w0 >> s) | (select(0u, w1, s != 0u) << ((32u - s) & 31u));
  let hi = w1 >> s;
  return vec2(lo & 0xFFFFFu, ((lo >> 20u) | (hi << 12u)) & 0xFFFFFu);
}

// Loads 8 contiguous weights of `row` at 8-weight index `j` through `w2` (no `w` alias).
fn load_w8(row: u32, j: u32) -> W8 {
  let x = row * p.k + 8u * j;
  switch WTYPE {
    case 0u, 1u: {
      let aj = 2u * j;
      return W8(load_w4(row, aj), load_w4(row, aj + 1u));
    }
    case 3u: {
      let g = q5_groups8(x);
      let s = scale(x >> 5u);
      return W8((codes4(g.x) - 16.0) * s, (codes4(g.y) - 16.0) * s);
    }
    case 4u: {
      let c = nibbles8(w2_word(x >> 3u));
      let s = scale(x >> 5u);
      return W8((c.a - 8.0) * s, (c.b - 8.0) * s);
    }
    case 5u: {
      let c = nibbles8(w2_word(x >> 3u));
      let s = dm(x >> 5u);
      return W8(c.a * s.x + s.y, c.b * s.x + s.y);
    }
    case 6u: {
      let g = q5_groups8(x);
      let s = dm(x >> 5u);
      return W8(codes4(g.x) * s.x + s.y, codes4(g.y) * s.x + s.y);
    }
    case 7u: {
      let c = q4k_u8x8(w2_word(x >> 3u));
      let s = q4k_q5k_dm(x);
      return W8(vec4<f32>(unpack4xU8(c.x)) * s.x - s.y, vec4<f32>(unpack4xU8(c.y)) * s.x - s.y);
    }
    case 8u: {
      let block = x >> 8u;
      let local = x & 255u;
      let base_w = block * 48u;
      let qh = w2_word(base_w + 32u + (local >> 4u)) >> ((local & 8u) >> 1u);
      let c = q6k_u8x8(w2_word(base_w + (local >> 3u)), qh);
      let s = q6k_scale(x);
      return W8((vec4<f32>(unpack4xU8(c.x)) - 32.0) * s, (vec4<f32>(unpack4xU8(c.y)) - 32.0) * s);
    }
    case 9u: {
      let block = x >> 8u;
      let local = x & 255u;
      let base_w = block * 40u;
      let qh = w2_word(base_w + 32u + (local >> 5u)) >> ((local >> 2u) & 6u);
      let c = q5k_u8x8(w2_word(base_w + (local >> 3u)), qh);
      let s = q4k_q5k_dm(x);
      return W8(vec4<f32>(unpack4xU8(c.x)) * s.x - s.y, vec4<f32>(unpack4xU8(c.y)) * s.x - s.y);
    }
    default: {
      let wp = w2[x >> 3u];
      let s = scale(x >> 5u);
      return W8(vec4<f32>(unpack4xI8(wp.x)) * s, vec4<f32>(unpack4xI8(wp.y)) * s);
    }
  }
}

// Loads 8 weights with a Q8_0 fast path using precomputed `row_w2 = row * (k / 8)`.
fn load_w8_fast(row: u32, row_w2: u32, j: u32) -> W8 {
  if (WTYPE == 2u) {
    let i = row_w2 + j;
    let sc = scale(i >> 2u);
    let wp = w2[i];
    return W8(vec4<f32>(unpack4xI8(wp.x)) * sc, vec4<f32>(unpack4xI8(wp.y)) * sc);
  }
  return load_w8(row, j);
}

// @section gemm_group_sum
// Portable per-32-lane-group sum reduction (matches emit_group_sum(PerGroup, Portable)).

fn group_sum(s: f32, lid: u32) -> f32 {
  let lane = lid % 32u;
  red[lid] = s;
  workgroupBarrier();
  for (var h = 16u; h > 0u; h >>= 1u) {
    if (lane < h) { red[lid] += red[lid + h]; }
    workgroupBarrier();
  }
  let r = red[lid - lane];
  workgroupBarrier();
  return r;
}

// @section gemm_group_sum_sg
// Zero-LDS subgroup per-32-lane-group sum reduction (callers require min_subgroup >= 32).

fn group_sum(s: f32, lid: u32) -> f32 {
  var t = s + subgroupShuffleXor(s, 16u);
  t += subgroupShuffleXor(t, 8u);
  t += subgroupShuffleXor(t, 4u);
  t += subgroupShuffleXor(t, 2u);
  return t + subgroupShuffleXor(t, 1u);
}

// @section gemm_sum64
// Portable 64-thread sum reduction (matches emit_reduce("sum64", 64, "red", Sum, Portable)).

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

// @section gemm_sum64_sg
// Subgroup 64-thread sum reduction with a 32 B LDS fallback for subgroups < 64 lanes.

fn sum64(v: f32, lid: u32) -> f32 {
  let width = subgroupAdd(1u);
  let r = subgroupAdd(v);
  if (width >= 64u) {
    return r;
  }
  let count = 64u / width;
  if (lid % width == 0u) { red8[lid / width] = r; }
  workgroupBarrier();
  var t = 0.0;
  for (var i = 0u; i < count; i++) { t += red8[i]; }
  workgroupBarrier();
  return t;
}

// @section gemm_tile
// Linear layer c = epilogue(a·Wᵀ + bias): `a` is row-major [m][k] F32, W is [n][k] in its GGUF
// type. A workgroup computes a ROWS×COLS tile of c. K advances 32 per step (one block of 32). W
// has a multiple of 64 rows and k is a multiple of 32. A Q4 or Q5 conv whose stored row is
// shorter sets `src_k`; columns from there to `k` are zero. c's rows are n + dual
// wide, and outputs from n on (W's zero rows) are not written. W and `a` are rounded to f16, as
// ggml-metal's `kernel_mul_mm` (`ggml/src/ggml-metal/kernels/mul_mm.metal`) does.

// Rows of the GEMM's tile: 64, or 32 (more workgroups).
override ROWS: u32 = 64u;
// Columns of the tile: 128, or 64. Q4_K uses 64 so one workgroup holds fewer weight quads.
override COLS: u32 = 128u;
// ROWS * 9 activation k-quads (stride 9 avoids bank conflicts).
override AT: u32 = 576u;
// 32 k-steps by COLS/4 column quads.
override WT: u32 = 1024u;

// Recomputes one output element directly in F32 with exponent-preserving `half4`/`w_floats`
// rounding when `staging_f16.wgsl` flags an activation past binary16 range.
fn exact_dot(m: u32, n: u32) -> f32 {
  var acc = 0.0;
  for (var k = 0u; k < p.k; k += 4u) {
    acc += dot(half4(a4[(m * p.k + k) / 4u]), w_floats(w_words(n, k)));
  }
  return acc;
}

fn epilogue_checked(m: u32, n: u32, acc: f32, use_exact: bool) {
  var v = acc;
  if (n < p.n && use_exact) {
    v = exact_dot(m, n);
  }
  epilogue(m * (p.n + p.dual), n, v);
}

fn store(m: u32, n0: u32, acc: vec4<f32>, use_exact: bool) {
  if (m < p.m) {
    epilogue_checked(m, n0, acc.x, use_exact);
    epilogue_checked(m, n0 + 1u, acc.y, use_exact);
    epilogue_checked(m, n0 + 2u, acc.z, use_exact);
    epilogue_checked(m, n0 + 3u, acc.w, use_exact);
  }
}

// What a thread stages per K step: a quads of rows r and r + 32, and W words of 4 rows.
struct Fetch {
  a0: vec4<f32>,
  a1: vec4<f32>,
  w0: vec4<u32>,
  w1: vec4<u32>,
  w2: vec4<u32>,
  w3: vec4<u32>,
}

// Thread lid's share of the K step from k0: a rows m0 + lid / 8 (and + 32) at quad lid % 8, W rows
// from n0 + 4·(lid / 8) at the quad lid % 8.
fn fetch(m0: u32, n0: u32, k0: u32, lid: u32) -> Fetch {
  var f: Fetch;
  let r = m0 + lid / 8u;
  let k = k0 + 4u * (lid % 8u);
  if (r < p.m) {
    f.a0 = half4(a4[(r * p.k + k) / 4u]);
  }
  if (ROWS == 64u && r + 32u < p.m) {
    f.a1 = half4(a4[((r + 32u) * p.k + k) / 4u]);
  }
  // Column quad lid/8. A 64-column tile has 16 quads; the other threads only load a.
  if (lid / 8u < COLS / 4u) {
    let n = n0 + 4u * (lid / 8u);
    f.w0 = w_words(n, k);
    f.w1 = w_words(n + 1u, k);
    f.w2 = w_words(n + 2u, k);
    f.w3 = w_words(n + 3u, k);
  }
  return f;
}

// A workgroup computes a ROWS×COLS tile of c: thread (tx, ty) = (lid % 16, lid / 16) rows ty + 16i
// and columns 4tx.., four of them, and for COLS == 128 also 64 + 4tx.., summed over k in order.
// The next K step's loads are issued before this one's products, which hides their latency on GPUs
// with few workgroups.
@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let n0 = wg.x * COLS;
  let m0 = wg.y * ROWS;
  let tx = lid % 16u;
  let ty = lid / 16u;
  var c00: vec4<f32>;
  var c01: vec4<f32>;
  var c10: vec4<f32>;
  var c11: vec4<f32>;
  var c20: vec4<f32>;
  var c21: vec4<f32>;
  var c30: vec4<f32>;
  var c31: vec4<f32>;
  let r = lid / 8u;
  let kq = 4u * (lid % 8u);
  reset_a_ovf(lid);
  var a_ovf_local = false;
  var f = fetch(m0, n0, 0u, lid);
  let stride = COLS / 4u;
  for (var k0 = 0u; k0 < p.k; k0 += 32u) {
    a_ovf_local = a_ovf_local || flag_a_ovf(f.a0);
    store_at(r * 9u + kq / 4u, f.a0);
    if (ROWS == 64u) {
      a_ovf_local = a_ovf_local || flag_a_ovf(f.a1);
      store_at((r + 32u) * 9u + kq / 4u, f.a1);
    }
    // W transposed to [k][column quad].
    if (r < stride) {
      let x0 = w_floats(f.w0);
      let x1 = w_floats(f.w1);
      let x2 = w_floats(f.w2);
      let x3 = w_floats(f.w3);
      store_wt(kq * stride + r, vec4(x0.x, x1.x, x2.x, x3.x));
      store_wt((kq + 1u) * stride + r, vec4(x0.y, x1.y, x2.y, x3.y));
      store_wt((kq + 2u) * stride + r, vec4(x0.z, x1.z, x2.z, x3.z));
      store_wt((kq + 3u) * stride + r, vec4(x0.w, x1.w, x2.w, x3.w));
    }
    if (k0 + 32u < p.k) {
      f = fetch(m0, n0, k0 + 32u, lid);
    }
    workgroupBarrier();
    for (var kq = 0u; kq < 8u; kq++) {
      let a0 = load_at(ty * 9u + kq);
      let a1 = load_at((ty + 16u) * 9u + kq);
      var a2: vec4<f32>;
      var a3: vec4<f32>;
      if (ROWS == 64u) {
        a2 = load_at((ty + 32u) * 9u + kq);
        a3 = load_at((ty + 48u) * 9u + kq);
      }
      let bbase = (4u * kq) * stride + tx;
      let b0_0 = load_wt(bbase);
      let b0_1 = load_wt(bbase + stride);
      let b0_2 = load_wt(bbase + 2u * stride);
      let b0_3 = load_wt(bbase + 3u * stride);
      c00 += a0.x * b0_0 + a0.y * b0_1 + a0.z * b0_2 + a0.w * b0_3;
      c10 += a1.x * b0_0 + a1.y * b0_1 + a1.z * b0_2 + a1.w * b0_3;
      if (ROWS == 64u) {
        c20 += a2.x * b0_0 + a2.y * b0_1 + a2.z * b0_2 + a2.w * b0_3;
        c30 += a3.x * b0_0 + a3.y * b0_1 + a3.z * b0_2 + a3.w * b0_3;
      }
      if (COLS == 128u) {
        let b1_0 = load_wt(bbase + 16u);
        let b1_1 = load_wt(bbase + stride + 16u);
        let b1_2 = load_wt(bbase + 2u * stride + 16u);
        let b1_3 = load_wt(bbase + 3u * stride + 16u);
        c01 += a0.x * b1_0 + a0.y * b1_1 + a0.z * b1_2 + a0.w * b1_3;
        c11 += a1.x * b1_0 + a1.y * b1_1 + a1.z * b1_2 + a1.w * b1_3;
        if (ROWS == 64u) {
          c21 += a2.x * b1_0 + a2.y * b1_1 + a2.z * b1_2 + a2.w * b1_3;
          c31 += a3.x * b1_0 + a3.y * b1_1 + a3.z * b1_2 + a3.w * b1_3;
        }
      }
    }
    if (k0 + 32u < p.k) {
      workgroupBarrier();
    }
  }
  let use_exact = resolve_a_ovf(a_ovf_local);
  let n = n0 + 4u * tx;
  store(m0 + ty, n, c00, use_exact);
  store(m0 + ty + 16u, n, c10, use_exact);
  if (COLS == 128u) {
    store(m0 + ty, n + 64u, c01, use_exact);
    store(m0 + ty + 16u, n + 64u, c11, use_exact);
  }
  if (ROWS == 64u) {
    store(m0 + ty + 32u, n, c20, use_exact);
    store(m0 + ty + 48u, n, c30, use_exact);
    if (COLS == 128u) {
      store(m0 + ty + 32u, n + 64u, c21, use_exact);
      store(m0 + ty + 48u, n + 64u, c31, use_exact);
    }
  }
}

// @section gemm_cpu
// CPU-adapter 64×64 GEMM (used on WARP/llvmpipe instead of the 128-wide tiles). A workgroup
// computes a 64×64 tile of c, each thread 4×4 outputs strided by 16, summed over k in order.

// [64][32] tiles of a and W; the padded row stride avoids shared-memory bank conflicts.
const S: u32 = 33u;
var<workgroup> at64: array<f32, 2112>;
var<workgroup> wt64: array<f32, 2112>;

fn store16(m: u32, n0: u32, acc: vec4<f32>) {
  if (m < p.m) {
    let row_offset = m * (p.n + p.dual);
    epilogue(row_offset, n0, acc.x);
    epilogue(row_offset, n0 + 16u, acc.y);
    epilogue(row_offset, n0 + 32u, acc.z);
    epilogue(row_offset, n0 + 48u, acc.w);
  }
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let n0 = wg.x * 64u;
  let m0 = wg.y * 64u;
  let tx = lid % 16u;
  let ty = lid / 16u;
  var acc0: vec4<f32>;
  var acc1: vec4<f32>;
  var acc2: vec4<f32>;
  var acc3: vec4<f32>;
  for (var k0 = 0u; k0 < p.k; k0 += 32u) {
    for (var i = 0u; i < 8u; i++) {
      let e = lid + i * 256u;
      let r = e / 32u;
      var v = 0.0;
      if (m0 + r < p.m) {
        v = a[(m0 + r) * p.k + k0 + e % 32u];
      }
      at64[r * S + e % 32u] = to_half(v);
    }
    // Each thread loads 8 weights: element e of the tile is W[n0 + e / 32][k0 + e % 32].
    for (var i = 0u; i < 2u; i++) {
      let e = (lid + i * 256u) * 4u;
      let row = n0 + e / 32u;
      let col = k0 + e % 32u;
      let v = w_floats(w_words(row, col));
      let o = e / 32u * S + e % 32u;
      wt64[o] = v.x;
      wt64[o + 1u] = v.y;
      wt64[o + 2u] = v.z;
      wt64[o + 3u] = v.w;
    }
    workgroupBarrier();
    for (var kk = 0u; kk < 32u; kk++) {
      let b = vec4(wt64[tx * S + kk], wt64[(tx + 16u) * S + kk], wt64[(tx + 32u) * S + kk], wt64[(tx + 48u) * S + kk]);
      acc0 += at64[ty * S + kk] * b;
      acc1 += at64[(ty + 16u) * S + kk] * b;
      acc2 += at64[(ty + 32u) * S + kk] * b;
      acc3 += at64[(ty + 48u) * S + kk] * b;
    }
    workgroupBarrier();
  }
  store16(m0 + ty, n0 + tx, acc0);
  store16(m0 + ty + 16u, n0 + tx, acc1);
  store16(m0 + ty + 32u, n0 + tx, acc2);
  store16(m0 + ty + 48u, n0 + tx, acc3);
}

// @section embed
// Row r of c from float n on = W[ids[m + r]] + a[offset..] + bias for k values: a row of an
// embedding table in its GGUF type, plus a position's row. Grid: (k / 256, rows).

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= p.k) {
    return;
  }
  let src = src_stride();
  let x = ids[p.m + id.y] * src + i;
  var v: f32;
  if (p.src_k != 0u && i >= p.src_k) {
    v = 0.0;
  } else {
    switch WTYPE {
      case 0u: { v = bitcast<f32>(w[x]); }
      case 1u: { v = unpack2x16float(w[x / 2u])[x % 2u]; }
      case 2u: { v = f32(unpack4xI8(w[x / 4u])[x % 4u]) * scale(x / 32u); }
      default: { v = lane(packed_at(0u, x & ~3u, 0u), x); }
    }
  }
  c[p.n + id.y * p.k + i] = v + a[p.offset + i] + bias[i];
}
