// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

// @section flash_coop8
// Portable attention without relative positions as a flash kernel on 8x8 F32 cooperative matrices,
// heads of head_dim 32..64 (a multiple of 4: a last fragment of 4 columns takes q from a
// zero-padded copy, reads 4 floats past each v row and writes only its first 4 output columns) or a
// multiple of 32. Each 32-lane subgroup owns 16 queries of one head and walks the keys in blocks
// of 32 on its own, loading q, k and v fragments straight from memory; its output stays in
// registers, so it sums 64 of the head's v columns, those from 64*wg.z on, and heads over 64
// columns score each key once per block of 64. The softmax runs against a reference maximum per
// row that moves (rescaling the output) only when a score passes it by more than 8, so a
// probability stays below e^8. Rows of qk and v past t up to the next multiple of 32 are read (and
// masked), so must be finite: the arenas keep them so. A dispatch with t == 0 is a probe: it writes
// the subgroup size and count to the first two floats of o.

// Per subgroup the scores, then probabilities, [16 queries][32 keys].
var<workgroup> sc: array<f32, 2048>;
// Per subgroup an 8x8 fragment, then per query the output's factor and the probabilities' sum.
var<workgroup> xs: array<f32, 384>;
// Per subgroup the q columns of a last partial fragment, zero-padded: [16 queries][8].
var<workgroup> qt: array<f32, 512>;

// Rows r..r + 8 of a subgroup's output fragment `f`, each times its factor.
fn rescale(f: CM, x: u32, sl: u32, r: u32) -> CM {
  coopStoreT(f, &xs[x], 8u);
  subgroupBarrier();
  for (var e = sl; e < 64u; e += 32u) {
    xs[x + e] *= xs[x + 64u + r + e / 8u];
  }
  subgroupBarrier();
  return coopLoadT<CM>(&xs[x], 8u);
}

// Writes rows r..r + 8 of a subgroup's output fragment `f` (head columns c..) over the sums to
// o[at..], rows below t and columns below head_dim.
fn finish(f: CM, x: u32, sl: u32, r: u32, at: u32, q0: u32, c: u32) {
  coopStoreT(f, &xs[x], 8u);
  subgroupBarrier();
  for (var e = sl; e < 64u; e += 32u) {
    if (q0 + r + e / 8u < p.t && c + e % 8u < p.head_dim) {
      o[at + (r + e / 8u) * p.ch + e % 8u] = xs[x + e] / xs[x + 80u + r + e / 8u];
    }
  }
  subgroupBarrier();
}

// `f` + the probabilities of 32 keys times their v rows from v[at..].
fn pv(f: CM, p0: AM, p1: AM, p2: AM, p3: AM, at: u32) -> CM {
  let vs = p.v_stride;
  let f1 = coopMultiplyAdd(p0, coopLoadT<BM>(&v[at], vs), f);
  let f2 = coopMultiplyAdd(p1, coopLoadT<BM>(&v[at + 8u * vs], vs), f1);
  let f3 = coopMultiplyAdd(p2, coopLoadT<BM>(&v[at + 16u * vs], vs), f2);
  return coopMultiplyAdd(p3, coopLoadT<BM>(&v[at + 24u * vs], vs), f3);
}

// Scores at sc[b + c] for the columns c of `i`, those from `lim` on masked.
fn load4(b: u32, i: vec4<u32>, lim: u32) -> vec4<f32> {
  let s = vec4(sc[b + i.x], sc[b + i.y], sc[b + i.z], sc[b + i.w]);
  return select(vec4(-3.0e38), s, i < vec4(lim));
}

fn store4(b: u32, i: vec4<u32>, e: vec4<f32>) {
  sc[b + i.x] = e.x;
  sc[b + i.y] = e.y;
  sc[b + i.z] = e.z;
  sc[b + i.w] = e.w;
}

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(subgroup_id) sg: u32,
  @builtin(subgroup_invocation_id) sl: u32,
  @builtin(subgroup_size) width: u32,
  @builtin(num_subgroups) count: u32,
) {
  if (p.t == 0u) {
    if (sg == 0u && sl == 0u) {
      o[0] = f32(width);
      o[1] = f32(count);
    }
    return;
  }
  let hd = p.head_dim;
  let qs = p.stride;
  let q0 = (wg.x * 4u + sg) * 16u;
  let qa = q0 * qs + wg.y * hd;
  let sb = sg * 512u;
  let x = sg * 96u;
  // The block's first v column and its width, 32 or more.
  let c0 = wg.z * 64u;
  let w = min(hd - c0, 64u);
  // A lane takes half h of row r, its keys in the order i = (n + r) % 16 for n = 0..16: no two
  // lanes on one bank.
  let r = sl % 16u;
  let h = sl / 16u * 16u;
  let row = sb + r * 32u + h;
  let i0 = (vec4(0u, 1u, 2u, 3u) + r) % 16u;
  let i1 = (i0 + 4u) % 16u;
  let i2 = (i0 + 8u) % 16u;
  let i3 = (i0 + 12u) % 16u;
  var o00: CM;
  var o01: CM;
  var o02: CM;
  var o03: CM;
  var o04: CM;
  var o05: CM;
  var o06: CM;
  var o07: CM;
  var o10: CM;
  var o11: CM;
  var o12: CM;
  var o13: CM;
  var o14: CM;
  var o15: CM;
  var o16: CM;
  var o17: CM;
  let tail = hd & ~7u;
  if (tail < hd) {
    for (var e = sl; e < 128u; e += 32u) {
      var y = 0.0;
      if (e % 8u < hd - tail) {
        y = qk[qa + e / 8u * qs + tail + e % 8u];
      }
      qt[sg * 128u + e] = y;
    }
    subgroupBarrier();
  }
  var m = -3.0e38;
  var l = 0.0;
  for (var j0 = 0u; j0 < p.t; j0 += 32u) {
    // S^T = K*Q^T: k rows load as they are, only q transposed.
    var s00: CM;
    var s01: CM;
    var s10: CM;
    var s11: CM;
    var s20: CM;
    var s21: CM;
    var s30: CM;
    var s31: CM;
    let kb = j0 * qs + p.ch + wg.y * hd;
    for (var d = 0u; d < tail; d += 8u) {
      let b0 = coopLoad<BM>(&qk[qa + d], qs);
      let b1 = coopLoad<BM>(&qk[qa + 8u * qs + d], qs);
      let k0 = coopLoadT<AM>(&qk[kb + d], qs);
      let k1 = coopLoadT<AM>(&qk[kb + 8u * qs + d], qs);
      let k2 = coopLoadT<AM>(&qk[kb + 16u * qs + d], qs);
      let k3 = coopLoadT<AM>(&qk[kb + 24u * qs + d], qs);
      s00 = coopMultiplyAdd(k0, b0, s00);
      s01 = coopMultiplyAdd(k0, b1, s01);
      s10 = coopMultiplyAdd(k1, b0, s10);
      s11 = coopMultiplyAdd(k1, b1, s11);
      s20 = coopMultiplyAdd(k2, b0, s20);
      s21 = coopMultiplyAdd(k2, b1, s21);
      s30 = coopMultiplyAdd(k3, b0, s30);
      s31 = coopMultiplyAdd(k3, b1, s31);
    }
    if (tail < hd) {
      let b0 = coopLoad<BM>(&qt[sg * 128u], 8u);
      let b1 = coopLoad<BM>(&qt[sg * 128u + 64u], 8u);
      let k0 = coopLoadT<AM>(&qk[kb + tail], qs);
      let k1 = coopLoadT<AM>(&qk[kb + 8u * qs + tail], qs);
      let k2 = coopLoadT<AM>(&qk[kb + 16u * qs + tail], qs);
      let k3 = coopLoadT<AM>(&qk[kb + 24u * qs + tail], qs);
      s00 = coopMultiplyAdd(k0, b0, s00);
      s01 = coopMultiplyAdd(k0, b1, s01);
      s10 = coopMultiplyAdd(k1, b0, s10);
      s11 = coopMultiplyAdd(k1, b1, s11);
      s20 = coopMultiplyAdd(k2, b0, s20);
      s21 = coopMultiplyAdd(k2, b1, s21);
      s30 = coopMultiplyAdd(k3, b0, s30);
      s31 = coopMultiplyAdd(k3, b1, s31);
    }
    // Column-major stores of S^T give S [query][key].
    coopStore(s00, &sc[sb], 32u);
    coopStore(s01, &sc[sb + 256u], 32u);
    coopStore(s10, &sc[sb + 8u], 32u);
    coopStore(s11, &sc[sb + 264u], 32u);
    coopStore(s20, &sc[sb + 16u], 32u);
    coopStore(s21, &sc[sb + 272u], 32u);
    coopStore(s30, &sc[sb + 24u], 32u);
    coopStore(s31, &sc[sb + 280u], 32u);
    subgroupBarrier();
    let lim = u32(max(i32(p.t) - i32(j0 + h), 0));
    let x0 = load4(row, i0, lim);
    let x1 = load4(row, i1, lim);
    let x2 = load4(row, i2, lim);
    let x3 = load4(row, i3, lim);
    let mx = max(max(x0, x1), max(x2, x3));
    let top = max(max(mx.x, mx.y), max(mx.z, mx.w));
    let bm = max(top, subgroupShuffleXor(top, 16u)) * p.scale;
    var alpha = 1.0;
    if (bm > m + 8.0) {
      alpha = exp(m - bm);
      m = bm;
    }
    let e0 = exp(x0 * p.scale - m);
    let e1 = exp(x1 * p.scale - m);
    let e2 = exp(x2 * p.scale - m);
    let e3 = exp(x3 * p.scale - m);
    store4(row, i0, e0);
    store4(row, i1, e1);
    store4(row, i2, e2);
    store4(row, i3, e3);
    let es = e0 + e1 + e2 + e3;
    let sum = es.x + es.y + es.z + es.w;
    l = l * alpha + subgroupShuffleXor(sum, 16u) + sum;
    if (sl < 16u) {
      xs[x + 64u + sl] = alpha;
      xs[x + 80u + sl] = l;
    }
    subgroupBarrier();
    if (subgroupAny(alpha != 1.0)) {
      o00 = rescale(o00, x, sl, 0u);
      o01 = rescale(o01, x, sl, 0u);
      o02 = rescale(o02, x, sl, 0u);
      o03 = rescale(o03, x, sl, 0u);
      o04 = rescale(o04, x, sl, 0u);
      o05 = rescale(o05, x, sl, 0u);
      o06 = rescale(o06, x, sl, 0u);
      o07 = rescale(o07, x, sl, 0u);
      o10 = rescale(o10, x, sl, 8u);
      o11 = rescale(o11, x, sl, 8u);
      o12 = rescale(o12, x, sl, 8u);
      o13 = rescale(o13, x, sl, 8u);
      o14 = rescale(o14, x, sl, 8u);
      o15 = rescale(o15, x, sl, 8u);
      o16 = rescale(o16, x, sl, 8u);
      o17 = rescale(o17, x, sl, 8u);
    }
    let pa0 = coopLoadT<AM>(&sc[sb], 32u);
    let pa1 = coopLoadT<AM>(&sc[sb + 8u], 32u);
    let pa2 = coopLoadT<AM>(&sc[sb + 16u], 32u);
    let pa3 = coopLoadT<AM>(&sc[sb + 24u], 32u);
    let pb0 = coopLoadT<AM>(&sc[sb + 256u], 32u);
    let pb1 = coopLoadT<AM>(&sc[sb + 264u], 32u);
    let pb2 = coopLoadT<AM>(&sc[sb + 272u], 32u);
    let pb3 = coopLoadT<AM>(&sc[sb + 280u], 32u);
    let vb = j0 * p.v_stride + p.v_offset + wg.y * hd + c0;
    o00 = pv(o00, pa0, pa1, pa2, pa3, vb);
    o10 = pv(o10, pb0, pb1, pb2, pb3, vb);
    o01 = pv(o01, pa0, pa1, pa2, pa3, vb + 8u);
    o11 = pv(o11, pb0, pb1, pb2, pb3, vb + 8u);
    o02 = pv(o02, pa0, pa1, pa2, pa3, vb + 16u);
    o12 = pv(o12, pb0, pb1, pb2, pb3, vb + 16u);
    o03 = pv(o03, pa0, pa1, pa2, pa3, vb + 24u);
    o13 = pv(o13, pb0, pb1, pb2, pb3, vb + 24u);
    if (w > 32u) {
      o04 = pv(o04, pa0, pa1, pa2, pa3, vb + 32u);
      o14 = pv(o14, pb0, pb1, pb2, pb3, vb + 32u);
    }
    if (w > 40u) {
      o05 = pv(o05, pa0, pa1, pa2, pa3, vb + 40u);
      o15 = pv(o15, pb0, pb1, pb2, pb3, vb + 40u);
    }
    if (w > 48u) {
      o06 = pv(o06, pa0, pa1, pa2, pa3, vb + 48u);
      o16 = pv(o16, pb0, pb1, pb2, pb3, vb + 48u);
    }
    if (w > 56u) {
      o07 = pv(o07, pa0, pa1, pa2, pa3, vb + 56u);
      o17 = pv(o17, pb0, pb1, pb2, pb3, vb + 56u);
    }
    subgroupBarrier();
  }
  let ob = q0 * p.ch + wg.y * hd + c0;
  finish(o00, x, sl, 0u, ob, q0, c0);
  finish(o01, x, sl, 0u, ob + 8u, q0, c0 + 8u);
  finish(o02, x, sl, 0u, ob + 16u, q0, c0 + 16u);
  finish(o03, x, sl, 0u, ob + 24u, q0, c0 + 24u);
  finish(o10, x, sl, 8u, ob, q0, c0);
  finish(o11, x, sl, 8u, ob + 8u, q0, c0 + 8u);
  finish(o12, x, sl, 8u, ob + 16u, q0, c0 + 16u);
  finish(o13, x, sl, 8u, ob + 24u, q0, c0 + 24u);
  if (w > 32u) {
    finish(o04, x, sl, 0u, ob + 32u, q0, c0 + 32u);
    finish(o14, x, sl, 8u, ob + 32u, q0, c0 + 32u);
  }
  if (w > 40u) {
    finish(o05, x, sl, 0u, ob + 40u, q0, c0 + 40u);
    finish(o15, x, sl, 8u, ob + 40u, q0, c0 + 40u);
  }
  if (w > 48u) {
    finish(o06, x, sl, 0u, ob + 48u, q0, c0 + 48u);
    finish(o16, x, sl, 8u, ob + 48u, q0, c0 + 48u);
  }
  if (w > 56u) {
    finish(o07, x, sl, 0u, ob + 56u, q0, c0 + 56u);
    finish(o17, x, sl, 8u, ob + 56u, q0, c0 + 56u);
  }
}

// @section flash_f16
// Flash attention without relative positions on 16x16 cooperative matrices with f16 operands and
// F32 accumulators, heads of head_dim <= 64, a multiple of 4, adapted from ggml's
// `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_cm1.comp`. A workgroup of four subgroups takes
// 64 queries of one head. Per block of 32 keys it stages k and transposed v as f16 in shared
// memory; each subgroup scores its 16 queries (q fragments in registers), runs their softmax and
// adds the probabilities (rounded to f16) times v onto its output fragments, also in registers,
// rescaled through shared memory when a row's maximum grows. (Letting the maximum lag by up to 8,
// as flash_coop8.wgsl does, kept the speed but moved a GigaAM e2e-ctc token by a frame.) A
// dispatch with t == 0 is a probe: it writes the subgroup size and count to the first two floats of
// o.

alias AM = coop_mat16x16<f16, A>;
alias BM = coop_mat16x16<f16, B>;
alias CM = coop_mat16x16<f32, C>;

// Row strides of k/q (`KS`), transposed v/p (`KV`), and f32 scores (`SS`), padded against bank
// conflicts. 68 and 36 halfs (34 and 18 dwords) avoid 16-row LDS bank conflicts while keeping
// 8-byte alignment.
const KS: u32 = 68u;
const KV: u32 = 36u;
const SS: u32 = 36u;
// Four subgroups per workgroup: 128 threads at Wave32 (2 lanes/row, 16 keys), 256 at Wave64 (4
// lanes/row, 8 keys). `WG` is generated by `Def::wgsl` (128 at Wave32, 256 at Wave64).
const WIDTH: u32 = WG / 4u;
const KEYS: u32 = 512u / WIDTH;

// k (first the workgroup's q in 0..4352) as f16 [32][KS] at 0 (reused per iteration for p [4][16][KV]),
// and transposed v [64][KV] at VT so P*V loads columns contiguously with coopLoad<BM>.
const VT: u32 = 64u * KV;
var<workgroup> kv: array<f16, max(64u * KS, 2u * VT)>;
// Per subgroup the scores [16][SS], then an output fragment while it is rescaled or written.
var<workgroup> sc: array<f32, 64u * SS>;
// Per subgroup and row the output's factor, then the probabilities' sum.
var<workgroup> rows: array<f32, 128>;

fn put_k(i: u32, x: vec4<f32>) {
  kv[i] = f16(x.x);
  kv[i + 1u] = f16(x.y);
  kv[i + 2u] = f16(x.z);
  kv[i + 3u] = f16(x.w);
}

fn put_v(i: u32, x: vec4<f32>) {
  kv[VT + i] = f16(x.x);
  kv[VT + i + KV] = f16(x.y);
  kv[VT + i + 2u * KV] = f16(x.z);
  kv[VT + i + 3u * KV] = f16(x.w);
}

// `f` + the probabilities of 32 keys times columns c..c + 16 of v.
fn pv(f: CM, p0: AM, p1: AM, c: u32) -> CM {
  let v0 = VT + c * KV;
  let f1 = coopMultiplyAdd(p0, coopLoad<BM>(&kv[v0], KV), f);
  return coopMultiplyAdd(p1, coopLoad<BM>(&kv[v0 + 16u], KV), f1);
}

// `f` with each row times its factor in `rows`, through the subgroup's scores at `at`.
fn rescale(f: CM, at: u32, x: u32, sl: u32) -> CM {
  coopStoreT(f, &sc[at], 16u);
  subgroupBarrier();
  for (var e = sl; e < 256u; e += WIDTH) {
    sc[at + e] *= rows[x + e / 16u];
  }
  subgroupBarrier();
  return coopLoadT<CM>(&sc[at], 16u);
}

// Writes columns c..c + 16 of the output fragment `f` over the sums, rows below t.
fn finish(f: CM, at: u32, x: u32, sl: u32, q0: u32, head: u32, c: u32) {
  coopStoreT(f, &sc[at], 16u);
  subgroupBarrier();
  for (var e = sl; e < 256u; e += WIDTH) {
    let r = e / 16u;
    if (q0 + r < p.t && c + e % 16u < p.head_dim) {
      o[(q0 + r) * p.ch + head + c + e % 16u] = sc[at + e] / rows[x + 16u + r];
    }
  }
  subgroupBarrier();
}

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
  @builtin(subgroup_id) sg: u32,
  @builtin(subgroup_invocation_id) sl: u32,
  @builtin(subgroup_size) width: u32,
  @builtin(num_subgroups) count: u32,
) {
  if (p.t == 0u) {
    if (lid == 0u) {
      o[0] = f32(width);
      o[1] = f32(count);
    }
    return;
  }
  let hd = p.head_dim;
  let h4 = hd / 4u;
  let head = wg.y * hd;
  // Element e of a 64-row tile: row e / 16, column quad e % 16.
  for (var e = lid; e < 1024u; e += WG) {
    let r = wg.x * 64u + e / 16u;
    var x = vec4(0.0);
    if (r < p.t && e % 16u < h4) {
      x = qk[(r * p.stride + head) / 4u + e % 16u];
    }
    put_k(e / 16u * KS + e % 16u * 4u, x);
  }
  workgroupBarrier();
  let qa = sg * 16u * KS;
  let qf0 = coopLoadT<AM>(&kv[qa], KS);
  let qf1 = coopLoadT<AM>(&kv[qa + 16u], KS);
  let qf2 = coopLoadT<AM>(&kv[qa + 32u], KS);
  let qf3 = coopLoadT<AM>(&kv[qa + 48u], KS);
  workgroupBarrier();
  let q0 = wg.x * 64u + sg * 16u;
  let sb = sg * 16u * SS;
  let pb = sg * 16u * KV;
  let x = sg * 32u;
  // A lane takes slice h of row r's keys.
  let r = sl % 16u;
  let h = sl / 16u * KEYS;
  var o0: CM;
  var o1: CM;
  var o2: CM;
  var o3: CM;
  // The row's maximum and sum, the same in all lanes of the row.
  var m = -3.0e38;
  var l = 0.0;
  let scale2 = p.scale * 1.4426950408889634;
  for (var j0 = 0u; j0 < p.t; j0 += 32u) {
    for (var e = lid; e < 512u; e += WG) {
      let rk = e / 16u;
      let ck = e % 16u;
      let j = j0 + rk;
      var kx = vec4(0.0);
      var vx = vec4(0.0);
      if (j < p.t && ck < h4) {
        kx = qk[(j * p.stride + p.ch + head) / 4u + ck];
        vx = v[(j * p.v_stride + p.v_offset + head) / 4u + ck];
      }
      put_k(rk * KS + ck * 4u, kx);
      put_v(ck * 4u * KV + rk, vx);
    }
    workgroupBarrier();
    // Column-major loads of k rows give k^T.
    var s0: CM;
    var s1: CM;
    s0 = coopMultiplyAdd(qf0, coopLoad<BM>(&kv[0], KS), s0);
    s1 = coopMultiplyAdd(qf0, coopLoad<BM>(&kv[16u * KS], KS), s1);
    if (hd > 16u) {
      s0 = coopMultiplyAdd(qf1, coopLoad<BM>(&kv[16u], KS), s0);
      s1 = coopMultiplyAdd(qf1, coopLoad<BM>(&kv[16u * KS + 16u], KS), s1);
    }
    if (hd > 32u) {
      s0 = coopMultiplyAdd(qf2, coopLoad<BM>(&kv[32u], KS), s0);
      s1 = coopMultiplyAdd(qf2, coopLoad<BM>(&kv[16u * KS + 32u], KS), s1);
    }
    if (hd > 48u) {
      s0 = coopMultiplyAdd(qf3, coopLoad<BM>(&kv[48u], KS), s0);
      s1 = coopMultiplyAdd(qf3, coopLoad<BM>(&kv[16u * KS + 48u], KS), s1);
    }
    workgroupBarrier();
    coopStoreT(s0, &sc[sb], SS);
    coopStoreT(s1, &sc[sb + 16u], SS);
    subgroupBarrier();
    let row = sb + r * SS + h;
    let lim = i32(p.t) - i32(j0 + h);
    var top = -3.0e38;
    var sv: array<vec4<f32>, KEYS / 4u>;
    for (var k = 0u; k < KEYS / 4u; k++) {
      let at = row + 4u * k;
      let v = vec4(sc[at], sc[at + 1u], sc[at + 2u], sc[at + 3u]);
      let ok = vec4(0, 1, 2, 3) + i32(4u * k) < vec4(lim);
      let s = select(vec4(-3.0e38), v, ok);
      sv[k] = s;
      top = max(top, max(max(s.x, s.y), max(s.z, s.w)));
    }
    top = max(top, subgroupShuffleXor(top, 16u));
    if (WIDTH > 32u) {
      top = max(top, subgroupShuffleXor(top, 32u));
    }
    top *= scale2;
    let alpha = exp2(m - max(m, top));
    m = max(m, top);
    var sum = 0.0;
    for (var k = 0u; k < KEYS / 4u; k++) {
      let ok = vec4(0, 1, 2, 3) + i32(4u * k) < vec4(lim);
      let e = vec4<f16>(select(vec4(0.0), exp2(sv[k] * scale2 - m), ok));
      let p_at = pb + r * KV + h + 4u * k;
      kv[p_at] = e.x;
      kv[p_at + 1u] = e.y;
      kv[p_at + 2u] = e.z;
      kv[p_at + 3u] = e.w;
      sum += f32(e.x) + f32(e.y) + f32(e.z) + f32(e.w);
    }
    sum += subgroupShuffleXor(sum, 16u);
    if (WIDTH > 32u) {
      sum += subgroupShuffleXor(sum, 32u);
    }
    l = l * alpha + sum;
    if (sl < 16u) {
      rows[x + sl] = alpha;
    }
    subgroupBarrier();
    let rescaled = subgroupAny(alpha != 1.0);
    if (j0 > 0u && rescaled) {
      o0 = rescale(o0, sb, x, sl);
      if (hd > 16u) {
        o1 = rescale(o1, sb, x, sl);
      }
      if (hd > 32u) {
        o2 = rescale(o2, sb, x, sl);
      }
      if (hd > 48u) {
        o3 = rescale(o3, sb, x, sl);
      }
    }
    let p0 = coopLoadT<AM>(&kv[pb], KV);
    let p1 = coopLoadT<AM>(&kv[pb + 16u], KV);
    o0 = pv(o0, p0, p1, 0u);
    if (hd > 16u) {
      o1 = pv(o1, p0, p1, 16u);
    }
    if (hd > 32u) {
      o2 = pv(o2, p0, p1, 32u);
    }
    if (hd > 48u) {
      o3 = pv(o3, p0, p1, 48u);
    }
    if (j0 + 32u < p.t) {
      workgroupBarrier();
    }
  }
  if (sl < 16u) {
    rows[x + 16u + sl] = l;
  }
  subgroupBarrier();
  finish(o0, sb, x, sl, q0, head, 0u);
  if (hd > 16u) {
    finish(o1, sb, x, sl, q0, head, 16u);
  }
  if (hd > 32u) {
    finish(o2, sb, x, sl, q0, head, 32u);
  }
  if (hd > 48u) {
    finish(o3, sb, x, sl, q0, head, 48u);
  }
}

// @section attention_fast
// Portable attention with relative positions as a flash kernel on 8x8 F32 cooperative matrices,
// heads of head_dim <= 128, a multiple of 8. A workgroup is one 32-lane subgroup that owns 16
// queries of one head and walks all keys in blocks of 64 with an online softmax, loading q, k and
// v fragments straight from memory; only its scores and output accumulator live in shared memory.
// Per block it first scores its queries (q + v) against the 80 positions the block needs (key c of
// row r needs position c + 15 - r of them) and stores those scores skewed by one per row so each
// lands on its key; the key scores then accumulate onto them. Rows of qk past t up to the next
// multiple of 64, and of pos from 16 before to 80 after the 2t - 1 used ones, are read (and
// masked), so must be finite: the arenas keep them so. A dispatch with t == 0 is a probe: it writes
// the subgroup size and count to the first two floats of o.

// The scores' row stride and lead.
const STRIDE: u32 = 80u;
const LEAD: u32 = 16u;

// The scores, then probabilities, of row r and key c at LEAD + STRIDE*r + c; columns 64..79 and
// the 16 lead floats take the positions that fall outside the block.
var<workgroup> sc: array<f32, 1296>;
// The [16][head_dim] output accumulator.
var<workgroup> acc: array<f32, 2048>;

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(subgroup_invocation_id) sl: u32,
  @builtin(subgroup_size) width: u32,
  @builtin(num_subgroups) count: u32,
) {
  if (p.t == 0u) {
    if (sl == 0u) {
      att_o[0] = f32(width);
      att_o[1] = f32(count);
    }
    return;
  }
  let hd = p.head_dim;
  let qs = p.stride;
  let q0 = wg.x * 16u;
  let qa = q0 * qs + wg.y * hd;
  let ka = p.ch + wg.y * hd;
  let va = p.v_offset + wg.y * hd;
  let sb = LEAD;
  for (var i = sl; i < 16u * hd; i += 32u) {
    acc[i] = 0.0;
  }
  // Running max and sum of each row, the same in every lane.
  var m: array<f32, 16>;
  var l: array<f32, 16>;
  for (var r = 0u; r < 16u; r++) {
    m[r] = -3.0e38;
  }
  for (var j0 = 0u; j0 < p.t; j0 += 64u) {
    subgroupBarrier();
    let qv = qa + 3u * p.ch;
    // Position f of this block is logical row j0 - q0 + t - 16 + f.
    let pb = (j0 + p.t - q0) * p.ch + wg.y * hd;
    for (var f0 = 0u; f0 < 80u; f0 += 40u) {
      var s00: CM;
      var s01: CM;
      var s02: CM;
      var s03: CM;
      var s04: CM;
      var s10: CM;
      var s11: CM;
      var s12: CM;
      var s13: CM;
      var s14: CM;
      for (var d = 0u; d < hd; d += 8u) {
        let a0 = coopLoadT<AM>(&att_qk[qv + d], qs);
        let a1 = coopLoadT<AM>(&att_qk[qv + 8u * qs + d], qs);
        let b = pb + f0 * p.ch + d;
        let b0 = coopLoad<BM>(&att_pos[b], p.ch);
        let b1 = coopLoad<BM>(&att_pos[b + 8u * p.ch], p.ch);
        let b2 = coopLoad<BM>(&att_pos[b + 16u * p.ch], p.ch);
        let b3 = coopLoad<BM>(&att_pos[b + 24u * p.ch], p.ch);
        let b4 = coopLoad<BM>(&att_pos[b + 32u * p.ch], p.ch);
        s00 = coopMultiplyAdd(a0, b0, s00);
        s01 = coopMultiplyAdd(a0, b1, s01);
        s02 = coopMultiplyAdd(a0, b2, s02);
        s03 = coopMultiplyAdd(a0, b3, s03);
        s04 = coopMultiplyAdd(a0, b4, s04);
        s10 = coopMultiplyAdd(a1, b0, s10);
        s11 = coopMultiplyAdd(a1, b1, s11);
        s12 = coopMultiplyAdd(a1, b2, s12);
        s13 = coopMultiplyAdd(a1, b3, s13);
        s14 = coopMultiplyAdd(a1, b4, s14);
      }
      // Position f of row r goes to key f - 15 + r: a row stride of 81 from 15 floats back.
      let o = sb - 15u + f0;
      coopStoreT(s00, &sc[o], 81u);
      coopStoreT(s01, &sc[o + 8u], 81u);
      coopStoreT(s02, &sc[o + 16u], 81u);
      coopStoreT(s03, &sc[o + 24u], 81u);
      coopStoreT(s04, &sc[o + 32u], 81u);
      coopStoreT(s10, &sc[o + 648u], 81u);
      coopStoreT(s11, &sc[o + 656u], 81u);
      coopStoreT(s12, &sc[o + 664u], 81u);
      coopStoreT(s13, &sc[o + 672u], 81u);
      coopStoreT(s14, &sc[o + 680u], 81u);
    }
    subgroupBarrier();
    // Scores for two halves of 32 keys.
    for (var half = 0u; half < 64u; half += 32u) {
      let kb = (j0 + half) * qs + ka;
      let o = sb + half;
      var s00: CM;
      var s01: CM;
      var s02: CM;
      var s03: CM;
      var s10: CM;
      var s11: CM;
      var s12: CM;
      var s13: CM;
      s00 = coopLoadT<CM>(&sc[o], 80u);
      s01 = coopLoadT<CM>(&sc[o + 8u], 80u);
      s02 = coopLoadT<CM>(&sc[o + 16u], 80u);
      s03 = coopLoadT<CM>(&sc[o + 24u], 80u);
      s10 = coopLoadT<CM>(&sc[o + 640u], 80u);
      s11 = coopLoadT<CM>(&sc[o + 648u], 80u);
      s12 = coopLoadT<CM>(&sc[o + 656u], 80u);
      s13 = coopLoadT<CM>(&sc[o + 664u], 80u);
      for (var d = 0u; d < hd; d += 8u) {
        let a0 = coopLoadT<AM>(&att_qk[qa + d], qs);
        let a1 = coopLoadT<AM>(&att_qk[qa + 8u * qs + d], qs);
        // Column-major loads of k rows give k^T.
        let b0 = coopLoad<BM>(&att_qk[kb + d], qs);
        let b1 = coopLoad<BM>(&att_qk[kb + 8u * qs + d], qs);
        let b2 = coopLoad<BM>(&att_qk[kb + 16u * qs + d], qs);
        let b3 = coopLoad<BM>(&att_qk[kb + 24u * qs + d], qs);
        s00 = coopMultiplyAdd(a0, b0, s00);
        s01 = coopMultiplyAdd(a0, b1, s01);
        s02 = coopMultiplyAdd(a0, b2, s02);
        s03 = coopMultiplyAdd(a0, b3, s03);
        s10 = coopMultiplyAdd(a1, b0, s10);
        s11 = coopMultiplyAdd(a1, b1, s11);
        s12 = coopMultiplyAdd(a1, b2, s12);
        s13 = coopMultiplyAdd(a1, b3, s13);
      }
      let o8 = o + 8u * STRIDE;
      coopStoreT(s00, &sc[o], STRIDE);
      coopStoreT(s01, &sc[o + 8u], STRIDE);
      coopStoreT(s02, &sc[o + 16u], STRIDE);
      coopStoreT(s03, &sc[o + 24u], STRIDE);
      coopStoreT(s10, &sc[o8], STRIDE);
      coopStoreT(s11, &sc[o8 + 8u], STRIDE);
      coopStoreT(s12, &sc[o8 + 16u], STRIDE);
      coopStoreT(s13, &sc[o8 + 24u], STRIDE);
    }
    subgroupBarrier();
    // Online softmax, one row at a time with lanes on keys sl and sl + 32, then rescale that row.
    let valid0 = j0 + sl < p.t;
    let valid1 = j0 + 32u + sl < p.t;
    for (var r = 0u; r < 16u; r++) {
      let i = sb + r * STRIDE + sl;
      var s0 = -3.0e38;
      var s1 = -3.0e38;
      if (valid0) {
        s0 = sc[i] * p.scale;
      }
      if (valid1) {
        s1 = sc[i + 32u] * p.scale;
      }
      let m_new = max(m[r], subgroupMax(max(s0, s1)));
      var e0 = 0.0;
      var e1 = 0.0;
      if (valid0) {
        e0 = exp(s0 - m_new);
      }
      if (valid1) {
        e1 = exp(s1 - m_new);
      }
      sc[i] = e0;
      sc[i + 32u] = e1;
      // The same in all lanes. Once the row max settles, the output needs no rescale.
      if (m_new != m[r]) {
        let alpha = exp(m[r] - m_new);
        l[r] *= alpha;
        for (var c = sl; c < hd; c += 32u) {
          acc[r * hd + c] *= alpha;
        }
      }
      l[r] += subgroupAdd(e0 + e1);
      m[r] = m_new;
    }
    subgroupBarrier();
    let s8 = sb + 8u * STRIDE;
    let p00 = coopLoadT<AM>(&sc[sb], STRIDE);
    let p01 = coopLoadT<AM>(&sc[sb + 8u], STRIDE);
    let p02 = coopLoadT<AM>(&sc[sb + 16u], STRIDE);
    let p03 = coopLoadT<AM>(&sc[sb + 24u], STRIDE);
    let p04 = coopLoadT<AM>(&sc[sb + 32u], STRIDE);
    let p05 = coopLoadT<AM>(&sc[sb + 40u], STRIDE);
    let p06 = coopLoadT<AM>(&sc[sb + 48u], STRIDE);
    let p07 = coopLoadT<AM>(&sc[sb + 56u], STRIDE);
    let p10 = coopLoadT<AM>(&sc[s8], STRIDE);
    let p11 = coopLoadT<AM>(&sc[s8 + 8u], STRIDE);
    let p12 = coopLoadT<AM>(&sc[s8 + 16u], STRIDE);
    let p13 = coopLoadT<AM>(&sc[s8 + 24u], STRIDE);
    let p14 = coopLoadT<AM>(&sc[s8 + 32u], STRIDE);
    let p15 = coopLoadT<AM>(&sc[s8 + 40u], STRIDE);
    let p16 = coopLoadT<AM>(&sc[s8 + 48u], STRIDE);
    let p17 = coopLoadT<AM>(&sc[s8 + 56u], STRIDE);
    let vs = p.v_stride;
    let vb = j0 * vs + va;
    for (var c = 0u; c < hd; c += 8u) {
      var o0 = coopLoadT<CM>(&acc[c], hd);
      var o1 = coopLoadT<CM>(&acc[8u * hd + c], hd);
      let v0 = coopLoadT<BM>(&att_v[vb + c], vs);
      let v1 = coopLoadT<BM>(&att_v[vb + 8u * vs + c], vs);
      let v2 = coopLoadT<BM>(&att_v[vb + 16u * vs + c], vs);
      let v3 = coopLoadT<BM>(&att_v[vb + 24u * vs + c], vs);
      let v4 = coopLoadT<BM>(&att_v[vb + 32u * vs + c], vs);
      let v5 = coopLoadT<BM>(&att_v[vb + 40u * vs + c], vs);
      let v6 = coopLoadT<BM>(&att_v[vb + 48u * vs + c], vs);
      let v7 = coopLoadT<BM>(&att_v[vb + 56u * vs + c], vs);
      o0 = coopMultiplyAdd(p00, v0, o0);
      o0 = coopMultiplyAdd(p01, v1, o0);
      o0 = coopMultiplyAdd(p02, v2, o0);
      o0 = coopMultiplyAdd(p03, v3, o0);
      o0 = coopMultiplyAdd(p04, v4, o0);
      o0 = coopMultiplyAdd(p05, v5, o0);
      o0 = coopMultiplyAdd(p06, v6, o0);
      o0 = coopMultiplyAdd(p07, v7, o0);
      o1 = coopMultiplyAdd(p10, v0, o1);
      o1 = coopMultiplyAdd(p11, v1, o1);
      o1 = coopMultiplyAdd(p12, v2, o1);
      o1 = coopMultiplyAdd(p13, v3, o1);
      o1 = coopMultiplyAdd(p14, v4, o1);
      o1 = coopMultiplyAdd(p15, v5, o1);
      o1 = coopMultiplyAdd(p16, v6, o1);
      o1 = coopMultiplyAdd(p17, v7, o1);
      coopStoreT(o0, &acc[c], hd);
      coopStoreT(o1, &acc[8u * hd + c], hd);
    }
  }
  subgroupBarrier();
  for (var r = 0u; r < 16u; r++) {
    if (q0 + r < p.t) {
      for (var c = sl; c < hd; c += 32u) {
        att_o[(q0 + r) * p.ch + wg.y * hd + c] = acc[r * hd + c] / l[r];
      }
    }
  }
}
