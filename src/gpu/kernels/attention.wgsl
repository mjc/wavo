// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

// @section online_softmax_fx
// Shared probability tile and 8-lane workgroup-memory online softmax for portable flash and
// relative attention.

// Probabilities as [key][query] pairs.
var<workgroup> fp: array<vec2<f32>, 512>;
// Per thread column x, a value per query: [x][query].
var<workgroup> fx: array<f32, 256>;

fn fx_max(lx: u32, r0: u32, m: vec2<f32>, x0: vec4<f32>, x1: vec4<f32>) -> vec2<f32> {
  fx[lx * 32u + r0] = max(max(x0.x, x0.y), max(x0.z, x0.w));
  fx[lx * 32u + r0 + 1u] = max(max(x1.x, x1.y), max(x1.z, x1.w));
  workgroupBarrier();
  var top = m;
  for (var i = 0u; i < 8u; i++) {
    top = max(top, vec2(fx[i * 32u + r0], fx[i * 32u + r0 + 1u]));
  }
  return top;
}

fn fx_sum(lx: u32, r0: u32, sum: vec2<f32>) -> vec2<f32> {
  fx[lx * 32u + r0] = sum.x;
  fx[lx * 32u + r0 + 1u] = sum.y;
  workgroupBarrier();
  var total = vec2(0.0);
  for (var i = 0u; i < 8u; i++) {
    total += vec2(fx[i * 32u + r0], fx[i * 32u + r0 + 1u]);
  }
  return total;
}

struct OnlineSoftmax {
  m: vec2<f32>,
  alpha: vec2<f32>,
  e0: vec4<f32>,
  e1: vec4<f32>,
  sum: vec2<f32>,
}

fn online_softmax_fx(
  lx: u32,
  r0: u32,
  m: vec2<f32>,
  sum: vec2<f32>,
  x0: vec4<f32>,
  x1: vec4<f32>,
) -> OnlineSoftmax {
  let top = fx_max(lx, r0, m, x0, x1);
  let alpha = exp(m - top);
  let e0 = exp(x0 - top.x);
  let e1 = exp(x1 - top.y);
  let next_sum = sum * alpha + vec2(dot(e0, vec4(1.0)), dot(e1, vec4(1.0)));
  return OnlineSoftmax(top, alpha, e0, e1, next_sum);
}

// @section pv_acc32
// Fixed-32-key P×V accumulator over a selected `pv_load_v(idx)` value loader.

fn pv_acc32(lx: u32, ly: u32) -> PvOut {
  var a0 = vec4(0.0);
  var b0 = vec4(0.0);
  var a1 = vec4(0.0);
  var b1 = vec4(0.0);
  for (var j = 0u; j < 32u; j++) {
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

// @section scores
// Portable multi-head attention scores: scale * q.k into s [heads][t][t]. For relative positions,
// adds (q + v)_i.P[j - i + t + 15] before the scale, P being the projected positions [2t + 15][ch].

// [16][w + 1] tiles of query rows and key rows, w <= 64 dims of a block: 8 KiB together, within
// the 16 KiB some GPUs offer.
var<workgroup> qs: array<f32, 1040>;
var<workgroup> ks: array<f32, 1040>;

// One workgroup per 16x16 scores of one head.
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let hd = p.head_dim;
  let h = wg.z;
  let i0 = wg.y * 16u;
  let j0 = wg.x * 16u;
  var acc = 0.0;
  for (var c0 = 0u; c0 < hd; c0 += 64u) {
    let w = min(hd - c0, 64u);
    // The same trip count for all threads: FXC (DX12) rejects a barrier after a loop whose length
    // varies.
    for (var e0 = 0u; e0 < 16u * w; e0 += 256u) {
      let e = e0 + l.y * 16u + l.x;
      if (e < 16u * w) {
        let r = e / w;
        let c = c0 + e % w;
        var q = 0.0;
        var k = 0.0;
        if (i0 + r < p.t) {
          q = sc_qk[(i0 + r) * p.stride + h * hd + c];
        }
        if (j0 + r < p.t) {
          k = sc_qk[(j0 + r) * p.stride + p.ch + h * hd + c];
        }
        qs[r * (w + 1u) + c - c0] = q;
        ks[r * (w + 1u) + c - c0] = k;
      }
    }
    workgroupBarrier();
    for (var c = 0u; c < w; c++) {
      acc += qs[l.y * (w + 1u) + c] * ks[l.x * (w + 1u) + c];
    }
    workgroupBarrier();
  }
  let i = i0 + l.y;
  let j = j0 + l.x;
  if (i < p.t && j < p.t) {
    if (p.relative != 0u) {
      let qv = i * p.stride + 3u * p.ch + h * hd;
      let pr = (j + p.t + 15u - i) * p.ch + h * hd;
      var pos = 0.0;
      for (var c = 0u; c < hd; c++) {
        pos += sc_qk[qv + c] * sc_pos[pr + c];
      }
      acc += pos;
    }
    sc_s[(h * p.t + i) * p.t + j] = acc * p.scale;
  }
}

// @section values
// Portable multi-head attention values: o [t][ch] = s.v in blocks of up to 128 head dims.

// [16 queries][16 keys] probabilities (padded) and [16 keys][w] values of a block of w <= 128
// dims.
var<workgroup> ps: array<f32, 272>;
var<workgroup> vs: array<f32, 2048>;

// One workgroup per 16 queries (wg.x) of one head (wg.y); thread (x, y) owns query y and
// columns x + 16u of each block.
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let hd = p.head_dim;
  let h = wg.y;
  let i = wg.x * 16u + l.y;
  for (var c0 = 0u; c0 < hd; c0 += 128u) {
    let w = min(hd - c0, 128u);
    var acc: array<f32, 8>;
    for (var j0 = 0u; j0 < p.t; j0 += 16u) {
      var pv = 0.0;
      if (i < p.t && j0 + l.x < p.t) {
        pv = va_s[(h * p.t + i) * p.t + j0 + l.x];
      }
      ps[l.y * 17u + l.x] = pv;
      // The same trip count for all threads: FXC (DX12) rejects the barrier below after a loop
      // whose length varies.
      for (var e0 = 0u; e0 < 16u * w; e0 += 256u) {
        let e = e0 + l.y * 16u + l.x;
        if (e < 16u * w) {
          var x = 0.0;
          if (j0 + e / w < p.t) {
            x = va_v[(j0 + e / w) * p.v_stride + p.v_offset + h * hd + c0 + e % w];
          }
          vs[e] = x;
        }
      }
      workgroupBarrier();
      for (var jj = 0u; jj < 16u; jj++) {
        let pj = ps[l.y * 17u + jj];
        for (var u = 0u; u < 8u; u++) {
          let c = l.x + 16u * u;
          if (c < w) {
            acc[u] += pj * vs[jj * w + c];
          }
        }
      }
      workgroupBarrier();
    }
    if (i < p.t) {
      for (var u = 0u; u < 8u; u++) {
        let c = l.x + 16u * u;
        if (c < w) {
          va_o[i * p.ch + h * hd + c0 + c] = acc[u];
        }
      }
    }
  }
}

// @section flash_portable
// Without relative positions, head_dim <= 64 and a multiple of 4: attention without the scores in
// memory. A workgroup takes 32 queries of one head and walks the keys in blocks of 32 with an online
// softmax. Thread (x, y) scores queries 2y and 2y + 1 against keys 4x..4x + 3, then sums the
// values of columns 4x..4x + 3 and 32 + 4x..32 + 4x + 3 for those queries.

// q as [column][query] pairs, k as [column][key] quads, then v as [key][column] quads; zeros past
// head_dim and t.
var<workgroup> fq: array<vec2<f32>, 1024>;
var<workgroup> fk: array<vec4<f32>, 512>;

@compute @workgroup_size(8, 16)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) l: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let h4 = p.head_dim / 4u;
  let q0 = wg.x * 32u;
  let head = wg.y * p.head_dim;
  // Pairs of q rows by column quads, transposed to [column][pair].
  for (var e = lid; e < 256u; e += 128u) {
    let r = 2u * (e % 16u);
    let c = e / 16u;
    var x = vec4(0.0);
    var y = vec4(0.0);
    if (c < h4) {
      if (q0 + r < p.t) {
        x = fl_qk[((q0 + r) * p.stride + head) / 4u + c];
      }
      if (q0 + r + 1u < p.t) {
        y = fl_qk[((q0 + r + 1u) * p.stride + head) / 4u + c];
      }
    }
    fq[4u * c * 16u + r / 2u] = vec2(x.x, y.x);
    fq[(4u * c + 1u) * 16u + r / 2u] = vec2(x.y, y.y);
    fq[(4u * c + 2u) * 16u + r / 2u] = vec2(x.z, y.z);
    fq[(4u * c + 3u) * 16u + r / 2u] = vec2(x.w, y.w);
  }
  let r0 = 2u * l.y;
  let keys = 4u * l.x + vec4(0u, 1u, 2u, 3u);
  var m = vec2(-3.0e38);
  var sum = vec2(0.0);
  var oa0 = vec4(0.0);
  var ob0 = vec4(0.0);
  var oa1 = vec4(0.0);
  var ob1 = vec4(0.0);
  for (var j0 = 0u; j0 < p.t; j0 += 32u) {
    // Thread lid transposes keys 4*(lid % 8).. by column quad lid / 8 into [column][key quad].
    let r = j0 + 4u * (lid % 8u);
    let c = lid / 8u;
    var k: array<vec4<f32>, 4>;
    for (var i = 0u; i < 4u; i++) {
      k[i] = vec4(0.0);
      if (r + i < p.t && c < h4) {
        k[i] = fl_qk[((r + i) * p.stride + p.ch + head) / 4u + c];
      }
    }
    fk[4u * c * 8u + lid % 8u] = vec4(k[0].x, k[1].x, k[2].x, k[3].x);
    fk[(4u * c + 1u) * 8u + lid % 8u] = vec4(k[0].y, k[1].y, k[2].y, k[3].y);
    fk[(4u * c + 2u) * 8u + lid % 8u] = vec4(k[0].z, k[1].z, k[2].z, k[3].z);
    fk[(4u * c + 3u) * 8u + lid % 8u] = vec4(k[0].w, k[1].w, k[2].w, k[3].w);
    workgroupBarrier();
    var s0 = vec4(0.0);
    var s1 = vec4(0.0);
    for (var c = 0u; c < p.head_dim; c++) {
      let q = fq[c * 16u + l.y];
      let k = fk[c * 8u + l.x];
      s0 += q.x * k;
      s1 += q.y * k;
    }
    let valid = keys < vec4(p.t - j0);
    let x0 = select(vec4(-3.0e38), s0 * p.scale, valid);
    let x1 = select(vec4(-3.0e38), s1 * p.scale, valid);
    let sm = online_softmax_fx(l.x, r0, m, sum, x0, x1);
    m = sm.m;
    sum = sm.sum;
    oa0 *= sm.alpha.x;
    ob0 *= sm.alpha.x;
    oa1 *= sm.alpha.y;
    ob1 *= sm.alpha.y;
    store_fp(l.x, l.y, sm.e0, sm.e1);
    for (var e = lid; e < 512u; e += 128u) {
      let r = e / 16u;
      let c = e % 16u;
      var x = vec4(0.0);
      if (j0 + r < p.t && c < h4) {
        x = fl_v[((j0 + r) * p.v_stride + p.v_offset + head) / 4u + c];
      }
      fk[e] = x;
    }
    workgroupBarrier();
    let dv = pv_acc32(l.x, l.y);
    oa0 += dv.a0;
    ob0 += dv.b0;
    oa1 += dv.a1;
    ob1 += dv.b1;
    workgroupBarrier();
  }
  // Each thread summed only its own keys' probabilities.
  let total = fx_sum(l.x, r0, sum);
  let o = ((q0 + r0) * p.ch + head) / 4u;
  let ch4 = p.ch / 4u;
  if (q0 + r0 < p.t) {
    if (l.x < h4) {
      fl_o[o + l.x] = oa0 / total.x;
    }
    if (8u + l.x < h4) {
      fl_o[o + 8u + l.x] = ob0 / total.x;
    }
  }
  if (q0 + r0 + 1u < p.t) {
    if (l.x < h4) {
      fl_o[o + ch4 + l.x] = oa1 / total.y;
    }
    if (8u + l.x < h4) {
      fl_o[o + ch4 + 8u + l.x] = ob1 / total.y;
    }
  }
}

// @section relative_portable
// With relative positions, head_dim <= 128 and a multiple of 4: the flash kernel's layout (32
// queries of one head, keys in blocks of 32, thread (x, y) on queries 2y, 2y + 1 and keys 4x..4x +
// 3, columns 4x.. and 32 + 4x.. of each 64-column half), with the scores summed over chunks of 32
// columns. Query i and key j need position row j - i + t + 15, so a block needs 63 rows from j0 -
// i0 + t - 16 on (local row j - j0 - (i - i0) + 31), and a thread rows 4x - 2y + 30 to + 35.

// A chunk of 32 columns of (q + u, q + v) as [column][query pair] quads (q + u of both queries,
// then q + v of both); later half a block of v, 64 columns as [key][column quad].
var<workgroup> rq: array<vec4<f32>, 512>;
// The chunk's k as [column][key pair].
var<workgroup> rk: array<vec2<f32>, 512>;
// The chunk's 64 rows of positions as [column][row pair].
var<workgroup> rr: array<vec2<f32>, 1024>;

// Stages columns 64*half.. of v for keys j0.. into rq.
fn stage_v(half: u32, j0: u32, head4: u32, lid: u32) {
  for (var e = lid; e < 512u; e += 128u) {
    let r = e / 16u;
    let c = 16u * half + e % 16u;
    var x = vec4(0.0);
    if (j0 + r < p.t && c < p.head_dim / 4u) {
      x = rl_qk[(j0 + r) * p.stride / 4u + 2u * (p.ch / 4u) + head4 + c];
    }
    rq[e] = x;
  }
  workgroupBarrier();
}

@compute @workgroup_size(8, 16)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) l: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let h4 = p.head_dim / 4u;
  let ch4 = p.ch / 4u;
  let s4 = p.stride / 4u;
  let q0 = wg.x * 32u;
  let head4 = wg.y * h4;
  let r0 = 2u * l.y;
  let pair = (4u * l.x + 30u - r0) / 2u;
  let keys = 4u * l.x + vec4(0u, 1u, 2u, 3u);
  var m = vec2(-3.0e38);
  var sum = vec2(0.0);
  var oa0 = vec4(0.0);
  var ob0 = vec4(0.0);
  var oa1 = vec4(0.0);
  var ob1 = vec4(0.0);
  var oc0 = vec4(0.0);
  var od0 = vec4(0.0);
  var oc1 = vec4(0.0);
  var od1 = vec4(0.0);
  for (var j0 = 0u; j0 < p.t; j0 += 32u) {
    let base = i32(j0 + p.t) - i32(q0) - 16;
    var a0 = vec4(0.0);
    var a1 = vec4(0.0);
    var b0 = vec4(0.0);
    var b1 = vec4(0.0);
    for (var c0 = 0u; c0 < h4; c0 += 8u) {
      {
        // Query pair lid % 16, column quad lid / 16.
        let r = q0 + 2u * (lid % 16u);
        let c = c0 + lid / 16u;
        var u0 = vec4(0.0);
        var u1 = vec4(0.0);
        var v0 = vec4(0.0);
        var v1 = vec4(0.0);
        if (c < h4) {
          if (r < p.t) {
            u0 = rl_qk[r * s4 + head4 + c];
            v0 = rl_qk[r * s4 + 3u * ch4 + head4 + c];
          }
          if (r + 1u < p.t) {
            u1 = rl_qk[(r + 1u) * s4 + head4 + c];
            v1 = rl_qk[(r + 1u) * s4 + 3u * ch4 + head4 + c];
          }
        }
        let o = 4u * (lid / 16u) * 16u + lid % 16u;
        rq[o] = vec4(u0.x, u1.x, v0.x, v1.x);
        rq[o + 16u] = vec4(u0.y, u1.y, v0.y, v1.y);
        rq[o + 32u] = vec4(u0.z, u1.z, v0.z, v1.z);
        rq[o + 48u] = vec4(u0.w, u1.w, v0.w, v1.w);
      }
      {
        // Key pair lid % 16, column quad lid / 16.
        let r = j0 + 2u * (lid % 16u);
        let c = c0 + lid / 16u;
        var k0 = vec4(0.0);
        var k1 = vec4(0.0);
        if (c < h4) {
          if (r < p.t) {
            k0 = rl_qk[r * s4 + ch4 + head4 + c];
          }
          if (r + 1u < p.t) {
            k1 = rl_qk[(r + 1u) * s4 + ch4 + head4 + c];
          }
        }
        let o = 4u * (lid / 16u) * 16u + lid % 16u;
        rk[o] = vec2(k0.x, k1.x);
        rk[o + 16u] = vec2(k0.y, k1.y);
        rk[o + 32u] = vec2(k0.z, k1.z);
        rk[o + 48u] = vec2(k0.w, k1.w);
      }
      for (var e = lid; e < 256u; e += 128u) {
        // Row pair e % 32, column quad e / 32.
        let r = base + 2 * i32(e % 32u);
        let c = c0 + e / 32u;
        var x = vec4(0.0);
        var y = vec4(0.0);
        if (c < h4) {
          if (r >= 0 && u32(r) < 2u * p.t + 15u) {
            x = rl_pos[u32(r) * ch4 + head4 + c];
          }
          if (r + 1 >= 0 && u32(r + 1) < 2u * p.t + 15u) {
            y = rl_pos[u32(r + 1) * ch4 + head4 + c];
          }
        }
        let o = 4u * (e / 32u) * 32u + e % 32u;
        rr[o] = vec2(x.x, y.x);
        rr[o + 32u] = vec2(x.y, y.y);
        rr[o + 64u] = vec2(x.z, y.z);
        rr[o + 96u] = vec2(x.w, y.w);
      }
      workgroupBarrier();
      for (var c = 0u; c < 32u; c++) {
        let q = rq[c * 16u + l.y];
        let k = vec4(rk[c * 16u + 2u * l.x], rk[c * 16u + 2u * l.x + 1u]);
        let pa = rr[c * 32u + pair];
        let pb = rr[c * 32u + pair + 1u];
        let pc = rr[c * 32u + pair + 2u];
        a0 += q.x * k;
        a1 += q.y * k;
        b0 += q.z * vec4(pa.y, pb.x, pb.y, pc.x);
        b1 += q.w * vec4(pa.x, pa.y, pb.x, pb.y);
      }
      workgroupBarrier();
    }
    let valid = keys < vec4(p.t - j0);
    let x0 = select(vec4(-3.0e38), (a0 + b0) * p.scale, valid);
    let x1 = select(vec4(-3.0e38), (a1 + b1) * p.scale, valid);
    let sm = online_softmax_fx(l.x, r0, m, sum, x0, x1);
    m = sm.m;
    sum = sm.sum;
    oa0 *= sm.alpha.x;
    ob0 *= sm.alpha.x;
    oc0 *= sm.alpha.x;
    od0 *= sm.alpha.x;
    oa1 *= sm.alpha.y;
    ob1 *= sm.alpha.y;
    oc1 *= sm.alpha.y;
    od1 *= sm.alpha.y;
    store_fp(l.x, l.y, sm.e0, sm.e1);
    stage_v(0u, j0, head4, lid);
    let dv0 = pv_acc32(l.x, l.y);
    oa0 += dv0.a0;
    ob0 += dv0.b0;
    oa1 += dv0.a1;
    ob1 += dv0.b1;
    workgroupBarrier();
    if (p.head_dim > 64u) {
      stage_v(1u, j0, head4, lid);
      let dv1 = pv_acc32(l.x, l.y);
      oc0 += dv1.a0;
      od0 += dv1.b0;
      oc1 += dv1.a1;
      od1 += dv1.b1;
      workgroupBarrier();
    }
  }
  let total = fx_sum(l.x, r0, sum);
  let o = (q0 + r0) * ch4 + head4;
  var out = array(oa0 / total.x, ob0 / total.x, oc0 / total.x, od0 / total.x);
  var out1 = array(oa1 / total.y, ob1 / total.y, oc1 / total.y, od1 / total.y);
  for (var u = 0u; u < 4u; u++) {
    let c = 8u * u + l.x;
    if (c < h4) {
      if (q0 + r0 < p.t) {
        rl_o[o + c] = out[u];
      }
      if (q0 + r0 + 1u < p.t) {
        rl_o[o + ch4 + c] = out1[u];
      }
    }
  }
}

// @section relative_16k
// Compact relative-position attention for GPUs with shader-f16 and small workgroup memory
// (< 25 KiB, e.g. PowerVR BXM-8-256: 16 KiB shared, 128-lane wavefronts). Uses 2 KiB of LDS
// (`rr` 1 KiB + `fx` 512 B + `fp` 512 B): 16 queries x 16 keys per 8x16 workgroup, reading Q/K
// directly from L1 and staging relative-position rows and V quarters in `f16vec4`, while
// accumulating scores, online softmax, and outputs in `f32`. Supports `head_dim <= 128` divisible
// by 4.

var<workgroup> rr: array<vec4<f16>, 128>;
var<workgroup> fx: array<f32, 128>;
var<workgroup> fp: array<f16, 256>;

fn fx_reduce(row: u32, col: u32, v: f32, init: f32, is_max: bool) -> f32 {
  fx[row * 8u + col] = v;
  workgroupBarrier();
  var acc = init;
  for (var i = 0u; i < 8u; i++) {
    let cur = fx[row * 8u + i];
    acc = select(acc + cur, max(acc, cur), is_max);
  }
  return acc;
}

@compute @workgroup_size(8, 16)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) l: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  if (p.t == 0u) {
    return;
  }
  let h4 = p.head_dim >> 2u;
  let ch4 = p.ch >> 2u;
  let s4 = p.stride >> 2u;
  let q0 = wg.x * 16u;
  let head4 = wg.y * h4;
  let qi = q0 + l.y;
  let qi_ok = min(qi, p.t - 1u);
  let q_base = qi_ok * s4 + head4;
  let qv_base = q_base + 3u * ch4;
  let p_limit = 2u * p.t + 15u;
  var m = -3.0e38;
  var sum = 0.0;
  var o0 = vec4<f32>(0.0);
  var o1 = vec4<f32>(0.0);
  var o2 = vec4<f32>(0.0);
  var o3 = vec4<f32>(0.0);
  for (var j0 = 0u; j0 < p.t; j0 += 16u) {
    let base = i32(j0 + p.t) - i32(q0);
    let k0 = min(j0 + 2u * l.x, p.t - 1u);
    let k1 = min(j0 + 2u * l.x + 1u, p.t - 1u);
    let k0_base = k0 * s4 + ch4 + head4;
    let k1_base = k1 * s4 + ch4 + head4;
    let p0_i = (2u * l.x + 15u - l.y) * 4u;
    var a0 = 0.0;
    var a1 = 0.0;
    var b0 = 0.0;
    var b1 = 0.0;
    for (var c0 = 0u; c0 < h4; c0 += 4u) {
      let pr = lid >> 2u;
      let pc = lid & 3u;
      let rr_i = base + i32(pr);
      let c = c0 + pc;
      var pv = vec4<f32>(0.0);
      if (rr_i >= 0 && u32(rr_i) < p_limit && c < h4) {
        pv = rl_pos[u32(rr_i) * ch4 + head4 + c];
      }
      rr[lid] = vec4<f16>(pv);
      workgroupBarrier();
      if (c0 + 4u <= h4) {
        let qu0 = rl_qk[q_base + c0];
        let qu1 = rl_qk[q_base + c0 + 1u];
        let qu2 = rl_qk[q_base + c0 + 2u];
        let qu3 = rl_qk[q_base + c0 + 3u];
        let qv0 = rl_qk[qv_base + c0];
        let qv1 = rl_qk[qv_base + c0 + 1u];
        let qv2 = rl_qk[qv_base + c0 + 2u];
        let qv3 = rl_qk[qv_base + c0 + 3u];
        a0 += dot(qu0, rl_qk[k0_base + c0])
          + dot(qu1, rl_qk[k0_base + c0 + 1u])
          + dot(qu2, rl_qk[k0_base + c0 + 2u])
          + dot(qu3, rl_qk[k0_base + c0 + 3u]);
        a1 += dot(qu0, rl_qk[k1_base + c0])
          + dot(qu1, rl_qk[k1_base + c0 + 1u])
          + dot(qu2, rl_qk[k1_base + c0 + 2u])
          + dot(qu3, rl_qk[k1_base + c0 + 3u]);
        b0 += dot(qv0, vec4<f32>(rr[p0_i]))
          + dot(qv1, vec4<f32>(rr[p0_i + 1u]))
          + dot(qv2, vec4<f32>(rr[p0_i + 2u]))
          + dot(qv3, vec4<f32>(rr[p0_i + 3u]));
        b1 += dot(qv0, vec4<f32>(rr[p0_i + 4u]))
          + dot(qv1, vec4<f32>(rr[p0_i + 5u]))
          + dot(qv2, vec4<f32>(rr[p0_i + 6u]))
          + dot(qv3, vec4<f32>(rr[p0_i + 7u]));
      } else {
        for (var ci = 0u; ci < 4u; ci++) {
          let cc = c0 + ci;
          if (cc < h4) {
            let qu = rl_qk[q_base + cc];
            let qv = rl_qk[qv_base + cc];
            a0 += dot(qu, rl_qk[k0_base + cc]);
            a1 += dot(qu, rl_qk[k1_base + cc]);
            b0 += dot(qv, vec4<f32>(rr[p0_i + ci]));
            b1 += dot(qv, vec4<f32>(rr[p0_i + 4u + ci]));
          }
        }
      }
      workgroupBarrier();
    }
    let x0 = select(-3.0e38, (a0 + b0) * p.scale, qi < p.t && j0 + 2u * l.x < p.t);
    let x1 = select(-3.0e38, (a1 + b1) * p.scale, qi < p.t && j0 + 2u * l.x + 1u < p.t);
    let top = fx_reduce(l.y, l.x, max(x0, x1), m, true);
    let alpha = exp(m - top);
    m = top;
    let e0 = exp(x0 - top);
    let e1 = exp(x1 - top);
    sum = sum * alpha + e0 + e1;
    o0 *= alpha;
    o1 *= alpha;
    o2 *= alpha;
    o3 *= alpha;
    fp[l.y * 16u + 2u * l.x] = f16(e0);
    fp[l.y * 16u + 2u * l.x + 1u] = f16(e1);
    let vr = lid >> 3u;
    let vc = lid & 7u;
    let vr_ok = j0 + vr < p.t;
    let v_row = (j0 + vr) * s4 + 2u * ch4 + head4 + vc;
    let qtrs = (h4 + 7u) >> 3u;
    for (var qtr = 0u; qtr < qtrs; qtr++) {
      var vv = vec4<f32>(0.0);
      if (vr_ok && qtr * 8u + vc < h4) {
        vv = rl_qk[v_row + qtr * 8u];
      }
      rr[lid] = vec4<f16>(vv);
      workgroupBarrier();
      var acc = vec4<f32>(0.0);
      for (var jj = 0u; jj < 16u; jj++) {
        acc = fma(vec4<f32>(f32(fp[l.y * 16u + jj])), vec4<f32>(rr[jj * 8u + l.x]), acc);
      }
      switch qtr {
        case 0u: { o0 += acc; }
        case 1u: { o1 += acc; }
        case 2u: { o2 += acc; }
        default: { o3 += acc; }
      }
      workgroupBarrier();
    }
  }
  let tot = fx_reduce(l.y, l.x, sum, 0.0, false);
  if (qi < p.t) {
    let base_o = qi * ch4 + head4;
    if (l.x < h4) {
      rl_o[base_o + l.x] = o0 / tot;
    }
    if (l.x + 8u < h4) {
      rl_o[base_o + 8u + l.x] = o1 / tot;
    }
    if (l.x + 16u < h4) {
      rl_o[base_o + 16u + l.x] = o2 / tot;
    }
    if (l.x + 24u < h4) {
      rl_o[base_o + 24u + l.x] = o3 / tot;
    }
  }
}

// @section flash_sg
// Flash attention (no relative positions, head_dim <= 64, multiple of 4) for non-cooperative
// adapters with subgroups >= 8: register-hoisted f16-packed queries shared via subgroupShuffle,
// f16-packed k/v shared tiles (8 KiB total LDS), exp2 softmax, and 8-lane subgroup reductions. A
// dispatch with t == 0 is a probe: it writes the subgroup size and count to the first two floats of
// o.

fn load_q_chunk(
  c0: u32,
  r: u32,
  base_r: u32,
  h4: u32,
  s4: u32,
  head4: u32,
  lx: u32,
) -> vec4<u32> {
  let c = c0 + lx;
  var x = vec4(0.0);
  var y = vec4(0.0);
  if (c < h4) {
    if (r < p.t) {
      x = fl_qk[(base_r + r) * s4 + head4 + c];
    }
    if (r + 1u < p.t) {
      y = fl_qk[(base_r + r + 1u) * s4 + head4 + c];
    }
  }
  return pack_q_pair(x, y);
}

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
  @builtin(subgroup_invocation_id) sg_lane: u32,
  @builtin(subgroup_size) width: u32,
  @builtin(num_subgroups) count: u32,
) {
  let l = vec2(lid & 7u, lid >> 3u);
  if (p.t == 0u) {
    let aligned = subgroupAll((sg_lane & 7u) == l.x && subgroupShuffle(l.y, sg_lane & ~7u) == l.y);
    if (lid == 0u) {
      fl_o[0] = vec4(select(0.0, f32(width), aligned), f32(count), 0.0, 0.0);
    }
    return;
  }
  let h4 = p.head_dim / 4u;
  let ch4 = p.ch / 4u;
  let s4 = p.stride / 4u;
  let vs4 = p.v_stride / 4u;
  let vo4 = p.v_offset / 4u;
  let q0 = wg.x * 32u;
  let base_r = wg.z * p.t;
  let head4 = wg.y * h4;
  let r0 = 2u * l.y;
  let row_base = sg_lane & ~7u;
  // Hoist up to 64 columns of q per query pair into 8 u32 registers per lane.
  let qc0 = load_q_chunk(0u, q0 + r0, base_r, h4, s4, head4, l.x);
  let qc1 = load_q_chunk(8u, q0 + r0, base_r, h4, s4, head4, l.x);
  let keys = 4u * l.x + vec4(0u, 1u, 2u, 3u);
  let ls = p.scale * 1.4426950408889634;
  let kr_off = 4u * (lid % 8u);
  let kc = lid / 8u;
  let k_lane = lid % 8u;
  var m = vec2(-3.0e38);
  var sum = vec2(0.0);
  var oa0 = vec4(0.0);
  var ob0 = vec4(0.0);
  var oa1 = vec4(0.0);
  var ob1 = vec4(0.0);
  for (var j0 = 0u; j0 < p.t; j0 += 32u) {
    let r = j0 + kr_off;
    var k0 = vec4(0.0);
    var k1 = vec4(0.0);
    var k2 = vec4(0.0);
    var k3 = vec4(0.0);
    if (kc < h4) {
      if (r < p.t) { k0 = fl_qk[(base_r + r) * s4 + ch4 + head4 + kc]; }
      if (r + 1u < p.t) { k1 = fl_qk[(base_r + r + 1u) * s4 + ch4 + head4 + kc]; }
      if (r + 2u < p.t) { k2 = fl_qk[(base_r + r + 2u) * s4 + ch4 + head4 + kc]; }
      if (r + 3u < p.t) { k3 = fl_qk[(base_r + r + 3u) * s4 + ch4 + head4 + kc]; }
    }
    let ko = 4u * kc * 8u + k_lane;
    fk[ko] = pack4(vec4(k0.x, k1.x, k2.x, k3.x));
    fk[ko + 8u] = pack4(vec4(k0.y, k1.y, k2.y, k3.y));
    fk[ko + 16u] = pack4(vec4(k0.z, k1.z, k2.z, k3.z));
    fk[ko + 24u] = pack4(vec4(k0.w, k1.w, k2.w, k3.w));
    workgroupBarrier();
    let p0 = score_chunk(qc0, 0u, row_base, l.x);
    var s0 = p0[0];
    var s1 = p0[1];
    if (h4 > 8u) {
      let p1 = score_chunk(qc1, 32u, row_base, l.x);
      s0 += p1[0];
      s1 += p1[1];
    }
    let valid = keys < vec4(p.t - j0);
    let x0 = select(vec4(-3.0e38), s0 * ls, valid);
    let x1 = select(vec4(-3.0e38), s1 * ls, valid);
    let sm = online_softmax_exp2(m, sum, x0, x1);
    m = sm.m;
    sum = sm.sum;
    oa0 *= sm.alpha.x;
    ob0 *= sm.alpha.x;
    oa1 *= sm.alpha.y;
    ob1 *= sm.alpha.y;
    store_fp(l.x, l.y, sm.e0, sm.e1);
    workgroupBarrier();
    for (var e = lid; e < 512u; e += 128u) {
      let vr = e / 16u;
      let vc = e % 16u;
      var x = vec4(0.0);
      if (j0 + vr < p.t && vc < h4) {
        x = fl_v[(base_r + j0 + vr) * vs4 + vo4 + head4 + vc];
      }
      fk[e] = pack4(x);
    }
    workgroupBarrier();
    let dv = pv_acc32(l.x, l.y);
    oa0 += dv.a0;
    ob0 += dv.b0;
    oa1 += dv.a1;
    ob1 += dv.b1;
    if (j0 + 32u < p.t) {
      workgroupBarrier();
    }
  }
  let inv = 1.0 / sum_lanes(sum);
  let o = (base_r + q0 + r0) * ch4 + head4;
  if (q0 + r0 < p.t) {
    if (l.x < h4) {
      fl_o[o + l.x] = oa0 * inv.x;
    }
    if (8u + l.x < h4) {
      fl_o[o + 8u + l.x] = ob0 * inv.x;
    }
  }
  if (q0 + r0 + 1u < p.t) {
    if (l.x < h4) {
      fl_o[o + ch4 + l.x] = oa1 * inv.y;
    }
    if (8u + l.x < h4) {
      fl_o[o + ch4 + 8u + l.x] = ob1 * inv.y;
    }
  }
}

// @section relative_f16
// Relative-position attention with f16-packed shared tiles, base-2 exponential, and subgroup
// reductions across the 8 key-lanes per query pair. A dispatch with t == 0 is a probe: it writes
// the subgroup size and count to the first two floats of o.

// The chunk's k as [column][key quad] packed as 4xf16.
var<workgroup> rk: array<vec2<u32>, 256>;
// The chunk's 64 rows of positions as [column][row quad] packed as 2x(2xf16); later reused for
// half a block of v (64 columns packed as [key][column quad]).
var<workgroup> rr2: array<vec2<u32>, 512>;
// Exponentiated block probabilities P[32 keys][16 query pairs].
var<workgroup> fp: array<vec2<f32>, 512>;

// Four scalar columns of (q + u, q + v) for one query pair, packed as 4xf16 per column.
struct Q4 {
  x: vec2<u32>,
  y: vec2<u32>,
  z: vec2<u32>,
  w: vec2<u32>,
}

fn load_q(c0: u32, r: u32, h4: u32, s4: u32, ch4: u32, head4: u32, lx: u32) -> Q4 {
  let c = c0 + lx;
  var u0 = vec4(0.0);
  var u1 = vec4(0.0);
  var v0 = vec4(0.0);
  var v1 = vec4(0.0);
  if (c < h4) {
    if (r < p.t) {
      u0 = rl_qk[r * s4 + head4 + c];
      v0 = rl_qk[r * s4 + 3u * ch4 + head4 + c];
    }
    if (r + 1u < p.t) {
      u1 = rl_qk[(r + 1u) * s4 + head4 + c];
      v1 = rl_qk[(r + 1u) * s4 + 3u * ch4 + head4 + c];
    }
  }
  return Q4(
    pack4(vec4(u0.x, u1.x, v0.x, v1.x)),
    pack4(vec4(u0.y, u1.y, v0.y, v1.y)),
    pack4(vec4(u0.z, u1.z, v0.z, v1.z)),
    pack4(vec4(u0.w, u1.w, v0.w, v1.w)),
  );
}

// Stages columns 64*half.. of v for keys j0.. into rr2 (dead after the QK loop).
fn stage_v(half: u32, j0: u32, head4: u32, lid: u32) {
  for (var e = lid; e < 512u; e += 128u) {
    let r = e / 16u;
    let c = 16u * half + e % 16u;
    var x = vec4(0.0);
    if (j0 + r < p.t && c < p.head_dim / 4u) {
      x = rl_v[(j0 + r) * p.v_stride / 4u + p.v_offset / 4u + head4 + c];
    }
    rr2[e] = pack4(x);
  }
  workgroupBarrier();
}

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
  @builtin(subgroup_invocation_id) sg_lane: u32,
  @builtin(subgroup_size) width: u32,
  @builtin(num_subgroups) count: u32,
) {
  let l = vec2(lid & 7u, lid >> 3u);
  if (p.t == 0u) {
    let aligned = subgroupAll((sg_lane & 7u) == l.x && subgroupShuffle(l.y, sg_lane & ~7u) == l.y);
    if (lid == 0u) {
      rl_o[0] = vec4(select(0.0, f32(width), aligned), f32(count), 0.0, 0.0);
    }
    return;
  }
  let h4 = p.head_dim / 4u;
  let ch4 = p.ch / 4u;
  let s4 = p.stride / 4u;
  let q0 = wg.x * 32u;
  let head4 = wg.y * h4;
  let r0 = 2u * l.y;
  let row_base = sg_lane & ~7u;
  // Hoist (q + u, q + v) into registers once per query tile (head_dim <= 128 -> h4 <= 32).
  let qc0 = load_q(0u, q0 + r0, h4, s4, ch4, head4, l.x);
  let qc1 = load_q(8u, q0 + r0, h4, s4, ch4, head4, l.x);
  let qc2 = load_q(16u, q0 + r0, h4, s4, ch4, head4, l.x);
  let qc3 = load_q(24u, q0 + r0, h4, s4, ch4, head4, l.x);
  let even_y = (l.y & 1u) == 0u;
  let rr_idx = l.x + select(7u, 8u, even_y) - (l.y >> 1u);
  let rr_edge_idx = select(rr_idx + 1u, rr_idx - 1u, even_y);
  let keys = 4u * l.x + vec4(0u, 1u, 2u, 3u);
  let ls = p.scale * 1.4426950408889634;
  var m = vec2(-3.0e38);
  var sum = vec2(0.0);
  var oa0 = vec4(0.0);
  var ob0 = vec4(0.0);
  var oa1 = vec4(0.0);
  var ob1 = vec4(0.0);
  var oc0 = vec4(0.0);
  var od0 = vec4(0.0);
  var oc1 = vec4(0.0);
  var od1 = vec4(0.0);
  for (var j0 = 0u; j0 < p.t; j0 += 32u) {
    let base = i32(j0 + p.t) - i32(q0) - 16;
    var a0 = vec4(0.0);
    var a1 = vec4(0.0);
    var b0 = vec4(0.0);
    var b1 = vec4(0.0);
    for (var c0 = 0u; c0 < h4; c0 += 8u) {
      var qc = qc0;
      if (c0 == 8u) { qc = qc1; }
      else if (c0 == 16u) { qc = qc2; }
      else if (c0 == 24u) { qc = qc3; }
      if (lid < 64u) {
        // Key quad lid % 8, column quad lid / 8.
        let r = j0 + 4u * (lid % 8u);
        let c = c0 + lid / 8u;
        var k: array<vec4<f32>, 4>;
        for (var i = 0u; i < 4u; i++) {
          k[i] = vec4(0.0);
          if (r + i < p.t && c < h4) {
            k[i] = rl_qk[(r + i) * s4 + ch4 + head4 + c];
          }
        }
        let o = 4u * (lid / 8u) * 8u + lid % 8u;
        rk[o] = pack4(vec4(k[0].x, k[1].x, k[2].x, k[3].x));
        rk[o + 8u] = pack4(vec4(k[0].y, k[1].y, k[2].y, k[3].y));
        rk[o + 16u] = pack4(vec4(k[0].z, k[1].z, k[2].z, k[3].z));
        rk[o + 24u] = pack4(vec4(k[0].w, k[1].w, k[2].w, k[3].w));
      }
      {
        // Row quad lid % 16, column quad lid / 16.
        let r = base + 4 * i32(lid % 16u);
        let c = c0 + lid / 16u;
        var x0 = vec4(0.0);
        var y0 = vec4(0.0);
        var x1 = vec4(0.0);
        var y1 = vec4(0.0);
        if (c < h4) {
          if (r >= 0 && u32(r) < 2u * p.t + 15u) {
            x0 = rl_pos[u32(r) * ch4 + head4 + c];
          }
          if (r + 1 >= 0 && u32(r + 1) < 2u * p.t + 15u) {
            y0 = rl_pos[u32(r + 1) * ch4 + head4 + c];
          }
          if (r + 2 >= 0 && u32(r + 2) < 2u * p.t + 15u) {
            x1 = rl_pos[u32(r + 2) * ch4 + head4 + c];
          }
          if (r + 3 >= 0 && u32(r + 3) < 2u * p.t + 15u) {
            y1 = rl_pos[u32(r + 3) * ch4 + head4 + c];
          }
        }
        let o = 4u * (lid / 16u) * 16u + lid % 16u;
        rr2[o] = vec2(pack2x16float(vec2(x0.x, y0.x)), pack2x16float(vec2(x1.x, y1.x)));
        rr2[o + 16u] = vec2(pack2x16float(vec2(x0.y, y0.y)), pack2x16float(vec2(x1.y, y1.y)));
        rr2[o + 32u] = vec2(pack2x16float(vec2(x0.z, y0.z)), pack2x16float(vec2(x1.z, y1.z)));
        rr2[o + 48u] = vec2(pack2x16float(vec2(x0.w, y0.w)), pack2x16float(vec2(x1.w, y1.w)));
      }
      workgroupBarrier();
      for (var col = 0u; col < 8u; col++) {
        let src = row_base + col;
        let qv = array(
          subgroupShuffle(qc.x, src),
          subgroupShuffle(qc.y, src),
          subgroupShuffle(qc.z, src),
          subgroupShuffle(qc.w, src),
        );
        for (var i = 0u; i < 4u; i++) {
          let c = col * 4u + i;
          let q = unpack4(qv[i]);
          let k = unpack4(rk[c * 8u + l.x]);
          let d = rr2[c * 16u + rr_idx];
          let ev = rr2[c * 16u + rr_edge_idx];
          let pa = unpack2x16float(select(d.x, ev.y, even_y));
          let pb = unpack2x16float(select(d.y, d.x, even_y));
          let pc = unpack2x16float(select(ev.x, d.y, even_y));
          a0 += q.x * k;
          a1 += q.y * k;
          b0 += q.z * vec4(pa.y, pb.x, pb.y, pc.x);
          b1 += q.w * vec4(pa.x, pa.y, pb.x, pb.y);
        }
      }
      if (c0 + 8u < h4) {
        workgroupBarrier();
      }
    }
    let valid = keys < vec4(p.t - j0);
    let x0 = select(vec4(-3.0e38), (a0 + b0) * ls, valid);
    let x1 = select(vec4(-3.0e38), (a1 + b1) * ls, valid);
    let sm = online_softmax_exp2(m, sum, x0, x1);
    m = sm.m;
    sum = sm.sum;
    oa0 *= sm.alpha.x;
    ob0 *= sm.alpha.x;
    oc0 *= sm.alpha.x;
    od0 *= sm.alpha.x;
    oa1 *= sm.alpha.y;
    ob1 *= sm.alpha.y;
    oc1 *= sm.alpha.y;
    od1 *= sm.alpha.y;
    store_fp(l.x, l.y, sm.e0, sm.e1);
    workgroupBarrier();
    stage_v(0u, j0, head4, lid);
    let dv0 = pv_acc32(l.x, l.y);
    oa0 += dv0.a0;
    ob0 += dv0.b0;
    oa1 += dv0.a1;
    ob1 += dv0.b1;
    if (p.head_dim > 64u) {
      workgroupBarrier();
      stage_v(1u, j0, head4, lid);
      let dv1 = pv_acc32(l.x, l.y);
      oc0 += dv1.a0;
      od0 += dv1.b0;
      oc1 += dv1.a1;
      od1 += dv1.b1;
    }
    if (j0 + 32u < p.t) {
      workgroupBarrier();
    }
  }
  let inv = 1.0 / sum_lanes(sum);
  let o = (q0 + r0) * ch4 + head4;
  var out = array(oa0 * inv.x, ob0 * inv.x, oc0 * inv.x, od0 * inv.x);
  var out1 = array(oa1 * inv.y, ob1 * inv.y, oc1 * inv.y, od1 * inv.y);
  for (var u = 0u; u < 4u; u++) {
    let c = 8u * u + l.x;
    if (c < h4) {
      if (q0 + r0 < p.t) {
        rl_o[o + c] = out[u];
      }
      if (q0 + r0 + 1u < p.t) {
        rl_o[o + ch4 + c] = out1[u];
      }
    }
  }
}
