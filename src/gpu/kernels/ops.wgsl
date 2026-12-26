// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

// @section flash_causal
// Tiled causal GQA flash attention for LM prefill (`Pass::attend_rows`) on subgroup-aligned GPUs:
// 32 queries × 32 keys per workgroup over `decode.wgsl`'s F16 KV cache, with register-hoisted
// f16-packed queries shared via subgroupShuffle, 8 KiB total LDS (tiled in 64-dim halves for
// head_dim <= 128), exp2 softmax, and 8-lane subgroup reductions.

fn load_q_chunk(c0: u32, r: u32, hd: u32, stride: u32, h_off: u32, lx: u32) -> vec4<u32> {
  let d = 4u * (c0 + lx);
  var x = vec4(0.0);
  var y = vec4(0.0);
  if (d + 3u < hd) {
    if (r < p.rows) {
      let a = r * stride + h_off + d;
      x = vec4(
        to_half(q[a]),
        to_half(q[a + 1u]),
        to_half(q[a + 2u]),
        to_half(q[a + 3u]),
      );
    }
    if (r + 1u < p.rows) {
      let b = (r + 1u) * stride + h_off + d;
      y = vec4(
        to_half(q[b]),
        to_half(q[b + 1u]),
        to_half(q[b + 2u]),
        to_half(q[b + 3u]),
      );
    }
  }
  return pack_q_pair(x, y);
}

fn load_k_half(
  lid: u32,
  k0: u32,
  pairs: u32,
  pair_base: u32,
  j0: u32,
  max_key: u32,
) {
  let kq = lid & 7u;
  let lp0 = lid >> 3u;
  let k_base = j0 + 4u * kq;
  for (var t = 0u; t < 2u; t++) {
    let lp = lp0 + t * 16u;
    let pair = pair_base + lp;
    var w0 = 0u;
    var w1 = 0u;
    var w2 = 0u;
    var w3 = 0u;
    if (pair < pairs) {
      let at = p.kv_off + k0 + pair * p.cols + k_base;
      if (k_base < max_key) { w0 = kv[at]; }
      if (k_base + 1u < max_key) { w1 = kv[at + 1u]; }
      if (k_base + 2u < max_key) { w2 = kv[at + 2u]; }
      if (k_base + 3u < max_key) { w3 = kv[at + 3u]; }
    }
    fk[(2u * lp) * 8u + kq] = vec2((w0 & 0xffffu) | (w1 << 16u), (w2 & 0xffffu) | (w3 << 16u));
    fk[(2u * lp + 1u) * 8u + kq] =
      vec2((w0 >> 16u) | (w1 & 0xffff0000u), (w2 >> 16u) | (w3 & 0xffff0000u));
  }
}

fn load_v_half(
  lid: u32,
  v0: u32,
  kv_pairs: u32,
  pairs: u32,
  pair_base: u32,
  j0: u32,
  max_key: u32,
) {
  for (var e = lid; e < 512u; e += 128u) {
    let vr = e / 16u;
    let vc = e % 16u;
    let pi = pair_base + 2u * vc;
    var v = vec2(0u);
    if (j0 + vr < max_key && pi + 1u < pairs) {
      let at = p.kv_off + v0 + (j0 + vr) * kv_pairs + pi;
      v = vec2(kv[at], kv[at + 1u]);
    }
    fk[e] = v;
  }
}

fn store_o4(dst: u32, col: u32, hd: u32, v: vec4<f32>) {
  if (col + 3u < hd) {
    o[dst + col] = v.x;
    o[dst + col + 1u] = v.y;
    o[dst + col + 2u] = v.z;
    o[dst + col + 3u] = v.w;
  }
}

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(subgroup_id) sg_id: u32,
  @builtin(subgroup_invocation_id) sg_lane: u32,
  @builtin(subgroup_size) sg_size: u32,
) {
  let lid = sg_id * sg_size + sg_lane;
  let heads = shape_heads(p.shape);
  let group = max(shape_group(p.shape), 1u);
  let hd = shape_hd(p.shape);
  let pairs = hd / 2u;
  let h4 = hd / 4u;
  let q0 = wg.x * 32u;
  let h = wg.y;
  let kvh = h / group;
  let k0 = kvh * pairs * p.cols;
  let kv_pairs = (heads / group) * pairs;
  let v0 = kv_pairs * p.cols + kvh * pairs;
  let h_off = h * hd;

  let lx = lid & 7u;
  let ly = lid >> 3u;
  let r0 = 2u * ly;
  let row_base = sg_lane & ~7u;

  let qc0 = load_q_chunk(0u, q0 + r0, hd, p.stride, h_off, lx);
  let qc1 = load_q_chunk(8u, q0 + r0, hd, p.stride, h_off, lx);
  var qc2 = vec4(0u);
  var qc3 = vec4(0u);
  if (h4 > 16u) {
    qc2 = load_q_chunk(16u, q0 + r0, hd, p.stride, h_off, lx);
  }
  if (h4 > 24u) {
    qc3 = load_q_chunk(24u, q0 + r0, hd, p.stride, h_off, lx);
  }

  let qa_pos = p.pos + q0 + r0;
  let qb_pos = qa_pos + 1u;
  let max_key = min(p.pos + p.rows, p.pos + q0 + 32u);
  let key_offs = 4u * lx + vec4(0u, 1u, 2u, 3u);
  let ls = p.scale * 1.4426950408889634;

  var m = vec2(-3.0e38);
  var sum = vec2(0.0);
  var oa0 = vec4(0.0);
  var ob0 = vec4(0.0);
  var oa1 = vec4(0.0);
  var ob1 = vec4(0.0);
  var oa2 = vec4(0.0);
  var ob2 = vec4(0.0);
  var oa3 = vec4(0.0);
  var ob3 = vec4(0.0);

  for (var j0 = 0u; j0 < max_key; j0 += 32u) {
    load_k_half(lid, k0, pairs, 0u, j0, max_key);
    workgroupBarrier();
    let p0 = score_chunk(qc0, 0u, row_base, lx);
    var s0 = p0[0];
    var s1 = p0[1];
    if (h4 > 8u) {
      let p1 = score_chunk(qc1, 32u, row_base, lx);
      s0 += p1[0];
      s1 += p1[1];
    }
    if (h4 > 16u) {
      workgroupBarrier();
      load_k_half(lid, k0, pairs, 32u, j0, max_key);
      workgroupBarrier();
      let p2 = score_chunk(qc2, 0u, row_base, lx);
      s0 += p2[0];
      s1 += p2[1];
      if (h4 > 24u) {
        let p3 = score_chunk(qc3, 32u, row_base, lx);
        s0 += p3[0];
        s1 += p3[1];
      }
    }

    let keys = vec4(j0) + key_offs;
    let mask_a = (keys <= vec4(qa_pos)) & (keys < vec4(max_key));
    let mask_b = (keys <= vec4(qb_pos)) & (keys < vec4(max_key));
    let x0 = select(vec4(-3.0e38), s0 * ls, mask_a);
    let x1 = select(vec4(-3.0e38), s1 * ls, mask_b);
    let row_max = vec2(vec4_max(x0), vec4_max(x1));
    let top = max(m, max_lanes(row_max));
    let alpha = select(vec2(1.0), exp2(m - top), top > m);
    m = top;
    let e0 = select(vec4(0.0), exp2(x0 - top.x), mask_a);
    let e1 = select(vec4(0.0), exp2(x1 - top.y), mask_b);
    sum = sum * alpha + vec2(dot(e0, vec4(1.0)), dot(e1, vec4(1.0)));

    oa0 *= alpha.x;
    ob0 *= alpha.x;
    oa1 *= alpha.y;
    ob1 *= alpha.y;
    if (h4 > 16u) {
      oa2 *= alpha.x;
      ob2 *= alpha.x;
      oa3 *= alpha.y;
      ob3 *= alpha.y;
    }

    store_fp(lx, ly, e0, e1);
    workgroupBarrier();

    let n_keys = min(32u, max_key - j0);
    load_v_half(lid, v0, kv_pairs, pairs, 0u, j0, max_key);
    workgroupBarrier();
    let dv0 = pv_acc_fk(n_keys, lx, ly);
    oa0 += dv0.a0;
    ob0 += dv0.b0;
    oa1 += dv0.a1;
    ob1 += dv0.b1;
    if (h4 > 16u) {
      workgroupBarrier();
      load_v_half(lid, v0, kv_pairs, pairs, 32u, j0, max_key);
      workgroupBarrier();
      let dv1 = pv_acc_fk(n_keys, lx, ly);
      oa2 += dv1.a0;
      ob2 += dv1.b0;
      oa3 += dv1.a1;
      ob3 += dv1.b1;
    }
    if (j0 + 32u < max_key) {
      workgroupBarrier();
    }
  }

  let sl = sum_lanes(sum);
  let inv = vec2(select(0.0, 1.0 / sl.x, sl.x > 0.0), select(0.0, 1.0 / sl.y, sl.y > 0.0));
  let c0 = 4u * lx;
  if (q0 + r0 < p.rows) {
    let dst = (q0 + r0) * heads * hd + h_off;
    store_o4(dst, c0, hd, oa0 * inv.x);
    store_o4(dst, c0 + 32u, hd, ob0 * inv.x);
    store_o4(dst, c0 + 64u, hd, oa2 * inv.x);
    store_o4(dst, c0 + 96u, hd, ob2 * inv.x);
  }
  if (q0 + r0 + 1u < p.rows) {
    let dst = (q0 + r0 + 1u) * heads * hd + h_off;
    store_o4(dst, c0, hd, oa1 * inv.y);
    store_o4(dst, c0 + 32u, hd, ob1 * inv.y);
    store_o4(dst, c0 + 64u, hd, oa3 * inv.y);
    store_o4(dst, c0 + 96u, hd, ob3 * inv.y);
  }
}

// @section softmax
// Softmax of each row of s [heads][t][t] in place (see attention.wgsl).

// One workgroup per row (query wg.x, head wg.y).
@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let base = (wg.y * p.t + wg.x) * p.t;
  var mx = -3.0e38;
  for (var j = lid; j < p.t; j += 256u) {
    mx = max(mx, s[base + j]);
  }
  mx = reduce(mx, lid, true);
  var sum = 0.0;
  for (var j = lid; j < p.t; j += 256u) {
    let e = exp(s[base + j] - mx);
    s[base + j] = e;
    sum += e;
  }
  let inv = 1.0 / reduce(sum, lid, false);
  for (var j = lid; j < p.t; j += 256u) {
    s[base + j] *= inv;
  }
}

// @section layer_norm
// LayerNorm (eps in p.scale) of row t, one workgroup per row. With head_dim > 0 it also writes the
// normalized row with rotary embedding: NEOX split-half rotation inside each head, using a
// [t][cos | sin] table of head_dim / 2 frequencies each.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let t = wg.x;
  let base = t * p.ch;
  var s = 0.0;
  for (var i = lid; i < p.ch; i += 256u) {
    s += norm_x[base + i];
  }
  let mean = reduce(s, lid, false) / f32(p.ch);
  var q = 0.0;
  for (var i = lid; i < p.ch; i += 256u) {
    let d = norm_x[base + i] - mean;
    q += d * d;
  }
  let st = vec2(mean, inverseSqrt(reduce(q, lid, false) / f32(p.ch) + p.scale));
  for (var i = lid; i < p.ch; i += 256u) {
    let v = normalized(t, i, st);
    norm_y[base + i] = v;
    if (p.head_dim != 0u) {
      row[i] = v;
    }
  }
  // Before the return: FXC (DX12) rejects a barrier after a return under a loop it deems varying.
  workgroupBarrier();
  if (p.head_dim == 0u) {
    return;
  }
  let half = p.head_dim / 2u;
  for (var i = lid; i < p.ch; i += 256u) {
    let d = i % p.head_dim;
    let f = d % half;
    let cs = rope[t * p.head_dim + f];
    let sn = rope[t * p.head_dim + half + f];
    var v: f32;
    if (d < half) {
      v = rope_rot(row[i], row[i + half], cs, sn).x;
    } else {
      v = rope_rot(row[i - half], row[i], cs, sn).y;
    }
    norm_yr[base + i] = v;
  }
}

// @section layer_norm_fast
// Subgroup LayerNorm, four rows per workgroup (one 32-lane subgroup per row). The rotary output
// recomputes the normalized partner element instead of exchanging it. A dispatch with t == 0 is a
// probe: it writes the subgroup size and count to the first two floats of the output.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lane: u32,
  @builtin(subgroup_id) sg: u32,
  @builtin(subgroup_invocation_id) sl: u32,
  @builtin(subgroup_size) width: u32,
  @builtin(num_subgroups) count: u32,
) {
  if (p.t == 0u) {
    if (lane == 0u) {
      norm_y[0] = f32(width);
      norm_y[1] = f32(count);
    }
    return;
  }
  // Rows past the end compute on the last row and skip the stores.
  let r = wg.x * 4u + sg;
  let t = min(r, p.t - 1u);
  var s = 0.0;
  for (var i = sl; i < p.ch; i += 32u) {
    s += norm_x[t * p.ch + i];
  }
  let mean = subgroupAdd(s) / f32(p.ch);
  var q = 0.0;
  for (var i = sl; i < p.ch; i += 32u) {
    let d = norm_x[t * p.ch + i] - mean;
    q += d * d;
  }
  let st = vec2(mean, inverseSqrt(subgroupAdd(q) / f32(p.ch) + p.scale));
  if (r >= p.t) {
    return;
  }
  for (var i = sl; i < p.ch; i += 32u) {
    norm_y[t * p.ch + i] = normalized(t, i, st);
  }
  if (p.head_dim == 0u) {
    return;
  }
  let half = p.head_dim / 2u;
  for (var i = sl; i < p.ch; i += 32u) {
    let d = i % p.head_dim;
    let f = d % half;
    let cs = rope[t * p.head_dim + f];
    let sn = rope[t * p.head_dim + half + f];
    var vr: f32;
    if (d < half) {
      vr = rope_rot(normalized(t, i, st), normalized(t, i + half, st), cs, sn).x;
    } else {
      vr = rope_rot(normalized(t, i - half, st), normalized(t, i, st), cs, sn).y;
    }
    norm_yr[t * p.ch + i] = vr;
  }
}

// @section rotary
// Rotary embedding in place over rows x [t][ch]: in the first p.heads heads, for 2i < p.rot,
// the pair (2i, 2i + 1) (GPT-J, `GGML_ROPE_TYPE_NORMAL`), or with p.neox = 1 the pair
// (i, i + p.rot / 2) (GPT-NeoX), rotates by row r's position p.pos + r, from a table of
// p.rot / 2 cosines, then sines, per position.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let half = p.rot / 2u;
  let e = wg.x * 256u + lid;
  if (e >= p.heads * half) {
    return;
  }
  let i = e % half;
  let neox = p.neox == 1u;
  let o = wg.y * p.ch + e / half * p.head_dim + select(2u * i, i, neox);
  let o2 = o + select(1u, half, neox);
  let row = (p.pos + wg.y) * p.rot;
  let r = rope_rot(rp_x[o], rp_x[o2], rp_table[row + i], rp_table[row + half + i]);
  rp_x[o] = r.x;
  rp_x[o2] = r.y;
}

// @section group_norm
// GroupNorm with one group, in place over x [t][ch] as one workgroup: the mean and variance of all
// t·ch values, then (x − mean)/√(var + eps) · w[c] + b[c], eps in p.eps.

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) lid: u32) {
  let n = p.t * p.ch;
  var s = 0.0;
  for (var i = lid; i < n; i += 256u) {
    s += gn_x[i];
  }
  let mean = reduce(s, lid, false) / f32(n);
  var q = 0.0;
  for (var i = lid; i < n; i += 256u) {
    let d = gn_x[i] - mean;
    q += d * d;
  }
  let rstd = 1.0 / sqrt(reduce(q, lid, false) / f32(n) + p.eps);
  for (var i = lid; i < n; i += 256u) {
    gn_x[i] = (gn_x[i] - mean) * rstd * gn_w[i % p.ch] + gn_b[i % p.ch];
  }
}

// @section swiglu
// SwiGLU in place over one row h [x | gate] of 2·ch: h[c] = SiLU(gate[c]) · x[c].

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let c = id.x;
  if (c < p.ch) {
    sw_h[c] = silu(sw_h[p.ch + c]) * sw_h[c];
  }
}

// @section relu
// ReLU in place over x[0..p.n].

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < p.n) {
    rl_x[id.x] = max(rl_x[id.x], 0.0);
  }
}

// @section argmax
// The index of the largest of x[p.offset..p.offset + p.t], the lowest one on a tie, as the bits of
// am_out[p.out_idx]: one pass keeping the first of each thread's largest over 4 loads at a time in
// index order.

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) lid: u32) {
  var mx = -3.0e38;
  var at = 0u;
  let base = p.offset;
  for (var i = lid; i < p.t; i += 1024u) {
    // Loads past the end read the last value, skipped below.
    let e = p.t - 1u;
    let v = vec4(
      am_x[base + i],
      am_x[base + min(i + 256u, e)],
      am_x[base + min(i + 512u, e)],
      am_x[base + min(i + 768u, e)],
    );
    for (var k = 0u; k < 4u; k++) {
      let j = i + 256u * k;
      if (j < p.t && v[k] > mx) {
        mx = v[k];
        at = j;
      }
    }
  }
  let m = reduce(mx, lid, true);
  let first = reduce(select(-3.0e38, -f32(at), mx == m), lid, true);
  if (lid == 0u) {
    am_out[p.out_idx] = u32(-first);
  }
}

// @section argmax_part
// Stage 1 of two-stage parallel argmax for large vocabularies (n > 4096): 64 workgroups read x
// once in parallel and emit (max_value_bits, lowest_index) pairs for argmax_merge.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  argmax_scan(p.offset, wg.x * 256u + lid, 64u * 256u, lid);
  if (lid == 0u) {
    am_out[2u * wg.x] = bitcast<u32>(am_v[0]);
    am_out[2u * wg.x + 1u] = am_i[0];
  }
}

// @section argmax_merge
// Stage 2 of two-stage parallel argmax: reduces the 64 (max_value_bits, lowest_index) pairs into
// am_out[p.out_idx].

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) lid: u32) {
  am_v[lid] = bitcast<f32>(amm_part[2u * lid]);
  am_i[lid] = amm_part[2u * lid + 1u];
  workgroupBarrier();
  for (var h = 32u; h > 0u; h >>= 1u) {
    argmax_step(lid, h);
    workgroupBarrier();
  }
  if (lid == 0u) {
    am_out[p.out_idx] = select(0u, am_i[0], am_i[0] != 0xffffffffu);
  }
}

// @section argmax_rows
// One workgroup per row: argmax over am_x[row * p.stride .. + p.t] into am_out[row] as u32 bits,
// with lowest-index tie-breaking. Grid: (rows, 1, 1).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  argmax_scan(wg.x * p.stride, lid, 256u, lid);
  if (lid == 0u) {
    am_out[wg.x] = select(0u, am_i[0], am_i[0] != 0xffffffffu);
  }
}

// @section mark
// Writes the call's number p.call to slot p.slot of mk_marks once mk_after (bound only to order
// this after its last writer) is written: proof that a submission ran to its end.

@compute @workgroup_size(WG)
fn main() {
  mk_marks[p.slot] = p.call | (bitcast<u32>(mk_after[0]) & 0u);
}

// @section copy_cols
// Copies `p.cols` floats per row from `cc_src` (stride `p.src_stride`) into `cc_dst`
// (stride `p.dst_stride`, column offset `p.dst_off`) for `p.rows` rows.

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let col = id.x;
  let row = id.y;
  if (col >= p.cols || row >= p.rows) {
    return;
  }
  cc_dst[row * p.dst_stride + p.dst_off + col] = cc_src[row * p.src_stride + col];
}
