// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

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

// @section fddt
// Frame-level Diarization Dependent Transformation (FDDT): diagonal affine per STNO channel
// (silence, target, non-target, overlap) mixed by fddt_m [4][t] into fddt_x [t][ch] in place.
// Grid: (ceil(ch / 256), t, 1).

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let c = id.x;
  let t = id.y;
  if (c >= p.ch || t >= p.t) {
    return;
  }
  let idx = t * p.ch + c;
  let x = fddt_x[idx];
  let y = fddt_m[t] * (x * fddt_w[c] + fddt_b[c])
    + fddt_m[p.t + t] * (x * fddt_w[p.ch + c] + fddt_b[p.ch + c])
    + fddt_m[2u * p.t + t] * (x * fddt_w[2u * p.ch + c] + fddt_b[2u * p.ch + c])
    + fddt_m[3u * p.t + t] * (x * fddt_w[3u * p.ch + c] + fddt_b[3u * p.ch + c]);
  fddt_x[idx] = y;
}

// @section fddt4
// Vectorized FDDT for `ch % 4 == 0`: each thread holds w[0..4][c4] and b[0..4][c4] in registers
// across 2 consecutive frames, issuing vec4 loads/stores while keeping VGPR pressure low.
// Grid: (ceil((ch / 4) / 64), ceil(t / 2), 1).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let ch4 = p.ch >> 2u;
  let c4 = wg.x * 64u + lid;
  if (c4 >= ch4) {
    return;
  }
  let w0 = fddt_w4[c4];
  let w1 = fddt_w4[ch4 + c4];
  let w2 = fddt_w4[2u * ch4 + c4];
  let w3 = fddt_w4[3u * ch4 + c4];
  let b0 = fddt_b4[c4];
  let b1 = fddt_b4[ch4 + c4];
  let b2 = fddt_b4[2u * ch4 + c4];
  let b3 = fddt_b4[3u * ch4 + c4];
  let t0 = wg.y * 2u;
  let t_end = min(t0 + 2u, p.t);
  for (var t = t0; t < t_end; t++) {
    let m0 = fddt_m[t];
    let m1 = fddt_m[p.t + t];
    let m2 = fddt_m[2u * p.t + t];
    let m3 = fddt_m[3u * p.t + t];
    let ws = m0 * w0 + m1 * w1 + m2 * w2 + m3 * w3;
    let bs = m0 * b0 + m1 * b1 + m2 * b2 + m3 * b3;
    let idx = t * ch4 + c4;
    fddt_x4[idx] = fddt_x4[idx] * ws + bs;
  }
}

// @section add_inplace
// Elementwise residual add over [t][ch] rows: add_dst[idx] += add_src[idx].
// Grid: (ceil(ch / 256), t, 1).

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let c = id.x;
  let t = id.y;
  if (c >= p.ch || t >= p.t) {
    return;
  }
  let idx = t * p.ch + c;
  add_dst[idx] += add_src[idx];
}

// @section causal_conv2d
// Causal 3x3 stride-2 Conv2D (left pad 2, right pad 1, out = floor(in / 2) + 1) for Parakeet
// streaming subsampling. `p.kernel == 1` selects single-channel input (`conv0`); otherwise
// depthwise over `p.ch` channels. `p.layer_norm == 1` applies ReLU.
// Params: t=in_t, ch=ch, head_dim=in_f, kernel=is_conv0, layer_norm=relu, stride=out_t, pad=out_f.
// Grid: (out_f, out_t, 1).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let fo = wg.x;
  let to = wg.y;
  if (fo >= p.pad || to >= p.stride) {
    return;
  }
  let in_t = i32(p.t);
  let in_f = i32(p.head_dim);
  for (var c = lid; c < p.ch; c += 256u) {
    var acc = cc2_b[c];
    for (var i = 0u; i < 3u; i++) {
      let ti = i32(2u * to + i) - 2;
      if (ti >= 0 && ti < in_t) {
        for (var j = 0u; j < 3u; j++) {
          let fi = i32(2u * fo + j) - 2;
          if (fi >= 0 && fi < in_f) {
            let tap = i * 3u + j;
            var xv = 0.0;
            if (p.kernel != 0u) {
              xv = cc2_x[u32(ti) * p.head_dim + u32(fi)];
            } else {
              xv = cc2_x[(u32(ti) * p.head_dim + u32(fi)) * p.ch + c];
            }
            acc += cc2_w[tap * p.ch + c] * xv;
          }
        }
      }
    }
    if (p.layer_norm != 0u) {
      acc = max(acc, 0.0);
    }
    cc2_y[(to * p.pad + fo) * p.ch + c] = acc;
  }
}

// @section scale_rows
// Per-frame row scaling: sr_y[t][c] = sr_x[t][c] * sr_m[t].
// Grid: (ceil(ch / 256), t, 1).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c = wg.x * 256u + lid;
  let t = wg.y;
  if (c >= p.ch || t >= p.t) {
    return;
  }
  let idx = t * p.ch + c;
  sr_y[idx] = sr_x[idx] * sr_m[t];
}

// @section causal_conv_glu_p1
// Pass 1 of streaming causal Conformer conv module (portable, FXC-safe): GLU + causal depthwise
// 1D conv + distributed trailing-cache write across (ceil(ch / 64), T_q).

fn ccg_glu(frame: u32, c: u32) -> f32 {
  let base = frame * 2u * p.ch;
  return ccg_h[base + c] / (1.0 + exp(-ccg_h[base + p.ch + c]));
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c = wg.x * 64u + lid;
  let t = wg.y;
  let ch = p.ch;
  if (c >= ch) {
    return;
  }
  let k_pad = p.kernel - 1u;
  let write_cache = t + k_pad >= p.t;
  let dst_row = t + k_pad - p.t;
  var acc = 0.0;
  for (var k = 0u; k < p.kernel; k++) {
    let vidx = t + k;
    var xv = 0.0;
    if (vidx < k_pad) {
      xv = ccg_cache[vidx * ch + c];
    } else {
      xv = ccg_glu(vidx - k_pad, c);
      // Reuse this frame's GLU value for the trailing cache window instead of recomputing it
      // in workgroup 0.
      if (k == k_pad && write_cache) {
        ccg_cache_out_p1[dst_row * ch + c] = xv;
      }
    }
    acc += ccg_w[c * p.kernel + k] * xv;
  }
  ccg_y_p1[t * ch + c] = acc;
  // When t_q < k_pad, row 0 copies the surviving prefix rows straight from ccg_cache.
  if (t == 0u && p.t < k_pad) {
    let keep = k_pad - p.t;
    for (var r = 0u; r < keep; r++) {
      ccg_cache_out_p1[r * ch + c] = ccg_cache[(p.t + r) * ch + c];
    }
  }
}

// @section causal_conv_glu_p2
// Pass 2 of streaming causal Conformer conv module (portable, FXC-safe): in-place LayerNorm
// (eps in p.scale) + SiLU over [T_q][ch] (arbitrary ch, no 1024 cap).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let base = wg.x * p.ch;
  var s = 0.0;
  for (var i = lid; i < p.ch; i += 256u) {
    s += ccg_y_p2[base + i];
  }
  let mean = reduce(s, lid, false) / f32(p.ch);
  var q = 0.0;
  for (var i = lid; i < p.ch; i += 256u) {
    let d = ccg_y_p2[base + i] - mean;
    q += d * d;
  }
  let rstd = inverseSqrt(reduce(q, lid, false) / f32(p.ch) + p.scale);
  for (var i = lid; i < p.ch; i += 256u) {
    ccg_y_p2[base + i] = silu((ccg_y_p2[base + i] - mean) * rstd * ccg_g_p2[i] + ccg_beta_p2[i]);
  }
}

// @section rel_attn_stream
// Streaming Transformer-XL relative-position attention over `[T_cache | T_q]` virtual keys/values.
// `ra_qkv` is `[T_q][4*ch]` (`[q+u | k_new | v_new | q+v]`), `ra_kc`/`ra_vc` are `[T_cache][ch]`,
// `ra_pos` is `[T_cache + 2*T_q - 1][ch]` (row r is rel pos `T_virt - 1 - r`), output `ra_o` is
// `[T_q][ch]`. Params: t=T_q, ch=ch, head_dim=hd, scale=1/sqrt(hd), stride=T_cache, pad=valid_cache.
// Grid: (T_q, heads, 1).

fn ra_key(j: u32, t_cache: u32, col: u32) -> f32 {
  if (j < t_cache) {
    return ra_kc[j * p.ch + col];
  }
  return ra_qkv[(j - t_cache) * 4u * p.ch + p.ch + col];
}

fn ra_val(j: u32, t_cache: u32, col: u32) -> f32 {
  if (j < t_cache) {
    return ra_vc[j * p.ch + col];
  }
  return ra_qkv[(j - t_cache) * 4u * p.ch + 2u * p.ch + col];
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let qi = wg.x;
  let h = wg.y;
  let hd = p.head_dim;
  let t_cache = p.stride;
  let t_virt = t_cache + p.t;
  let first_valid = t_cache - p.pad;
  let h_off = h * hd;
  let q_base = qi * 4u * p.ch;
  let p_base = (p.t - 1u - qi) * p.ch + h_off;
  let ls = p.scale * 1.4426950408889634;

  // Fast tiled path for head_dim <= 128: one thread per column keeps q+u, q+v, and acc in
  // registers, skips invalid cache prefix keys, and reduces 8 keys per 3 barriers using disjoint
  // row[0..1024] -> red[0..128] -> red[128..136] stages (FXC-safe, zero subgroup ops).
  if (hd <= 128u) {
    let in_hd = lid < hd;
    var qu = 0.0;
    var qv = 0.0;
    if (in_hd) {
      qu = ra_qkv[q_base + h_off + lid];
      qv = ra_qkv[q_base + 3u * p.ch + h_off + lid];
    }
    var m = -3.0e38;
    var denom = 0.0;
    var acc = 0.0;
    for (var j0 = first_valid; j0 < t_virt; j0 += 8u) {
      for (var k = 0u; k < 8u; k++) {
        let j = j0 + k;
        var d = 0.0;
        if (j < t_virt && in_hd) {
          d = qu * ra_key(j, t_cache, h_off + lid) + qv * ra_pos[p_base + j * p.ch + lid];
        }
        row[k * 128u + lid] = d;
      }
      workgroupBarrier();
      let rb = (lid >> 4u) * 128u + (lid & 15u) * 8u;
      red[lid] = ((row[rb] + row[rb + 1u]) + (row[rb + 2u] + row[rb + 3u]))
        + ((row[rb + 4u] + row[rb + 5u]) + (row[rb + 6u] + row[rb + 7u]));
      workgroupBarrier();
      if (lid < 8u) {
        let sb = lid * 16u;
        var s = 0.0;
        for (var i = 0u; i < 16u; i++) {
          s += red[sb + i];
        }
        red[128u + lid] = s * ls;
      }
      workgroupBarrier();
      let n_k = min(8u, t_virt - j0);
      var nm = m;
      for (var k = 0u; k < n_k; k++) {
        nm = max(nm, red[128u + k]);
      }
      let alpha = select(0.0, exp2(m - nm), denom > 0.0);
      m = nm;
      denom *= alpha;
      if (in_hd) {
        acc *= alpha;
      }
      for (var k = 0u; k < n_k; k++) {
        let beta = exp2(red[128u + k] - nm);
        denom += beta;
        if (in_hd) {
          acc += beta * ra_val(j0 + k, t_cache, h_off + lid);
        }
      }
    }
    if (in_hd && denom > 0.0) {
      ra_o[qi * p.ch + h_off + lid] = acc / denom;
    }
  } else {
    // Fallback for head_dim > 128 (up to 512): stage q+u and q+v in row[] and reduce per key.
    for (var c = lid; c < hd; c += 128u) {
      row[c] = ra_qkv[q_base + h_off + c];
      row[hd + c] = ra_qkv[q_base + 3u * p.ch + h_off + c];
    }
    workgroupBarrier();
    var m = -3.0e38;
    var denom = 0.0;
    var acc0 = 0.0;
    var acc1 = 0.0;
    for (var j = first_valid; j < t_virt; j++) {
      var dot = 0.0;
      let pr = p_base + j * p.ch;
      for (var c = lid; c < hd; c += 128u) {
        dot += row[c] * ra_key(j, t_cache, h_off + c) + row[hd + c] * ra_pos[pr + c];
      }
      red[lid] = dot;
      workgroupBarrier();
      for (var st = 64u; st > 0u; st >>= 1u) {
        if (lid < st) {
          red[lid] += red[lid + st];
        }
        workgroupBarrier();
      }
      let score = red[0] * ls;
      let nm = max(m, score);
      let alpha = select(0.0, exp2(m - nm), denom > 0.0);
      let beta = exp2(score - nm);
      denom = denom * alpha + beta;
      m = nm;
      if (lid < hd) {
        acc0 = acc0 * alpha + beta * ra_val(j, t_cache, h_off + lid);
      }
      if (lid + 128u < hd) {
        acc1 = acc1 * alpha + beta * ra_val(j, t_cache, h_off + lid + 128u);
      }
      workgroupBarrier();
    }
    if (denom > 0.0) {
      if (lid < hd) {
        ra_o[qi * p.ch + h_off + lid] = acc0 / denom;
      }
      if (lid + 128u < hd) {
        ra_o[qi * p.ch + h_off + lid + 128u] = acc1 / denom;
      }
    }
  }
}

// @section rel_attn_stream_sg
// Subgroup fast path for `Pass::rel_attn_stream` at head_dim = 128: two queries per 64-thread
// workgroup (one query per 32 lanes, vec4<f32> per lane), 2-key unrolled online exp2 softmax,
// zero workgroup barriers, zero LDS. Works identically on Wave32 (e.g. RADV cswave32) and Wave64.
// A dispatch with t == 0 is a probe: it writes (subgroup_size, num_subgroups) to ra_o[0].xy.

struct Kv4 {
  k: vec4<f32>,
  v: vec4<f32>,
}

fn load_kv4(j: u32, t_cache: u32, ch4: u32, h4: u32, sl: u32) -> Kv4 {
  if (j < t_cache) {
    let off = j * ch4 + h4 + sl;
    return Kv4(ra_kc[off], ra_vc[off]);
  }
  let off = (j - t_cache) * 4u * ch4 + h4 + sl;
  return Kv4(ra_qkv[off + ch4], ra_qkv[off + 2u * ch4]);
}

fn sum32(v: f32) -> f32 {
  var r = v + subgroupShuffleXor(v, 1u);
  r += subgroupShuffleXor(r, 2u);
  r += subgroupShuffleXor(r, 4u);
  r += subgroupShuffleXor(r, 8u);
  return r + subgroupShuffleXor(r, 16u);
}

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
  @builtin(subgroup_invocation_id) sg_lane: u32,
  @builtin(subgroup_size) width: u32,
  @builtin(num_subgroups) count: u32,
) {
  let half = lid >> 5u;
  let sl = lid & 31u;
  if (p.t == 0u) {
    let aligned = subgroupAll((sg_lane & 31u) == sl && subgroupShuffle(half, sg_lane & ~31u) == half);
    if (lid == 0u) {
      ra_o[0] = vec4(select(0.0, f32(width), aligned), f32(count), 0.0, 0.0);
    }
    return;
  }
  let qi = wg.x * 2u + half;
  if (qi >= p.t) {
    return;
  }
  let h = wg.y;
  let ch4 = p.ch >> 2u;
  let h4 = h * 32u;
  let t_cache = p.stride;
  let t_virt = t_cache + p.t;
  let first_valid = t_cache - p.pad;
  let q_base = qi * 4u * ch4 + h4;
  let p_base = (p.t - 1u - qi) * ch4 + h4;
  let ls = p.scale * 1.4426950408889634;
  let qu = ra_qkv[q_base + sl];
  let qv = ra_qkv[q_base + 3u * ch4 + sl];
  var m = -3.0e38;
  var denom = 0.0;
  var acc = vec4(0.0);
  var j = first_valid;
  for (; j + 1u < t_virt; j += 2u) {
    let j1 = j + 1u;
    let kv0 = load_kv4(j, t_cache, ch4, h4, sl);
    let kv1 = load_kv4(j1, t_cache, ch4, h4, sl);
    let d0 = dot(qu, kv0.k) + dot(qv, ra_pos[p_base + j * ch4 + sl]);
    let d1 = dot(qu, kv1.k) + dot(qv, ra_pos[p_base + j1 * ch4 + sl]);
    let s0 = sum32(d0) * ls;
    let s1 = sum32(d1) * ls;
    let nm = max(m, max(s0, s1));
    let alpha = select(0.0, exp2(m - nm), denom > 0.0);
    let e0 = exp2(s0 - nm);
    let e1 = exp2(s1 - nm);
    denom = denom * alpha + e0 + e1;
    m = nm;
    acc = acc * alpha + e0 * kv0.v + e1 * kv1.v;
  }
  if (j < t_virt) {
    let kv = load_kv4(j, t_cache, ch4, h4, sl);
    let d = dot(qu, kv.k) + dot(qv, ra_pos[p_base + j * ch4 + sl]);
    let score = sum32(d) * ls;
    let nm = max(m, score);
    let alpha = select(0.0, exp2(m - nm), denom > 0.0);
    let beta = exp2(score - nm);
    denom = denom * alpha + beta;
    m = nm;
    acc = acc * alpha + beta * kv.v;
  }
  if (denom > 0.0) {
    ra_o[qi * ch4 + h4 + sl] = acc / denom;
  }
}

// @section shift_kv_cache
// Shifts rolling K/V caches `[t_cache][ch]` left by `append = min(t_q, t_cache)` and appends the
// newest `append` rows of K (col offset `ch`) and V (col offset `2*ch`) from `sk_qkv` `[t_q][4*ch]`
// into distinct temporary buffers `sk_ko`/`sk_vo` `[t_cache][ch]`.
// Params: t=t_q, ch=ch, stride=t_cache.
// Grid: (ceil(ch / 256), t_cache, 1).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c = wg.x * 256u + lid;
  let r = wg.y;
  let t_cache = p.stride;
  if (c >= p.ch || r >= t_cache) {
    return;
  }
  let append = min(p.t, t_cache);
  let keep = t_cache - append;
  let dst = r * p.ch + c;
  if (r < keep) {
    let src = (r + append) * p.ch + c;
    sk_ko[dst] = sk_kc[src];
    sk_vo[dst] = sk_vc[src];
  } else {
    let qi = p.t - append + (r - keep);
    let base = qi * 4u * p.ch;
    sk_ko[dst] = sk_qkv[base + p.ch + c];
    sk_vo[dst] = sk_qkv[base + 2u * p.ch + c];
  }
}
