// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Row-wise and convolution kernels over time-major [t][ch] F32 activations.

var<workgroup> red: array<f32, 256>;
// One row of up to 1024 channels.
var<workgroup> row: array<f32, 1024>;

// LayerNorm (eps in p.scale) of row t, one workgroup per row. With head_dim > 0 it also writes the
// normalized row with rotary embedding: NEOX split-half rotation inside each head, using a
// [t][cos | sin] table of head_dim / 2 frequencies each.

@compute @workgroup_size(256)
fn layer_norm(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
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

// im2col for a conv1d over x [t][ch]: col[i][c · kernel + k] = x[stride · i + k − pad][c], matching
// a ggml conv weight [kernel, ch, out]. Rows are padded with zeros to a multiple of 32 columns, as
// `Gpu::conv` pads the weight (80 mels: 240 → 256).

@group(0) @binding(0) var<storage, read> col_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> col_y: array<f32>;

@compute @workgroup_size(256)
fn im2col(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = wg.y;
  let e = wg.x * 256u + lid;
  let width = (p.ch * p.kernel + 31u) / 32u * 32u;
  if (e >= width) {
    return;
  }
  // Source frame plus the padding.
  let s = p.stride * i + e % p.kernel;
  var v = 0.0;
  if (e < p.ch * p.kernel && s >= p.pad && s - p.pad < p.t) {
    v = col_x[(s - p.pad) * p.ch + e / p.kernel];
  }
  col_y[i * width + e] = v;
}

// Conformer conv module between the pointwise convs, one workgroup per frame: GLU (first half ·
// sigmoid(second half)) of h [t][2·ch], depthwise conv (odd kernel, centred, weight [ch][kernel])
// plus bias, LayerNorm over channels or a per-channel affine, SiLU.

@compute @workgroup_size(256)
fn conv_glu(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let t = wg.x;
  let pad = p.kernel / 2u;
  var s = 0.0;
  for (var i = lid; i < p.ch; i += 256u) {
    let acc = conv_glu_acc(t, i, pad);
    // Without a LayerNorm the row needs no statistics, so it may be past 1024 channels.
    if (p.layer_norm == 0u) {
      conv_y[t * p.ch + i] = silu(acc * conv_g[i] + conv_beta[i]);
    } else {
      row[i] = acc;
      s += acc;
    }
  }
  if (p.layer_norm == 0u) {
    return;
  }
  let mean = reduce(s, lid, false) / f32(p.ch);
  var q = 0.0;
  for (var i = lid; i < p.ch; i += 256u) {
    let d = row[i] - mean;
    q += d * d;
  }
  let rstd = inverseSqrt(reduce(q, lid, false) / f32(p.ch) + 1e-5);
  for (var i = lid; i < p.ch; i += 256u) {
    conv_y[t * p.ch + i] = silu((row[i] - mean) * rstd * conv_g[i] + conv_beta[i]);
  }
}

// Softmax of each row of s [heads][t][t] in place (see attention.wgsl).

@group(0) @binding(0) var<storage, read_write> sm_s: array<f32>;

// One workgroup per row (query wg.x, head wg.y).
@compute @workgroup_size(256)
fn softmax(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let base = (wg.y * p.t + wg.x) * p.t;
  var mx = -3.0e38;
  for (var j = lid; j < p.t; j += 256u) {
    mx = max(mx, sm_s[base + j]);
  }
  mx = reduce(mx, lid, true);
  var sum = 0.0;
  for (var j = lid; j < p.t; j += 256u) {
    let e = exp(sm_s[base + j] - mx);
    sm_s[base + j] = e;
    sum += e;
  }
  let inv = 1.0 / reduce(sum, lid, false);
  for (var j = lid; j < p.t; j += 256u) {
    sm_s[base + j] *= inv;
  }
}

// Rotary embedding in place over rows x [t][ch]: in the first p.stride heads, for 2i < p.kernel,
// the pair (2i, 2i + 1) (GPT-J, `GGML_ROPE_TYPE_NORMAL`), or with p.layer_norm = 1 the pair
// (i, i + p.kernel / 2) (GPT-NeoX), rotates by row r's position p.pad + r, from a table of
// p.kernel / 2 cosines, then sines, per position.

@group(0) @binding(0) var<storage, read> rp_table: array<f32>;
@group(0) @binding(1) var<storage, read_write> rp_x: array<f32>;

@compute @workgroup_size(256)
fn rotary(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let half = p.kernel / 2u;
  let e = wg.x * 256u + lid;
  if (e >= p.stride * half) {
    return;
  }
  let i = e % half;
  let neox = p.layer_norm == 1u;
  let o = wg.y * p.ch + e / half * p.head_dim + select(2u * i, i, neox);
  let o2 = o + select(1u, half, neox);
  let row = (p.pad + wg.y) * p.kernel;
  let r = rope_rot(rp_x[o], rp_x[o2], rp_table[row + i], rp_table[row + half + i]);
  rp_x[o] = r.x;
  rp_x[o2] = r.y;
}

// GroupNorm with one group, in place over x [t][ch] as one workgroup: the mean and variance of all
// t·ch values, then (x − mean)/√(var + eps) · w[c] + b[c], eps in p.scale.

@group(0) @binding(0) var<storage, read_write> gn_x: array<f32>;
@group(0) @binding(1) var<storage, read> gn_w: array<f32>;
@group(0) @binding(2) var<storage, read> gn_b: array<f32>;

@compute @workgroup_size(256)
fn group_norm(@builtin(local_invocation_index) lid: u32) {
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
  let rstd = 1.0 / sqrt(reduce(q, lid, false) / f32(n) + p.scale);
  for (var i = lid; i < n; i += 256u) {
    gn_x[i] = (gn_x[i] - mean) * rstd * gn_w[i % p.ch] + gn_b[i % p.ch];
  }
}

// SwiGLU in place over one row h [x | gate] of 2·ch: h[c] = SiLU(gate[c]) · x[c].

@group(0) @binding(0) var<storage, read_write> sw_h: array<f32>;

@compute @workgroup_size(256)
fn swiglu(@builtin(global_invocation_id) id: vec3<u32>) {
  let c = id.x;
  if (c < p.ch) {
    sw_h[c] = silu(sw_h[p.ch + c]) * sw_h[c];
  }
}

// ReLU in place over x[0..p.t].

@group(0) @binding(0) var<storage, read_write> rl_x: array<f32>;

@compute @workgroup_size(256)
fn relu(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < p.t) {
    rl_x[id.x] = max(rl_x[id.x], 0.0);
  }
}

// The index of the largest of x[p.head_dim..p.head_dim + p.t], the lowest one on a tie, as the
// bits of am_out[p.ch]: the maximum, then the largest −i where it occurs (exact in f32 below
// 2^24). The offset lets a batch's lane read its own row of logits; it is 0 for one sequence.

@group(0) @binding(0) var<storage, read> am_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> am_out: array<u32>;

// One pass: each thread keeps the first of its largest, over 4 loads at a time in index order.
@compute @workgroup_size(256)
fn argmax(@builtin(local_invocation_index) lid: u32) {
  var mx = -3.0e38;
  var at = 0u;
  let base = p.head_dim;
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
    am_out[p.ch] = u32(-first);
  }
}

// Two-stage parallel argmax for large vocabularies (n > 4096): 64 workgroups read x once in
// parallel and emit (max_value_bits, lowest_index) pairs; argmax_merge reduces the 64 pairs.

fn argmax_scan(base: u32, start: u32, step: u32, lid: u32) {
  var best_v = -3.0e38;
  var best_i = 0xffffffffu;
  for (var i = start; i < p.t; i += step) {
    let v = am_x[base + i];
    if (v > best_v || (v == best_v && i < best_i)) {
      best_v = v;
      best_i = i;
    }
  }
  argmax_reduce256(best_v, best_i, lid);
}

// One workgroup per row: argmax over am_x[row * p.stride .. + p.t] into am_out[row] as u32 bits,
// with lowest-index tie-breaking. Grid: (rows, 1, 1).
@compute @workgroup_size(256)
fn argmax_rows(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  argmax_scan(wg.x * p.stride, lid, 256u, lid);
  if (lid == 0u) {
    am_out[wg.x] = select(0u, am_i[0], am_i[0] != 0xffffffffu);
  }
}

@compute @workgroup_size(256)
fn argmax_part(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  argmax_scan(p.head_dim, wg.x * 256u + lid, 64u * 256u, lid);
  if (lid == 0u) {
    am_out[2u * wg.x] = bitcast<u32>(am_v[0]);
    am_out[2u * wg.x + 1u] = am_i[0];
  }
}

@group(0) @binding(0) var<storage, read> amm_part: array<u32>;

@compute @workgroup_size(64)
fn argmax_merge(@builtin(local_invocation_index) lid: u32) {
  am_v[lid] = bitcast<f32>(amm_part[2u * lid]);
  am_i[lid] = amm_part[2u * lid + 1u];
  workgroupBarrier();
  for (var h = 32u; h > 0u; h >>= 1u) {
    argmax_step(lid, h);
    workgroupBarrier();
  }
  if (lid == 0u) {
    am_out[p.ch] = select(0u, am_i[0], am_i[0] != 0xffffffffu);
  }
}

// Writes the call's number p.ch to slot p.t of mk_marks once mk_after (bound only to order this
// after its last writer) is written: proof that a submission ran to its end.

@group(0) @binding(0) var<storage, read> mk_after: array<f32>;
@group(0) @binding(1) var<storage, read_write> mk_marks: array<u32>;

@compute @workgroup_size(1)
fn mark() {
  mk_marks[p.t] = p.ch | (bitcast<u32>(mk_after[0]) & 0u);
}

// Copies `p.head_dim` floats per row from `cc_src` (stride `p.kernel`) into `cc_dst`
// (stride `p.layer_norm`, column offset `p.stride`) for `p.t` rows.
// Grid: (ceil(cols / 256), rows, 1).
@group(0) @binding(0) var<storage, read> cc_src: array<f32>;
@group(0) @binding(1) var<storage, read_write> cc_dst: array<f32>;

@compute @workgroup_size(256)
fn copy_cols(@builtin(global_invocation_id) id: vec3<u32>) {
  let col = id.x;
  let row = id.y;
  if (col >= p.head_dim || row >= p.t) {
    return;
  }
  cc_dst[row * p.layer_norm + p.stride + col] = cc_src[row * p.kernel + col];
}

// Frame-level Diarization Dependent Transformation (FDDT): diagonal affine per STNO channel
// (silence, target, non-target, overlap) mixed by fddt_m [4][t] into fddt_x [t][ch] in place.
// Grid: (ceil(ch / 256), t, 1).
@group(0) @binding(0) var<storage, read_write> fddt_x: array<f32>;
@group(0) @binding(1) var<storage, read> fddt_w: array<f32>;
@group(0) @binding(2) var<storage, read> fddt_b: array<f32>;
@group(0) @binding(3) var<storage, read> fddt_m: array<f32>;

@compute @workgroup_size(256)
fn fddt(@builtin(global_invocation_id) id: vec3<u32>) {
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

// Vectorized FDDT for `ch % 4 == 0`: each thread holds w[0..4][c4] and b[0..4][c4] in registers
// across 2 consecutive frames, issuing vec4 loads/stores while keeping VGPR pressure low.
// Grid: (ceil((ch / 4) / 64), ceil(t / 2), 1).
@group(0) @binding(0) var<storage, read_write> fddt_x4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> fddt_w4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> fddt_b4: array<vec4<f32>>;

@compute @workgroup_size(64)
fn fddt4(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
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

// Elementwise residual add over [t][ch] rows: add_dst[idx] += add_src[idx].
// Grid: (ceil(ch / 256), t, 1).
@group(0) @binding(0) var<storage, read_write> add_dst: array<f32>;
@group(0) @binding(1) var<storage, read> add_src: array<f32>;

@compute @workgroup_size(256)
fn add_inplace(@builtin(global_invocation_id) id: vec3<u32>) {
  let c = id.x;
  let t = id.y;
  if (c >= p.ch || t >= p.t) {
    return;
  }
  let idx = t * p.ch + c;
  add_dst[idx] += add_src[idx];
}

// Causal 3x3 stride-2 Conv2D (left pad 2, right pad 1, out = floor(in / 2) + 1) for Parakeet
// streaming subsampling. `p.kernel == 1` selects single-channel input (`conv0`); otherwise
// depthwise over `p.ch` channels. `p.layer_norm == 1` applies ReLU.
// Params: t=in_t, ch=ch, head_dim=in_f, kernel=is_conv0, layer_norm=relu, stride=out_t, pad=out_f.
// Grid: (out_f, out_t, 1).
@group(0) @binding(0) var<storage, read> cc2_x: array<f32>;
@group(0) @binding(1) var<storage, read> cc2_w: array<f32>;
@group(0) @binding(2) var<storage, read> cc2_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> cc2_y: array<f32>;

@compute @workgroup_size(256)
fn causal_conv2d(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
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

// Per-frame row scaling: sr_y[t][c] = sr_x[t][c] * sr_m[t].
// Grid: (ceil(ch / 256), t, 1).
@group(0) @binding(0) var<storage, read> sr_x: array<f32>;
@group(0) @binding(1) var<storage, read> sr_m: array<f32>;
@group(0) @binding(2) var<storage, read_write> sr_y: array<f32>;

@compute @workgroup_size(256)
fn scale_rows(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c = wg.x * 256u + lid;
  let t = wg.y;
  if (c >= p.ch || t >= p.t) {
    return;
  }
  let idx = t * p.ch + c;
  sr_y[idx] = sr_x[idx] * sr_m[t];
}

// Two-pass streaming causal Conformer conv module (portable, FXC-safe):
//   p1: GLU + causal depthwise 1D conv + distributed trailing-cache write across (ceil(ch/64), T_q)
//       so all CUs stay busy instead of launching only T_q workgroups.
//   p2: in-place LayerNorm (eps in p.scale) + SiLU over [T_q][ch] (arbitrary ch, no 1024 cap).
// Params: t=T_q, ch=ch, scale=eps, kernel=K.
@group(0) @binding(0) var<storage, read> ccg_h: array<f32>;
@group(0) @binding(1) var<storage, read> ccg_cache: array<f32>;
@group(0) @binding(2) var<storage, read> ccg_w: array<f32>;
@group(0) @binding(3) var<storage, read_write> ccg_y_p1: array<f32>;
@group(0) @binding(4) var<storage, read_write> ccg_cache_out_p1: array<f32>;

@group(0) @binding(0) var<storage, read_write> ccg_y_p2: array<f32>;
@group(0) @binding(1) var<storage, read> ccg_g_p2: array<f32>;
@group(0) @binding(2) var<storage, read> ccg_beta_p2: array<f32>;

fn ccg_glu(frame: u32, c: u32) -> f32 {
  let base = frame * 2u * p.ch;
  return ccg_h[base + c] / (1.0 + exp(-ccg_h[base + p.ch + c]));
}

@compute @workgroup_size(64)
fn causal_conv_glu_p1(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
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

@compute @workgroup_size(256)
fn causal_conv_glu_p2(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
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

// Streaming Transformer-XL relative-position attention over `[T_cache | T_q]` virtual keys/values.
// `ra_qkv` is `[T_q][4*ch]` (`[q+u | k_new | v_new | q+v]`), `ra_kc`/`ra_vc` are `[T_cache][ch]`,
// `ra_pos` is `[T_cache + 2*T_q - 1][ch]` (row r is rel pos `T_virt - 1 - r`), output `ra_o` is
// `[T_q][ch]`. Params: t=T_q, ch=ch, head_dim=hd, scale=1/sqrt(hd), stride=T_cache, pad=valid_cache.
// Grid: (T_q, heads, 1).
@group(0) @binding(0) var<storage, read> ra_qkv: array<f32>;
@group(0) @binding(1) var<storage, read> ra_kc: array<f32>;
@group(0) @binding(2) var<storage, read> ra_vc: array<f32>;
@group(0) @binding(3) var<storage, read> ra_pos: array<f32>;
@group(0) @binding(4) var<storage, read_write> ra_o: array<f32>;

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

@compute @workgroup_size(128)
fn rel_attn_stream(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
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
    return;
  }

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

// Shifts rolling K/V caches `[t_cache][ch]` left by `append = min(t_q, t_cache)` and appends the
// newest `append` rows of K (col offset `ch`) and V (col offset `2*ch`) from `sk_qkv` `[t_q][4*ch]`
// into distinct temporary buffers `sk_ko`/`sk_vo` `[t_cache][ch]`.
// Params: t=t_q, ch=ch, stride=t_cache.
// Grid: (ceil(ch / 256), t_cache, 1).
@group(0) @binding(0) var<storage, read> sk_qkv: array<f32>;
@group(0) @binding(1) var<storage, read> sk_kc: array<f32>;
@group(0) @binding(2) var<storage, read> sk_vc: array<f32>;
@group(0) @binding(3) var<storage, read_write> sk_ko: array<f32>;
@group(0) @binding(4) var<storage, read_write> sk_vo: array<f32>;

@compute @workgroup_size(256)
fn shift_kv_cache(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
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
