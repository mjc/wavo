// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

// @section im2col
// im2col for a conv1d over x [t][ch]: col[i][c · kernel + k] = x[stride · i + k − pad][c], matching
// a ggml conv weight [kernel, ch, out]. Rows are padded with zeros to a multiple of 32 columns, as
// `Gpu::conv` pads the weight (80 mels: 240 → 256).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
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

// @section conv_glu
// Conformer conv module between the pointwise convs, one workgroup per frame: GLU (first half ·
// sigmoid(second half)) of h [t][2·ch], depthwise conv (odd kernel, centred, weight [ch][kernel])
// plus bias, LayerNorm over channels or a per-channel affine, SiLU.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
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
  if (p.layer_norm != 0u) {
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
}

// @section conv_glu_fast
// Subgroup Conformer conv module middle (see conv_glu.wgsl), four frames per workgroup (one
// 32-lane subgroup per row). A dispatch with t == 0 is a probe: it writes the subgroup size and
// count to the first two floats of the output.

// Each lane keeps its own channels of its subgroup's row.
var<workgroup> rows: array<f32, 4096>;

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
      conv_y[0] = f32(width);
      conv_y[1] = f32(count);
    }
    return;
  }
  let r = wg.x * 4u + sg;
  let t = min(r, p.t - 1u);
  let row = sg * 1024u;
  let pad = p.kernel / 2u;
  var s = 0.0;
  for (var i = sl; i < p.ch; i += 32u) {
    let acc = conv_glu_acc(t, i, pad);
    // Without a LayerNorm the row needs no statistics, so it may be past 1024 channels.
    if (p.layer_norm == 0u) {
      if (r < p.t) {
        conv_y[t * p.ch + i] = silu(acc * conv_g[i] + conv_beta[i]);
      }
    } else {
      rows[row + i] = acc;
      s += acc;
    }
  }
  if (p.layer_norm == 0u) {
    return;
  }
  let mean = subgroupAdd(s) / f32(p.ch);
  var q = 0.0;
  for (var i = sl; i < p.ch; i += 32u) {
    let d = rows[row + i] - mean;
    q += d * d;
  }
  let rstd = inverseSqrt(subgroupAdd(q) / f32(p.ch) + 1e-5);
  if (r < p.t) {
    for (var i = sl; i < p.ch; i += 32u) {
      conv_y[t * p.ch + i] = silu((rows[row + i] - mean) * rstd * conv_g[i] + conv_beta[i]);
    }
  }
}

// @section depthwise
// Depthwise 3×3 stride-2 padding-1 conv + bias from a chunk buffer x into output rows t0 + wg.y of
// y. One workgroup per output pixel, channels across its threads.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  for (var c = lid; c < p.ch; c += 256u) {
    var acc = b[c];
    for (var i = 0u; i < 3u; i++) {
      // Input row plus the padding; it is row 2·wg.y + i of the chunk.
      let ti = 2u * (p.t0 + wg.y) + i;
      for (var j = 0u; j < 3u; j++) {
        let fi = 2u * wg.x + j;
        if (ti >= 1u && ti <= p.t && fi >= 1u && fi <= p.f) {
          acc += w[(i * 3u + j) * p.ch + c] * x[((2u * wg.y + i) * p.f + fi - 1u) * p.ch + c];
        }
      }
    }
    y[((p.t0 + wg.y) * half(p.f) + wg.x) * p.ch + c] = acc;
  }
}

// @section first_depthwise
// The first 3×3 stride-2 conv + ReLU or SiLU over a one-channel image x [t][f], then the depthwise
// conv + bias over its output, computed per tap and never stored, into row wg.y of a chunk buffer y
// (output row 2·t0 − 1 + wg.y; −1 comes out as the bias, rows from ⌈t/4⌉ on as zero, as if
// masked). The 7×7 input pixels it reads go to shared memory first, zero outside the image.

var<workgroup> x7: array<f32, 49>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let t1 = half(p.t);
  let f1 = half(p.f);
  // Output pixel plus 1 on both axes; it reads input rows 4·r − 7.. and columns 4·wg.x − 3...
  let r = 2u * p.t0 + wg.y;
  if (lid < 49u) {
    let tm = 4u * r + lid / 7u - 7u;
    let fm = 4u * wg.x + lid % 7u - 3u;
    var v = 0.0;
    if (tm < p.t && fm < p.f) {
      v = x[tm * p.f + fm];
    }
    x7[lid] = v;
  }
  workgroupBarrier();
  for (var c = lid; c < p.ch; c += 256u) {
    let a0 = w0[c];
    let a1 = w0[p.ch + c];
    let a2 = w0[2u * p.ch + c];
    let a3 = w0[3u * p.ch + c];
    let a4 = w0[4u * p.ch + c];
    let a5 = w0[5u * p.ch + c];
    let a6 = w0[6u * p.ch + c];
    let a7 = w0[7u * p.ch + c];
    let a8 = w0[8u * p.ch + c];
    var acc = b[c];
    for (var i = 0u; i < 3u; i++) {
      // First conv's row plus the padding; wraps for row −1, so the check fails.
      let ti = 2u * r + i - 2u;
      for (var j = 0u; j < 3u; j++) {
        let fi = 2u * wg.x + j;
        if (ti >= 1u && ti <= t1 && fi >= 1u && fi <= f1) {
          let o = 14u * i + 2u * j;
          var v = b0[c];
          v += a0 * x7[o];
          v += a1 * x7[o + 1u];
          v += a2 * x7[o + 2u];
          v += a3 * x7[o + 7u];
          v += a4 * x7[o + 8u];
          v += a5 * x7[o + 9u];
          v += a6 * x7[o + 14u];
          v += a7 * x7[o + 15u];
          v += a8 * x7[o + 16u];
          acc += w[(i * 3u + j) * p.ch + c] * select(max(v, 0.0), silu(v), p.silu == 1u);
        }
      }
    }
    y[(wg.y * half(f1) + wg.x) * p.ch + c] = select(acc, 0.0, r > half(t1));
  }
}

// @section flatten
// [t][f][ch] to [t][ch·f]: y[t0 + t][c·f + j] = x[t][j][c]. One workgroup per row t.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let n = p.f * p.ch;
  for (var e = lid; e < n; e += 256u) {
    fl_y[(p.t0 + wg.x) * n + e] = fl_x[wg.x * n + (e % p.f) * p.ch + e / p.f];
  }
}
