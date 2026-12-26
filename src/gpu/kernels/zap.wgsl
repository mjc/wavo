// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

// @section zap_im2col2d
// Zapformer 3×3 im2col over batched images [t][f][ch], rows padded to width (multiple of 32).

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) groups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let e = wg.x * 256u + lid;
  if (e >= p.fo * p.width) {
    return;
  }
  let i = wg.y;
  let j = e / p.width;
  let col = e % p.width;
  var v = 0.0;
  if (col < p.ch * 9u) {
    let ch = col / 9u;
    var r = col % 9u;
    if (ic_transposed(p.pad_flags) == 1u) {
      r = r % 3u * 3u + r / 3u;
    }
    let pt = ic_pt(p.pad_flags);
    let pf = ic_pf(p.pad_flags);
    let ti = p.stride * i + r / 3u;
    let fi = p.stride * j + r % 3u;
    if (ti >= pt && ti - pt < p.t && fi >= pf && fi - pf < p.f) {
      let image = (ic_first(p.pad_flags) + wg.z) * p.t * p.f;
      v = ic_x[(image + (ti - pt) * p.f + fi - pf) * p.cs + ch];
    }
  }
  ic_col[((wg.z * groups.y + i) * p.fo + j) * p.width + col] = v;
}

// @section zap_dw2d
// Zapformer ConvNeXt causal depthwise 3×3 conv + bias over [t][f][ch].

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let e = wg.x * 256u + lid;
  if (e >= p.f * p.ch) {
    return;
  }
  let i = wg.y;
  let j = e / p.ch;
  let ch = e % p.ch;
  var v = dw_b[ch];
  for (var a = 0u; a < 3u; a++) {
    if (i + a < 2u) {
      continue;
    }
    let ti = i + a - 2u;
    for (var b = 0u; b < 3u; b++) {
      if (j + b < 1u || j + b - 1u >= p.f) {
        continue;
      }
      v += dw_w[ch * 9u + 3u * a + b] * dw_x[(ti * p.f + j + b - 1u) * p.ch + ch];
    }
  }
  dw_y[(i * p.f + j) * p.ch + ch] = v;
}

// @section zap_rms_norm
// Zapformer RMS norm of row wg.x with optional copy to rn_c.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let base = wg.x * p.cols;
  var s = 0.0;
  for (var i = lid; i < p.cols; i += 256u) {
    let v = rn_x[base + i];
    s += v * v;
  }
  let r = inverseSqrt(reduce(s, lid, false) / f32(p.cols) + p.eps);
  for (var i = lid; i < p.cols; i += 256u) {
    let v = rn_x[base + i];
    rn_y[base + i] = v * r * rn_w[i];
    if (p.copy == 1u) {
      rn_c[base + i] = v;
    }
  }
}

// @section zap_rms_norm_row
// Zapformer single-wave (64-thread) vec4 RMS norm for cols % 4 == 0 without copy.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let n4 = p.cols / 4u;
  let base4 = wg.x * n4;
  var s = 0.0;
  for (var i = lid; i < n4; i += 64u) {
    let v = rn_x4[base4 + i];
    s += dot(v, v);
  }
  let r = inverseSqrt(sum64(s, lid) / f32(p.cols) + p.eps);
  for (var i = lid; i < n4; i += 64u) {
    rn_y4[base4 + i] = rn_x4[base4 + i] * r * rn_w4[i];
  }
}

// @section zap_mix_norm
// Zapformer layer end: in-place RMS norm of (x + 0.25 * (y - x)) * w + b and bypass += alpha * x.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let base = wg.x * p.cols;
  var s = 0.0;
  for (var i = lid; i < p.cols; i += 256u) {
    let x = mx_x[base + i];
    let v = x + 0.25 * (mx_y[base + i] - x);
    s += v * v;
  }
  let r = inverseSqrt(reduce(s, lid, false) / f32(p.cols) + 1e-6);
  let alpha = p.alpha;
  for (var i = lid; i < p.cols; i += 256u) {
    let x = mx_x[base + i];
    let o = (x + 0.25 * (mx_y[base + i] - x)) * r * mx_w[i] + mx_b[i];
    mx_x[base + i] = o;
    mx_byp[base + i] += alpha * o;
  }
}

// @section zap_gate
// Zapformer sigmoid gate: o[r][c] = x[r * sx + ox + c] * sigmoid(g[r * sg + og + c]).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c = wg.x * 256u + lid;
  if (c >= p.cols) {
    return;
  }
  let r = wg.y;
  gt_o[r * p.so + c] = gt_x[r * p.sx + p.ox + c] * sigmoid(gt_g[r * p.sg + p.og + c]);
}

// @section zap_col_mean
// Zapformer conv module weighted column mean: m[c] = w[c] * mean_r(a[r * stride + c]).

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c = wg.x * 64u + lid % 64u;
  var s = 0.0;
  if (c < p.cols) {
    for (var r = lid / 64u; r < p.rows; r += 4u) {
      s += cm_a[r * p.stride + c];
    }
  }
  red[lid] = s;
  workgroupBarrier();
  if (lid < 64u && c < p.cols) {
    let sum = red[lid] + red[lid + 64u] + red[lid + 128u] + red[lid + 192u];
    cm_m[c] = sum / f32(p.rows) * cm_w[c];
  }
}

// @section zap_conv
// Zapformer depthwise conv module: act((dw(x) + b + m) * sigmoid(gate)), act 0: SiLU, 1: SwishR, 2: SwishL.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c = wg.x * 256u + lid;
  if (c >= p.ch) {
    return;
  }
  let i = wg.y;
  let ctx = (p.kernel - 1u) / 2u;
  var v = zc_b[c] + zc_m[c];
  for (var tap = 0u; tap < p.kernel; tap++) {
    let j = i + tap;
    if (j < ctx || j - ctx >= p.t) {
      continue;
    }
    v += zc_w[tap * p.ch + c] * zc_a[(j - ctx) * 2u * p.ch + c];
  }
  let gated = v * sigmoid(zc_a[i * 2u * p.ch + p.ch + c]);
  var out = silu(gated);
  if (p.act == 1u) {
    out = swish_r(gated);
  } else if (p.act == 2u) {
    out = swish_l(gated);
  }
  zc_z[i * p.ch + c] = out;
}

// @section zap_scale2
// Zapformer stack input split scaling: x = s1 * h, then h = s0 * h.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = (wg.y * 65535u + wg.x) * 256u + lid;
  if (i >= p.n) {
    return;
  }
  let h = sc_h[i];
  sc_x[i] = p.s1 * h;
  sc_h[i] = p.s0 * h;
}

// @section zap_zero
// Zeros zr_x[start..start + n].

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < p.n) {
    zr_x[p.start + id.x] = 0.0;
  }
}

// @section zap_rope_pairs
// Zapformer interleaved rotary embedding in place over pairs (2i, 2i + 1).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let pairs = p.hd / 2u;
  let e = wg.x * 256u + lid;
  if (e >= p.heads * pairs) {
    return;
  }
  let r = wg.y;
  let i = e % pairs;
  let at = r * p.stride + (e / pairs) * p.hd + 2u * i;
  let rot = rope_rot(ro_x[at], ro_x[at + 1u], ro_t[r * p.hd + i], ro_t[r * p.hd + pairs + i]);
  ro_x[at] = rot.x;
  ro_x[at + 1u] = rot.y;
}
