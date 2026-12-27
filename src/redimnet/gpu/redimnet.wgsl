// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

// @section common
// Portable F32 activation helpers (FXC-safe: no f16, no subgroups, no tanh intrinsic).

fn tanh_f(x: f32) -> f32 {
  let c = clamp(x, -10.0, 10.0);
  let e = exp(-2.0 * abs(c));
  let t = (1.0 - e) / (1.0 + e);
  return select(-t, t, c >= 0.0);
}

fn gelu_exact(x: f32) -> f32 {
  let z = x * 0.7071067811865475;
  let az = abs(z);
  let t = 1.0 / (1.0 + 0.3275911 * az);
  let poly =
    ((((1.0614054 * t - 1.453152) * t + 1.4214138) * t - 0.28449672) * t + 0.2548296) * t;
  let e = 1.0 - poly * exp(-az * az);
  let erf = select(-e, e, z >= 0.0);
  return 0.5 * x * (1.0 + erf);
}

fn gelu_new(x: f32) -> f32 {
  let c = 0.7978845608028654;
  return 0.5 * x * (1.0 + tanh_f(c * (x + 0.044715 * x * x * x)));
}

// @section stem
// 3x3 same Conv2D from 1 channel `[t][f]` to `[t][f][out_c]`.

struct StemParams {
  t: u32,
  f: u32,
  out_c: u32,
}

var<immediate> p: StemParams;

@group(0) @binding(0) var<storage, read> spec: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let fc = p.f * p.out_c;
  let col = gid.x;
  let fr = wid.y;
  if (col >= fc || fr >= p.t) {
    return;
  }
  let out_freq = col / p.out_c;
  let oc = col % p.out_c;
  var acc = b[oc];
  for (var kf = 0u; kf < 3u; kf++) {
    let sf = i32(out_freq) + i32(kf) - 1;
    if (sf < 0 || sf >= i32(p.f)) {
      continue;
    }
    for (var kt = 0u; kt < 3u; kt++) {
      let st = i32(fr) + i32(kt) - 1;
      if (st < 0 || st >= i32(p.t)) {
        continue;
      }
      acc += spec[u32(st) * p.f + u32(sf)] * w[(kf * 3u + kt) * p.out_c + oc];
    }
  }
  dst[fr * fc + col] = acc;
}

// @section agg
// Weighted nearest-neighbor aggregation over up to 7 stage outputs packed in `outs`.
// `stage_meta[0..7]` holds starting row indices (in units of `cf`); `stage_meta[7..14]` holds strides.

struct AggParams {
  rows: u32,
  cf: u32,
  num_stages: u32,
}

var<immediate> p: AggParams;

@group(0) @binding(0) var<storage, read> outs: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> stage_meta: array<u32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let col = gid.x;
  let fr = wid.y;
  if (col >= p.cf || fr >= p.rows) {
    return;
  }
  var acc = 0.0;
  for (var j = 0u; j < p.num_stages; j++) {
    let src_row = fr / stage_meta[7u + j];
    let row_base = stage_meta[j] * p.cf;
    acc += outs[row_base + src_row * p.cf + col] * weights[j * p.cf + col];
  }
  dst[fr * p.cf + col] = acc;
}

// @section down_gather
// Patch gather `[t][in_f][in_c]` -> `[t_out][out_f * kf * kt * in_c]`.

struct DownParams {
  t_out: u32,
  in_f: u32,
  in_c: u32,
  out_f: u32,
  kf: u32,
  kt: u32,
}

var<immediate> p: DownParams;

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let k_total = p.kf * p.kt * p.in_c;
  let width = p.out_f * k_total;
  let col = gid.x;
  let ot = wid.y;
  if (col >= width || ot >= p.t_out) {
    return;
  }
  let out_freq = col / k_total;
  let rem = col % k_total;
  let tap = rem / p.in_c;
  let ci = rem % p.in_c;
  let df = tap / p.kt;
  let dt = tap % p.kt;
  let sf = out_freq * p.kf + df;
  let st = ot * p.kt + dt;
  dst[ot * width + col] = src[(st * p.in_f + sf) * p.in_c + ci];
}

// @section dwconv3x3
// 3x3 depthwise same Conv2D over `[t][f][c]` (no bias).

struct DwParams {
  t: u32,
  f: u32,
  c: u32,
}

var<immediate> p: DwParams;

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let fc = p.f * p.c;
  let col = gid.x;
  let fr = wid.y;
  if (col >= fc || fr >= p.t) {
    return;
  }
  let out_freq = col / p.c;
  let ci = col % p.c;
  var acc = 0.0;
  for (var df = 0u; df < 3u; df++) {
    let sf = i32(out_freq) + i32(df) - 1;
    if (sf < 0 || sf >= i32(p.f)) {
      continue;
    }
    for (var dt = 0u; dt < 3u; dt++) {
      let st = i32(fr) + i32(dt) - 1;
      if (st < 0 || st >= i32(p.t)) {
        continue;
      }
      acc += src[u32(st) * fc + u32(sf) * p.c + ci] * w[(df * 3u + dt) * p.c + ci];
    }
  }
  dst[fr * fc + col] = acc;
}

// @section gemm
// Tiled F32 GEMM: `dst = epilogue(a @ wt + bias)` for arbitrary `(m, n, k)`.
// `a` is `[m][k]`, `wt` is `[k][n]`, `dst` is `[m][n]`.
// Epilogue modes: 0=none, 1=relu, 2=add, 3=add_relu, 4=relu_affine, 5=gelu_new, 6=tanh.

struct GemmParams {
  m: u32,
  n: u32,
  k: u32,
  mode: u32,
}

var<immediate> p: GemmParams;

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> wt: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read> aux_s: array<f32>;
@group(0) @binding(4) var<storage, read> aux_b: array<f32>;
@group(0) @binding(5) var<storage, read_write> dst: array<f32>;

var<workgroup> tile_a: array<f32, 512>; // 32 x 16
var<workgroup> tile_b: array<f32, 512>; // 16 x 32

fn apply_epi(idx: u32, col: u32, val: f32) {
  var v = val + bias[col];
  switch p.mode {
    case 1u: { v = max(v, 0.0); }
    case 2u: { v = dst[idx] + v; }
    case 3u: { v = max(dst[idx] + v, 0.0); }
    case 4u: { v = max(v, 0.0) * aux_s[col] + aux_b[col]; }
    case 5u: { v = gelu_new(v); }
    case 6u: { v = tanh_f(v); }
    default: {}
  }
  dst[idx] = v;
}

@compute @workgroup_size(64)
fn main(
  @builtin(local_invocation_index) lid: u32,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let tx = lid % 8u;
  let ty = lid / 8u;
  let row0 = wid.y * 32u;
  let col0 = wid.x * 32u;

  var c00 = 0.0; var c01 = 0.0; var c02 = 0.0; var c03 = 0.0;
  var c10 = 0.0; var c11 = 0.0; var c12 = 0.0; var c13 = 0.0;
  var c20 = 0.0; var c21 = 0.0; var c22 = 0.0; var c23 = 0.0;
  var c30 = 0.0; var c31 = 0.0; var c32 = 0.0; var c33 = 0.0;

  let ar_base = ty * 4u;
  let bc_base = tx * 4u;

  for (var k0 = 0u; k0 < p.k; k0 += 16u) {
    for (var i = 0u; i < 8u; i++) {
      let idx = lid + i * 64u;
      let ar = idx / 16u;
      let ac = idx % 16u;
      let gr = row0 + ar;
      let gc = k0 + ac;
      var av = 0.0;
      if (gr < p.m && gc < p.k) {
        av = a[gr * p.k + gc];
      }
      tile_a[idx] = av;

      let br = idx / 32u;
      let bc = idx % 32u;
      let gkr = k0 + br;
      let gnc = col0 + bc;
      var bv = 0.0;
      if (gkr < p.k && gnc < p.n) {
        bv = wt[gkr * p.n + gnc];
      }
      tile_b[idx] = bv;
    }
    workgroupBarrier();

    for (var kk = 0u; kk < 16u; kk++) {
      let a0 = tile_a[ar_base * 16u + kk];
      let a1 = tile_a[(ar_base + 1u) * 16u + kk];
      let a2 = tile_a[(ar_base + 2u) * 16u + kk];
      let a3 = tile_a[(ar_base + 3u) * 16u + kk];
      let b_off = kk * 32u + bc_base;
      let b0 = tile_b[b_off];
      let b1 = tile_b[b_off + 1u];
      let b2 = tile_b[b_off + 2u];
      let b3 = tile_b[b_off + 3u];

      c00 += a0 * b0; c01 += a0 * b1; c02 += a0 * b2; c03 += a0 * b3;
      c10 += a1 * b0; c11 += a1 * b1; c12 += a1 * b2; c13 += a1 * b3;
      c20 += a2 * b0; c21 += a2 * b1; c22 += a2 * b2; c23 += a2 * b3;
      c30 += a3 * b0; c31 += a3 * b1; c32 += a3 * b2; c33 += a3 * b3;
    }
    workgroupBarrier();
  }

  let r0 = row0 + ar_base;
  let r1 = r0 + 1u;
  let r2 = r0 + 2u;
  let r3 = r0 + 3u;
  let g0 = col0 + bc_base;
  let g1 = g0 + 1u;
  let g2 = g0 + 2u;
  let g3 = g0 + 3u;

  if (r0 < p.m) {
    let base = r0 * p.n;
    if (g0 < p.n) { apply_epi(base + g0, g0, c00); }
    if (g1 < p.n) { apply_epi(base + g1, g1, c01); }
    if (g2 < p.n) { apply_epi(base + g2, g2, c02); }
    if (g3 < p.n) { apply_epi(base + g3, g3, c03); }
  }
  if (r1 < p.m) {
    let base = r1 * p.n;
    if (g0 < p.n) { apply_epi(base + g0, g0, c10); }
    if (g1 < p.n) { apply_epi(base + g1, g1, c11); }
    if (g2 < p.n) { apply_epi(base + g2, g2, c12); }
    if (g3 < p.n) { apply_epi(base + g3, g3, c13); }
  }
  if (r2 < p.m) {
    let base = r2 * p.n;
    if (g0 < p.n) { apply_epi(base + g0, g0, c20); }
    if (g1 < p.n) { apply_epi(base + g1, g1, c21); }
    if (g2 < p.n) { apply_epi(base + g2, g2, c22); }
    if (g3 < p.n) { apply_epi(base + g3, g3, c23); }
  }
  if (r3 < p.m) {
    let base = r3 * p.n;
    if (g0 < p.n) { apply_epi(base + g0, g0, c30); }
    if (g1 < p.n) { apply_epi(base + g1, g1, c31); }
    if (g2 < p.n) { apply_epi(base + g2, g2, c32); }
    if (g3 < p.n) { apply_epi(base + g3, g3, c33); }
  }
}

// @section layernorm
// In-place LayerNorm over `[rows][dim]` with 2D workgroup dispatch for `rows > 65535`.

struct LnParams {
  rows: u32,
  dim: u32,
  eps: f32,
}

var<immediate> p: LnParams;

@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> x: array<f32>;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(local_invocation_index) lid: u32,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let row = wid.x + wid.y * 65535u;
  if (row >= p.rows) {
    return;
  }
  let base = row * p.dim;
  var s = 0.0;
  for (var i = lid; i < p.dim; i += 256u) {
    s += x[base + i];
  }
  red[lid] = s;
  workgroupBarrier();
  for (var step = 128u; step > 0u; step >>= 1u) {
    if (lid < step) {
      red[lid] += red[lid + step];
    }
    workgroupBarrier();
  }
  let mean = red[0] / f32(p.dim);
  workgroupBarrier();

  var vs = 0.0;
  for (var i = lid; i < p.dim; i += 256u) {
    let d = x[base + i] - mean;
    vs += d * d;
  }
  red[lid] = vs;
  workgroupBarrier();
  for (var step = 128u; step > 0u; step >>= 1u) {
    if (lid < step) {
      red[lid] += red[lid + step];
    }
    workgroupBarrier();
  }
  let rstd = inverseSqrt(red[0] / f32(p.dim) + p.eps);

  for (var i = lid; i < p.dim; i += 256u) {
    x[base + i] = (x[base + i] - mean) * rstd * w[i] + b[i];
  }
}

// @section cx_dw_gelu
// 1D depthwise same conv (odd kernel `k`) + bias + exact erf-based GELU.

struct CxParams {
  t: u32,
  dim: u32,
  k: u32,
}

var<immediate> p: CxParams;

@group(0) @binding(0) var<storage, read> h: array<f32>;
@group(0) @binding(1) var<storage, read> dw: array<f32>;
@group(0) @binding(2) var<storage, read> dwb: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let d = gid.x;
  let fr = wid.y;
  if (d >= p.dim || fr >= p.t) {
    return;
  }
  let half = i32(p.k / 2u);
  var acc = dwb[d];
  for (var ki = 0u; ki < p.k; ki++) {
    let st = i32(fr) + i32(ki) - half;
    if (st >= 0 && st < i32(p.t)) {
      acc += h[u32(st) * p.dim + d] * dw[ki * p.dim + d];
    }
  }
  dst[fr * p.dim + d] = gelu_exact(acc);
}

// @section mha
// Non-causal multi-head scaled dot-product attention with online softmax (supports hd <= 256).

struct MhaParams {
  t: u32,
  dim: u32,
  n_head: u32,
  hd: u32,
  scale: f32,
}

var<immediate> p: MhaParams;

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(local_invocation_index) lid: u32,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let qt = wid.x;
  let hi = wid.y;
  if (qt >= p.t || hi >= p.n_head) {
    return;
  }
  let head_off = hi * p.hd;
  let q_base = qt * p.dim + head_off;

  let d0 = lid;
  let d1 = lid + 64u;
  let d2 = lid + 128u;
  let d3 = lid + 192u;

  var q0 = 0.0; var q1 = 0.0; var q2 = 0.0; var q3 = 0.0;
  if (d0 < p.hd) { q0 = q[q_base + d0]; }
  if (d1 < p.hd) { q1 = q[q_base + d1]; }
  if (d2 < p.hd) { q2 = q[q_base + d2]; }
  if (d3 < p.hd) { q3 = q[q_base + d3]; }

  var acc0 = 0.0; var acc1 = 0.0; var acc2 = 0.0; var acc3 = 0.0;
  var m = 0.0;
  var l_sum = 0.0;

  for (var kt = 0u; kt < p.t; kt++) {
    let kv_base = kt * p.dim + head_off;
    var dot_val = 0.0;
    if (d0 < p.hd) { dot_val += q0 * k[kv_base + d0]; }
    if (d1 < p.hd) { dot_val += q1 * k[kv_base + d1]; }
    if (d2 < p.hd) { dot_val += q2 * k[kv_base + d2]; }
    if (d3 < p.hd) { dot_val += q3 * k[kv_base + d3]; }

    red[lid] = dot_val;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
      if (lid < s) {
        red[lid] += red[lid + s];
      }
      workgroupBarrier();
    }

    let score = red[0] * p.scale;
    let first = kt == 0u;
    let new_m = select(max(m, score), score, first);
    let alpha = select(exp(m - new_m), 0.0, first);
    let w_kt = exp(score - new_m);
    l_sum = l_sum * alpha + w_kt;
    m = new_m;

    if (d0 < p.hd) { acc0 = acc0 * alpha + w_kt * v[kv_base + d0]; }
    if (d1 < p.hd) { acc1 = acc1 * alpha + w_kt * v[kv_base + d1]; }
    if (d2 < p.hd) { acc2 = acc2 * alpha + w_kt * v[kv_base + d2]; }
    if (d3 < p.hd) { acc3 = acc3 * alpha + w_kt * v[kv_base + d3]; }
    workgroupBarrier();
  }

  let inv_l = 1.0 / l_sum;
  if (d0 < p.hd) { dst[q_base + d0] = acc0 * inv_l; }
  if (d1 < p.hd) { dst[q_base + d1] = acc1 * inv_l; }
  if (d2 < p.hd) { dst[q_base + d2] = acc2 * inv_l; }
  if (d3 < p.hd) { dst[q_base + d3] = acc3 * inv_l; }
}

// @section to1d
// Reshape `[t][f][c]` -> `[t][c * f]` (channel outer, frequency inner).

struct To1dParams {
  t: u32,
  f: u32,
  c: u32,
}

var<immediate> p: To1dParams;

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let cf = p.f * p.c;
  let col = gid.x;
  let fr = wid.y;
  if (col >= cf || fr >= p.t) {
    return;
  }
  let ci = col / p.f;
  let fi = col % p.f;
  let base = fr * cf;
  dst[base + col] = src[base + fi * p.c + ci];
}

// @section astp_moments
// Per-channel temporal mean and unbiased std (sqrt(var + eps)) with Neumaier summation.

struct AstpParams {
  t: u32,
  dim: u32,
  eps: f32,
}

var<immediate> p: AstpParams;

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> ctx_mean: array<f32>;
@group(0) @binding(2) var<storage, read_write> ctx_std: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let d = gid.x;
  if (d >= p.dim) {
    return;
  }
  var sum = 0.0;
  var comp = 0.0;
  for (var fr = 0u; fr < p.t; fr++) {
    let v = x[fr * p.dim + d];
    let ts = sum + v;
    if (abs(sum) >= abs(v)) {
      comp += (sum - ts) + v;
    } else {
      comp += (v - ts) + sum;
    }
    sum = ts;
  }
  let mean = (sum + comp) / f32(p.t);
  ctx_mean[d] = mean;

  if (p.t > 1u) {
    var vs = 0.0;
    var vc = 0.0;
    for (var fr = 0u; fr < p.t; fr++) {
      let diff = x[fr * p.dim + d] - mean;
      let term = diff * diff;
      let tv = vs + term;
      if (abs(vs) >= abs(term)) {
        vc += (vs - tv) + term;
      } else {
        vc += (term - tv) + vs;
      }
      vs = tv;
    }
    ctx_std[d] = sqrt((vs + vc) / f32(p.t - 1u) + p.eps);
  } else {
    ctx_std[d] = sqrt(p.eps);
  }
}

// @section astp_l1
// Fused `[pooled, ctx_mean, ctx_std] @ wt + bias` followed by `tanh_f` (32x32x16 tile).

struct AstpL1Params {
  m: u32,
  n: u32,
  dim: u32,
}

var<immediate> p: AstpL1Params;

@group(0) @binding(0) var<storage, read> pooled: array<f32>;
@group(0) @binding(1) var<storage, read> ctx_mean: array<f32>;
@group(0) @binding(2) var<storage, read> ctx_std: array<f32>;
@group(0) @binding(3) var<storage, read> wt: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> dst: array<f32>;

var<workgroup> tile_a: array<f32, 512>; // 32 x 16
var<workgroup> tile_b: array<f32, 512>; // 16 x 32

@compute @workgroup_size(64)
fn main(
  @builtin(local_invocation_index) lid: u32,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let tx = lid % 8u;
  let ty = lid / 8u;
  let row0 = wid.y * 32u;
  let col0 = wid.x * 32u;
  let total_k = p.dim * 3u;
  let two_dim = p.dim * 2u;

  var c00 = 0.0; var c01 = 0.0; var c02 = 0.0; var c03 = 0.0;
  var c10 = 0.0; var c11 = 0.0; var c12 = 0.0; var c13 = 0.0;
  var c20 = 0.0; var c21 = 0.0; var c22 = 0.0; var c23 = 0.0;
  var c30 = 0.0; var c31 = 0.0; var c32 = 0.0; var c33 = 0.0;

  let ar_base = ty * 4u;
  let bc_base = tx * 4u;

  for (var k0 = 0u; k0 < total_k; k0 += 16u) {
    for (var i = 0u; i < 8u; i++) {
      let idx = lid + i * 64u;
      let ar = idx / 16u;
      let ac = idx % 16u;
      let gr = row0 + ar;
      let gc = k0 + ac;
      var av = 0.0;
      if (gr < p.m && gc < total_k) {
        if (gc < p.dim) {
          av = pooled[gr * p.dim + gc];
        } else if (gc < two_dim) {
          av = ctx_mean[gc - p.dim];
        } else {
          av = ctx_std[gc - two_dim];
        }
      }
      tile_a[idx] = av;

      let br = idx / 32u;
      let bc = idx % 32u;
      let gkr = k0 + br;
      let gnc = col0 + bc;
      var bv = 0.0;
      if (gkr < total_k && gnc < p.n) {
        bv = wt[gkr * p.n + gnc];
      }
      tile_b[idx] = bv;
    }
    workgroupBarrier();

    for (var kk = 0u; kk < 16u; kk++) {
      let a0 = tile_a[ar_base * 16u + kk];
      let a1 = tile_a[(ar_base + 1u) * 16u + kk];
      let a2 = tile_a[(ar_base + 2u) * 16u + kk];
      let a3 = tile_a[(ar_base + 3u) * 16u + kk];
      let b_off = kk * 32u + bc_base;
      let b0 = tile_b[b_off];
      let b1 = tile_b[b_off + 1u];
      let b2 = tile_b[b_off + 2u];
      let b3 = tile_b[b_off + 3u];

      c00 += a0 * b0; c01 += a0 * b1; c02 += a0 * b2; c03 += a0 * b3;
      c10 += a1 * b0; c11 += a1 * b1; c12 += a1 * b2; c13 += a1 * b3;
      c20 += a2 * b0; c21 += a2 * b1; c22 += a2 * b2; c23 += a2 * b3;
      c30 += a3 * b0; c31 += a3 * b1; c32 += a3 * b2; c33 += a3 * b3;
    }
    workgroupBarrier();
  }

  let r0 = row0 + ar_base;
  let r1 = r0 + 1u;
  let r2 = r0 + 2u;
  let r3 = r0 + 3u;
  let g0 = col0 + bc_base;
  let g1 = g0 + 1u;
  let g2 = g0 + 2u;
  let g3 = g0 + 3u;

  if (r0 < p.m) {
    let base = r0 * p.n;
    if (g0 < p.n) { dst[base + g0] = tanh_f(c00 + bias[g0]); }
    if (g1 < p.n) { dst[base + g1] = tanh_f(c01 + bias[g1]); }
    if (g2 < p.n) { dst[base + g2] = tanh_f(c02 + bias[g2]); }
    if (g3 < p.n) { dst[base + g3] = tanh_f(c03 + bias[g3]); }
  }
  if (r1 < p.m) {
    let base = r1 * p.n;
    if (g0 < p.n) { dst[base + g0] = tanh_f(c10 + bias[g0]); }
    if (g1 < p.n) { dst[base + g1] = tanh_f(c11 + bias[g1]); }
    if (g2 < p.n) { dst[base + g2] = tanh_f(c12 + bias[g2]); }
    if (g3 < p.n) { dst[base + g3] = tanh_f(c13 + bias[g3]); }
  }
  if (r2 < p.m) {
    let base = r2 * p.n;
    if (g0 < p.n) { dst[base + g0] = tanh_f(c20 + bias[g0]); }
    if (g1 < p.n) { dst[base + g1] = tanh_f(c21 + bias[g1]); }
    if (g2 < p.n) { dst[base + g2] = tanh_f(c22 + bias[g2]); }
    if (g3 < p.n) { dst[base + g3] = tanh_f(c23 + bias[g3]); }
  }
  if (r3 < p.m) {
    let base = r3 * p.n;
    if (g0 < p.n) { dst[base + g0] = tanh_f(c30 + bias[g0]); }
    if (g1 < p.n) { dst[base + g1] = tanh_f(c31 + bias[g1]); }
    if (g2 < p.n) { dst[base + g2] = tanh_f(c32 + bias[g2]); }
    if (g3 < p.n) { dst[base + g3] = tanh_f(c33 + bias[g3]); }
  }
}

// @section astp_reduce
// Attention softmax pooling + weighted mean/std + embedding BN affine.

struct AstpParams {
  t: u32,
  dim: u32,
  eps: f32,
}

var<immediate> p: AstpParams;

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> bn_scale: array<f32>;
@group(0) @binding(3) var<storage, read> bn_shift: array<f32>;
@group(0) @binding(4) var<storage, read_write> stats: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let d = gid.x;
  if (d >= p.dim) {
    return;
  }
  var mx = logits[d];
  for (var fr = 1u; fr < p.t; fr++) {
    mx = max(mx, logits[fr * p.dim + d]);
  }

  var esum = 0.0;
  var ecomp = 0.0;
  var msum = 0.0;
  var mcomp = 0.0;
  for (var fr = 0u; fr < p.t; fr++) {
    let idx = fr * p.dim + d;
    let ev = exp(logits[idx] - mx);
    let te = esum + ev;
    if (abs(esum) >= abs(ev)) {
      ecomp += (esum - te) + ev;
    } else {
      ecomp += (ev - te) + esum;
    }
    esum = te;

    let mv = ev * x[idx];
    let tm = msum + mv;
    if (abs(msum) >= abs(mv)) {
      mcomp += (msum - tm) + mv;
    } else {
      mcomp += (mv - tm) + msum;
    }
    msum = tm;
  }
  let inv = 1.0 / (esum + ecomp);
  let mean = (msum + mcomp) * inv;

  var vsum = 0.0;
  var vcomp = 0.0;
  for (var fr = 0u; fr < p.t; fr++) {
    let idx = fr * p.dim + d;
    let ev = exp(logits[idx] - mx);
    let diff = x[idx] - mean;
    let vv = ev * diff * diff;
    let tv = vsum + vv;
    if (abs(vsum) >= abs(vv)) {
      vcomp += (vsum - tv) + vv;
    } else {
      vcomp += (vv - tv) + vsum;
    }
    vsum = tv;
  }
  let std_val = sqrt(max((vsum + vcomp) * inv, p.eps));

  stats[d] = mean * bn_scale[d] + bn_shift[d];
  let sd = p.dim + d;
  stats[sd] = std_val * bn_scale[sd] + bn_shift[sd];
}

// @section emb_gemv
// Row-major matvec: `dst[o] = sum_i stats[i] * w[o * in_dim + i] + bias[o]`.

struct EmbParams {
  out_dim: u32,
  in_dim: u32,
}

var<immediate> p: EmbParams;

@group(0) @binding(0) var<storage, read> stats: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(local_invocation_index) lid: u32,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let o = wid.x;
  if (o >= p.out_dim) {
    return;
  }
  let w_base = o * p.in_dim;
  var acc = 0.0;
  for (var i = lid; i < p.in_dim; i += 256u) {
    acc += stats[i] * w[w_base + i];
  }
  red[lid] = acc;
  workgroupBarrier();
  for (var step = 128u; step > 0u; step >>= 1u) {
    if (lid < step) {
      red[lid] += red[lid + step];
    }
    workgroupBarrier();
  }
  if (lid == 0u) {
    dst[o] = red[0] + bias[o];
  }
}
