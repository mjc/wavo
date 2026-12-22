// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Gemma 4 helpers: elementwise combine (GELU · up, residual add, PLE mix, logit softcap) and a
// portable causal attention over a plain F32 KV cache, with an optional sliding window. No
// subgroup operations, so every adapter (and FXC through naga) compiles it.

// One immediate struct for all kernels: naga sizes a module's immediates from its first one.
struct Params {
  a: u32,
  b: u32,
  c: u32,
  d: u32,
  e: u32,
  f: u32,
  g: u32,
  h: u32,
}

var<immediate> p: Params;

@group(0) @binding(0) var<storage, read> g4_a: array<f32>;
@group(0) @binding(1) var<storage, read> g4_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> g4_c: array<f32>;
@group(0) @binding(3) var<storage, read_write> g4_d: array<f32>;

var<workgroup> g4_red: array<f32, 64>;
/// Softmax weights of one head, when the window fits (the engine caps context at 2048).
var<workgroup> g4_w: array<f32, 2048>;

// GELU, the tanh form (`gelu_pytorch_tanh`): 0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³))).
fn g4_gelu(x: f32) -> f32 {
  let k = 0.7978845608028654;
  return 0.5 * x * (1.0 + tanh(k * (x + 0.044715 * x * x * x)));
}

fn g4_max(v: f32, lid: u32) -> f32 {
  g4_red[lid] = v;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (lid < s) {
      g4_red[lid] = max(g4_red[lid], g4_red[lid + s]);
    }
    workgroupBarrier();
  }
  let r = g4_red[0];
  workgroupBarrier();
  return r;
}

fn g4_sum(v: f32, lid: u32) -> f32 {
  g4_red[lid] = v;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (lid < s) {
      g4_red[lid] += g4_red[lid + s];
    }
    workgroupBarrier();
  }
  let r = g4_red[0];
  workgroupBarrier();
  return r;
}

// o = gelu(a) · b[row · p.b + p.c + i] for p.a columns of p rows: the FFN's GeGLU (stride p.b = p.a,
// offset 0) and the PLE gate (one 256-wide slice of the per-layer rows).
@compute @workgroup_size(256)
fn g4_gelu_mul(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = wg.x * 256u + lid;
  if (i < p.a) {
    let row = wg.y;
    g4_c[row * p.a + i] = g4_gelu(g4_a[row * p.a + i]) * g4_b[row * p.b + p.c + i];
  }
}

// o = a + b over p.a elements.
@compute @workgroup_size(256)
fn g4_add(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = (wg.y * 65535u + wg.x) * 256u + lid;
  if (i < p.a) {
    g4_c[i] = g4_a[i] + g4_b[i];
  }
}

// o = (a + b · p.b) · p.c over p.a elements: the per-layer input mix, with p.b the token
// embedding's √(ple) and p.c the 1/√2 of the two components.
@compute @workgroup_size(256)
fn g4_ple(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = (wg.y * 65535u + wg.x) * 256u + lid;
  if (i < p.a) {
    g4_c[i] = (g4_a[i] + g4_b[i] * bitcast<f32>(p.b)) * bitcast<f32>(p.c);
  }
}

// o = cap · tanh((a + b) / cap): the final logit softcap, with b a zero row (a real binding keeps
// every kernel on the same three-buffer interface).
@compute @workgroup_size(256)
fn g4_softcap(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < p.a) {
    let cap = bitcast<f32>(p.b);
    g4_c[id.x] = tanh((g4_a[id.x] + g4_b[id.x]) / cap) * cap;
  }
}

// Causal attention of one query row over a plain F32 KV cache, one workgroup per head.
// p.a head_dim, p.b heads, p.c kv_heads, p.d cache columns, p.e query position,
// p.f sliding window (0: none), p.g the query row in q/o.
@compute @workgroup_size(64)
fn g4_attend(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let hd = p.a;
  let heads = p.b;
  let kvh = p.c;
  let pos = p.e;
  let row = p.g;
  let h = wg.x;
  let kh = h / (heads / kvh);
  let qb = row * heads * hd + h * hd;
  let ob = qb;
  var start = 0u;
  if (p.f != 0u && pos + 1u > p.f) {
    start = pos + 1u - p.f;
  }
  let count = pos + 1u - start;

  var lmax = -3.0e38;
  for (var t = lid; t < count; t += 64u) {
    let kb = ((start + t) * kvh + kh) * hd;
    var dot = 0.0;
    for (var i = 0u; i < hd; i++) {
      dot += g4_a[qb + i] * g4_b[kb + i];
    }
    lmax = max(lmax, dot);
  }
  let mx = g4_max(lmax, lid);

  var lsum = 0.0;
  for (var t = lid; t < count; t += 64u) {
    let kb = ((start + t) * kvh + kh) * hd;
    var dot = 0.0;
    for (var i = 0u; i < hd; i++) {
      dot += g4_a[qb + i] * g4_b[kb + i];
    }
    lsum += exp(dot - mx);
  }
  let total = g4_sum(lsum, lid);
  let inv = 1.0 / total;

  for (var i = lid; i < hd; i += 64u) {
    g4_d[ob + i] = 0.0;
  }
  // Keys in tiles of the stored-weight width: scores are recomputed once, then applied.
  let tiles = (count + 2047u) / 2048u;
  for (var tile = 0u; tile < tiles; tile++) {
    let t0 = tile * 2048u;
    let tn = min(2048u, count - t0);
    for (var t = lid; t < tn; t += 64u) {
      let kb = ((start + t0 + t) * kvh + kh) * hd;
      var dot = 0.0;
      for (var i = 0u; i < hd; i++) {
        dot += g4_a[qb + i] * g4_b[kb + i];
      }
      g4_w[t] = exp(dot - mx);
    }
    workgroupBarrier();
    for (var t = 0u; t < tn; t++) {
      let kb = ((start + t0 + t) * kvh + kh) * hd;
      let w = g4_w[t] * inv;
      for (var i = lid; i < hd; i += 64u) {
        g4_d[ob + i] += w * g4_c[kb + i];
      }
    }
    workgroupBarrier();
  }
}
