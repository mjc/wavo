// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Gemma 3 kernels (GeGLU feed-forward, sliding-window GQA attention over an F16 KV cache with
// NeoX RoPE packed per head), portable WGSL with no extensions.

// --- GeGLU -------------------------------------------------------------------
// a: d_ff. Grid: (ceil(d_ff / 256), rows, 1).
// out = gelu(gate) * up, row-major [rows][d_ff].

@group(0) @binding(0) var<storage, read> gl_up: array<f32>;
@group(0) @binding(1) var<storage, read> gl_gate: array<f32>;
@group(0) @binding(2) var<storage, read_write> gl_out: array<f32>;

@compute @workgroup_size(256)
fn geglu(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let ch = p.a;
  let i = wg.x * 256u + lid;
  if (i >= ch) {
    return;
  }
  let at = wg.y * ch + i;
  gl_out[at] = gelu_tanh(gl_gate[at]) * gl_up[at];
}

// --- scale -------------------------------------------------------------------
// a: n, b: factor bits, c: offset. Grid: (ceil(n / 256), 1, 1).
// x[offset + i] *= factor.

@group(0) @binding(0) var<storage, read_write> sc_x: array<f32>;

@compute @workgroup_size(256)
fn scale(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = wg.x * 256u + lid;
  if (i >= p.a) {
    return;
  }
  sc_x[p.c + i] *= bitcast<f32>(p.b);
}

// --- kv_pack -----------------------------------------------------------------
// a: kv_heads, b: hd, c: cols, d: first position, e: source row. Grid: (kv_heads, rows, 1).
// Packs K then V, by position, as pairs of F16: K at [pos][head][pair], V after
// cols * kv_heads * hd / 2 words. Row `row` of the source starts at `(e + row)` rows in, so a
// batched lane packs its own row without copying it out first.

@group(0) @binding(0) var<storage, read> kp_k: array<f32>;
@group(0) @binding(1) var<storage, read> kp_v: array<f32>;
@group(0) @binding(2) var<storage, read_write> kp_kv: array<u32>;

@compute @workgroup_size(64)
fn kv_pack(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let kvh = p.a;
  let hd = p.b;
  let pairs = hd / 2u;
  let h = wg.x;
  let row = wg.y;
  let src = (p.e + row) * kvh * hd + h * hd;
  let k_len = p.c * kvh * pairs;
  let dst = (p.d + row) * kvh * pairs + h * pairs;
  for (var i = lid; i < pairs; i += 64u) {
    kp_kv[dst + i] = pack_half2(kp_k[src + 2u * i], kp_k[src + 2u * i + 1u]);
    kp_kv[k_len + dst + i] = pack_half2(kp_v[src + 2u * i], kp_v[src + 2u * i + 1u]);
  }
}

// --- attend ------------------------------------------------------------------
// a: n (the last row's key count), b: hd, c: scale bits, d: cols, e: group,
// f: first row, g: query stride, h: sliding window (0 = every key).
// Grid: (ceil(n / 256), heads, rows).

const KEYS: u32 = 256u;

@group(0) @binding(0) var<storage, read> at_q: array<f32>;
@group(0) @binding(1) var<storage, read> at_kv: array<u32>;
@group(0) @binding(2) var<storage, read_write> at_part: array<f32>;
@group(0) @binding(3) var<storage, read_write> at_o: array<f32>;

var<workgroup> att_q: array<f32, 256>;
var<workgroup> att_s: array<f32, 256>;
var<workgroup> att_red: array<f32, 256>;
var<workgroup> att_rv: array<vec2<f32>, 256>;

@compute @workgroup_size(256)
fn attend(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hd = p.b;
  let pairs = hd / 2u;
  let att_scale = bitcast<f32>(p.c);
  let cols = p.d;
  let group = max(p.e, 1u);
  let h = wg.y;
  let r = wg.z;
  let kv = h / group;
  let kvh = num_workgroups.y / group;
  let stride = kvh * pairs;
  let k_len = cols * stride;
  let q_base = (p.f + r) * p.g + h * hd;
  if (lid < hd) {
    att_q[lid] = at_q[q_base + lid];
  }
  workgroupBarrier();

  let j0 = wg.x * KEYS;
  let keys = p.a + r + 1u - num_workgroups.z;
  var n = 0u;
  if (keys > j0) {
    n = min(keys - j0, KEYS);
  }
  let start = select(0u, max(keys, p.h) - p.h, p.h > 0u && keys > p.h);
  var x = -3.0e38;
  if (lid < n && j0 + lid >= start) {
    x = kv_dot_k((j0 + lid) * stride + kv * pairs, pairs) * att_scale;
  }
  let m = reduce256(x, lid, true);
  var e = 0.0;
  if (lid < n && j0 + lid >= start) {
    e = exp(x - m);
  }
  att_s[lid] = e;
  let l = reduce256(e, lid, false);

  let groups = 256u / pairs;
  let c = lid % pairs;
  let g = lid / pairs;
  var o = vec2(0.0);
  if (g < groups) {
    o = kv_v_acc(k_len + kv * pairs + c + j0 * stride, stride, g, groups, n);
  }
  att_rv[lid] = o;
  workgroupBarrier();

  let parts = (p.a + KEYS - 1u) / KEYS;
  let part = ((r * num_workgroups.y + h) * parts + wg.x) * (hd + 2u);
  if (lid < pairs) {
    var t = vec2(0.0);
    for (var k = 0u; k < groups; k++) {
      t += att_rv[k * pairs + lid];
    }
    if (parts == 1u) {
      let at = ((p.f + r) * num_workgroups.y + h) * hd + 2u * lid;
      at_o[at] = t.x / l;
      at_o[at + 1u] = t.y / l;
    } else {
      at_part[part + 2u * lid] = t.x;
      at_part[part + 2u * lid + 1u] = t.y;
    }
  }
  if (lid == 0u) {
    at_part[part + hd] = m;
    at_part[part + hd + 1u] = l;
  }
}

// --- rms_add -----------------------------------------------------------------
// a: cols, b: offset, c: eps bits. Grid: (rows, 1, 1).
// x[offset + row·cols + i] += RMSNorm(t, w)[i], in place on x (one binding, no aliasing).

@group(0) @binding(0) var<storage, read_write> ra_x: array<f32>;
@group(0) @binding(1) var<storage, read> ra_t: array<f32>;
@group(0) @binding(2) var<storage, read> ra_w: array<f32>;

@compute @workgroup_size(256)
fn rms_add(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let cols = p.a;
  let base = p.b + wg.x * cols;
  var s = 0.0;
  for (var i = lid; i < cols; i += 256u) {
    let v = ra_t[base + i];
    s += v * v;
  }
  let r = inverseSqrt(reduce256(s, lid, false) / f32(cols) + bitcast<f32>(p.c));
  for (var i = lid; i < cols; i += 256u) {
    ra_x[base + i] += ra_t[base + i] * r * ra_w[i];
  }
}
