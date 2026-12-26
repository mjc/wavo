// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

// @section gemma3_geglu
// Gemma 3 GeGLU: out = gelu_tanh(gate) * up, row-major [rows][ch].

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let ch = p.ch;
  let i = wg.x * 256u + lid;
  if (i >= ch) {
    return;
  }
  let at = wg.y * ch + i;
  gl_out[at] = gelu_tanh(gl_gate[at]) * gl_up[at];
}

// @section gemma3_scale
// Gemma 3 in-place scale: x[offset + i] *= factor.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = wg.x * 256u + lid;
  if (i >= p.n) {
    return;
  }
  sc_x[p.offset + i] *= p.factor;
}

// @section gemma3_kv_pack
// Gemma 3 F16 KV cache packer: K then V by position as pairs of F16.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let kvh = p.kv_heads;
  let hd = p.hd;
  let pairs = hd / 2u;
  let h = wg.x;
  let row = wg.y;
  let src = (p.src_row + row) * kvh * hd + h * hd;
  let k_len = p.cols * kvh * pairs;
  let dst = (p.pos + row) * kvh * pairs + h * pairs;
  for (var i = lid; i < pairs; i += 64u) {
    kp_kv[dst + i] = pack_half2(kp_k[src + 2u * i], kp_k[src + 2u * i + 1u]);
    kp_kv[k_len + dst + i] = pack_half2(kp_v[src + 2u * i], kp_v[src + 2u * i + 1u]);
  }
}

// @section gemma3_attend
// Gemma 3 sliding-window GQA attention over an F16 KV cache.

var<workgroup> att_q: array<f32, 256>;
var<workgroup> att_s: array<f32, 256>;
var<workgroup> att_rv: array<vec2<f32>, 256>;

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hd = p.hd;
  let pairs = hd / 2u;
  let att_scale = p.scale;
  let cols = p.cols;
  let group = max(p.group, 1u);
  let h = wg.y;
  let r = wg.z;
  let kv = h / group;
  let kvh = num_workgroups.y / group;
  let stride = kvh * pairs;
  let k_len = cols * stride;
  let q_base = (p.first + r) * p.stride + h * hd;
  if (lid < hd) {
    att_q[lid] = at_q[q_base + lid];
  }
  workgroupBarrier();

  let j0 = wg.x * KEYS;
  let keys = p.keys + r + 1u - num_workgroups.z;
  var n = 0u;
  if (keys > j0) {
    n = min(keys - j0, KEYS);
  }
  let start = select(0u, max(keys, p.window) - p.window, p.window > 0u && keys > p.window);
  var x = -3.0e38;
  if (lid < n && j0 + lid >= start) {
    x = kv_dot_k((j0 + lid) * stride + kv * pairs, pairs) * att_scale;
  }
  let m = reduce(x, lid, true);
  var e = 0.0;
  if (lid < n && j0 + lid >= start) {
    e = exp(x - m);
  }
  att_s[lid] = e;
  let l = reduce(e, lid, false);

  let groups = 256u / pairs;
  let c = lid % pairs;
  let g = lid / pairs;
  var o = vec2(0.0);
  if (g < groups) {
    o = kv_v_acc(k_len + kv * pairs + c + j0 * stride, stride, g, groups, n);
  }
  att_rv[lid] = o;
  workgroupBarrier();

  let parts = (p.keys + KEYS - 1u) / KEYS;
  let part = ((r * num_workgroups.y + h) * parts + wg.x) * (hd + 2u);
  if (lid < pairs) {
    var t = vec2(0.0);
    for (var k = 0u; k < groups; k++) {
      t += att_rv[k * pairs + lid];
    }
    if (parts == 1u) {
      let at = ((p.first + r) * num_workgroups.y + h) * hd + 2u * lid;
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

// @section gemma3_combine
// Gemma 3 split-attention combine (matches emit_combine with wg=256, check_wc_pos=true).

var<workgroup> cb_w: array<f32, 256>;

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hd = p.hd;
  let parts = (p.keys + KEYS - 1u) / KEYS;
  let head = wg.y * num_workgroups.x + wg.x;
  let stride = hd + 2u;
  let base = head * parts * stride;
  let out_base = ((p.first + wg.y) * num_workgroups.x + wg.x) * hd;
  var mc = -3.0e38;
  var lc = 0.0;
  if (lid < parts) {
    let at = base + lid * stride + hd;
    mc = cb_part[at];
    lc = cb_part[at + 1u];
  }
  let m = reduce(mc, lid, true);
  let w = select(0.0, exp(mc - m), lid < parts);
  cb_w[lid] = w;
  let inv = 1.0 / reduce(w * lc, lid, false);
  for (var i = lid; i < hd; i += 256u) {
    var o = 0.0;
    for (var c = 0u; c < parts; c++) {
      let wc = cb_w[c];
      if (wc > 0.0) { o += wc * cb_part[base + c * stride + i]; }
    }
    cb_o[out_base + i] = o * inv;
  }
}

// @section gemma3_rms_add
// Gemma 3 in-place residual add of RMSNorm(t, w).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let cols = p.cols;
  let base = p.offset + wg.x * cols;
  var s = 0.0;
  for (var i = lid; i < cols; i += 256u) {
    let v = ra_t[base + i];
    s += v * v;
  }
  let r = inverseSqrt(reduce(s, lid, false) / f32(cols) + p.eps);
  for (var i = lid; i < cols; i += 256u) {
    ra_x[base + i] += ra_t[base + i] * r * ra_w[i];
  }
}
