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

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hd = p.hd;
  let pairs = hd / 2u;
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
  let n = select(0u, min(keys - j0, KEYS), keys > j0);
  let start = select(0u, max(keys, p.window) - p.window, p.window > 0u && keys > p.window);
  let ml = gqa_attend_block(
    (j0 + lid) * stride + kv * pairs,
    1u,
    pairs,
    p.scale,
    k_len + kv * pairs + j0 * stride,
    stride,
    n,
    lid < n && j0 + lid >= start,
    lid,
  );

  let parts = (p.keys + KEYS - 1u) / KEYS;
  let part = ((r * num_workgroups.y + h) * parts + wg.x) * (hd + 2u);
  if (lid < pairs) {
    let t = gqa_sum_v(pairs, lid);
    if (parts == 1u) {
      let at = ((p.first + r) * num_workgroups.y + h) * hd + 2u * lid;
      at_o[at] = t.x / ml.y;
      at_o[at + 1u] = t.y / ml.y;
    } else {
      at_part[part + 2u * lid] = t.x;
      at_part[part + 2u * lid + 1u] = t.y;
    }
  }
  if (lid == 0u) {
    at_part[part + hd] = ml.x;
    at_part[part + hd + 1u] = ml.y;
  }
}

// @section gemma3_combine
// Gemma 3 split-attention combine (matches emit_combine with wg=256, check_wc_pos=true).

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
  let inv = combine_weights_wg(base, stride, hd, parts, lid);
  for (var i = lid; i < hd; i += 256u) {
    cb_o[out_base + i] = combine_sum(base, stride, parts, i, true) * inv;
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
