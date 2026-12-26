// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

// @section decode_attend
// Decoder causal GQA attention over a transposed F16 K/V cache.

var<workgroup> att_q: array<f32, 128>;
var<workgroup> att_s: array<f32, 256>;
var<workgroup> rv: array<vec2<f32>, 256>;

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hd = p.dim;
  let pairs = hd / 2u;
  let h = wg.y;
  let r = wg.z;
  let group = max(p.group, 1u);
  let kv = h / group;
  let k0 = p.kv_off + kv * pairs * p.cols;
  let v_stride = num_workgroups.y / group * pairs;
  let v0 = p.kv_off + v_stride * p.cols + kv * pairs;
  for (var i = lid; i < hd; i += 256u) {
    att_q[i] = to_half(at_q[(p.src + r) * p.stride + h * hd + i]);
  }
  workgroupBarrier();
  let j0 = wg.x * KEYS;
  let keys = p.n + r + 1u - num_workgroups.z;
  var n = 0u;
  if (keys > j0) {
    n = min(keys - j0, KEYS);
  }
  var x = -3.0e38;
  if (lid < n) {
    x = kv_dot_k(k0 + j0 + lid, p.cols, pairs) * p.scale;
  }
  let m = reduce(x, lid, true);
  var e = 0.0;
  if (lid < n) {
    e = exp(x - m);
  }
  att_s[lid] = e;
  let l = reduce(e, lid, false);
  let groups = 256u / pairs;
  let c = lid % pairs;
  let g = lid / pairs;
  var o = vec2(0.0);
  if (g < groups) {
    o = kv_v_acc(v0 + j0 * v_stride + c, v_stride, g, groups, n);
  }
  rv[lid] = o;
  workgroupBarrier();
  let parts = (p.n + KEYS - 1u) / KEYS;
  let part = ((r * num_workgroups.y + h) * parts + wg.x) * (hd + 2u);
  if (lid < pairs) {
    var t = vec2(0.0);
    for (var k = 0u; k < groups; k++) {
      t += rv[k * pairs + lid];
    }
    if (parts == 1u) {
      let at = ((p.src + r) * num_workgroups.y + h) * hd + 2u * lid;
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

// @section decode_combine
// Decoder split-attention combine (matches emit_combine with wg=128, has_p1_and_gt256=true).

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hd = p.dim;
  let parts = (p.n + KEYS - 1u) / KEYS;
  let head = wg.y * num_workgroups.x + wg.x;
  let stride = hd + 2u;
  let base = head * parts * stride;
  let out_base = (p.src * num_workgroups.x + head) * hd;
  if (parts == 1u) {
    for (var i = lid; i < hd; i += 128u) {
      cb_o[out_base + i] = cb_part[base + i] / cb_part[base + hd + 1u];
    }
  } else if (parts <= 128u) {
    let inv = combine_weights_128(base, stride, hd, parts, lid);
    for (var i = lid; i < hd; i += 128u) {
      var o = 0.0;
      for (var c = 0u; c < parts; c++) {
        o += cb_w[c] * cb_part[base + c * stride + i];
      }
      cb_o[out_base + i] = o * inv;
    }
  } else if (parts > 256u) {
    if (lid == 0u) {
      var m = -3.0e38;
      for (var c = 0u; c < parts; c++) { m = max(m, cb_part[base + c * stride + hd]); }
      var l = 0.0;
      for (var c = 0u; c < parts; c++) {
        let at = base + c * stride + hd;
        l += exp(cb_part[at] - m) * cb_part[at + 1u];
      }
      cb_w[0] = m;
      cb_w[1] = 1.0 / l;
    }
    workgroupBarrier();
    let m = cb_w[0];
    let inv = cb_w[1];
    for (var i = lid; i < hd; i += 128u) {
      var o = 0.0;
      for (var c = 0u; c < parts; c++) {
        let w = exp(cb_part[base + c * stride + hd] - m) * inv;
        o += w * cb_part[base + c * stride + i];
      }
      cb_o[out_base + i] = o;
    }
  } else {
    combine_weights_256(base, stride, hd, parts, lid);
    for (var i = lid; i < hd; i += 128u) {
      var o = 0.0;
      for (var c = 0u; c < parts; c++) {
        o += cb_w[c] * cb_part[base + c * stride + i];
      }
      cb_o[out_base + i] = o;
    }
  }
}

// @section decode_pack
// Packs K (transposed) and V (row-major) F32 rows into an F16 KV cache.

var<workgroup> pk_tile: array<u32, 272>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let half = p.dim / 2u;
  if (p.rows == 1u) {
    let i = wg.x * 256u + lid;
    if (i < p.dim) {
      let x = p.src + 2u * i;
      var at = i * p.cols + p.col;
      if (i >= half) {
        at = half * p.cols + p.col * half + i - half;
      }
      pk_y[p.kv_off + at] = pack_half2(pk_x[x], pk_x[x + 1u]);
    }
  } else {
    let tx = lid & 15u;
    let ty = lid >> 4u;
    let j0 = wg.x * 16u;
    let i0 = wg.y * 16u;
    let jr = j0 + ty;
    let ir = i0 + tx;
    var packed = 0u;
    if (jr < p.rows && ir < p.dim) {
      let x = p.src + jr * p.stride + 2u * ir;
      packed = pack_half2(pk_x[x], pk_x[x + 1u]);
    }
    if (i0 >= half) {
      if (jr < p.rows && ir < p.dim) {
        pk_y[p.kv_off + half * p.cols + (p.col + jr) * half + ir - half] = packed;
      }
    } else if (i0 + 15u < half) {
      pk_tile[ty * 17u + tx] = packed;
      workgroupBarrier();
      let iw = i0 + ty;
      let jw = j0 + tx;
      if (jw < p.rows && iw < p.dim) {
        pk_y[p.kv_off + iw * p.cols + p.col + jw] = pk_tile[tx * 17u + ty];
      }
    } else if (jr < p.rows && ir < p.dim) {
      var at = ir * p.cols + p.col + jr;
      if (ir >= half) {
        at = half * p.cols + (p.col + jr) * half + ir - half;
      }
      pk_y[p.kv_off + at] = packed;
    }
  }
}
