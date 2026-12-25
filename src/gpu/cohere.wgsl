// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Cohere Transcribe kernels over time-major F32 activations: the RMS norm of each attention head
// (q_norm and k_norm) with the rotary embedding after it, and SwiGLU over rows.

var<workgroup> red: array<f32, 64>;

fn norm_rotate_pair(
  x0: f32,
  x1: f32,
  w0: f32,
  w1: f32,
  cs: f32,
  sn: f32,
  r: f32,
  rope_first: bool,
) -> vec2<f32> {
  if (rope_first) {
    let rot = rope_rot(x0 * r, x1 * r, cs, sn);
    return vec2(rot.x * w0, rot.y * w1);
  }
  return rope_rot(x0 * r * w0, x1 * r * w1, cs, sn);
}

// Head wg.x of row wg.y in place: x · w / √(mean(x²) + eps) over its hd values, then with g = 1
// pairs (i, i + hd/2) by the table's [position][cos | sin] of hd/2 frequencies each, at position
// f + wg.y. a: floats per row, b: the first head's first float, c: hd, d: eps bits, e: the norm's
// offset in w, f: the first position, g: 1 to norm then rotate, 2 to rotate then norm, 3 to
// rotate only (no learned norm), h: the first head normed by the hd values after e instead
// (k's heads after q's).

@group(0) @binding(0) var<storage, read_write> hn_x: array<f32>;
@group(0) @binding(1) var<storage, read> hn_w: array<f32>;
@group(0) @binding(2) var<storage, read> hn_t: array<f32>;

@compute @workgroup_size(64)
fn head_norm(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let hd = p.c;
  let half = hd / 2u;
  let at = wg.y * p.a + p.b + wg.x * hd;
  // g == 3: no learned norm, only the rotation (a model without q/k head norms). The reduction
  // still runs (a barrier is never under a branch), but its result and the weights are ignored.
  let skip = p.g == 3u;
  let e = select(p.e, p.e + hd, wg.x >= p.h);
  var s = 0.0;
  for (var i = lid; i < hd; i += 64u) {
    let v = hn_x[at + i];
    s += v * v;
  }
  let r = select(1.0, 1.0 / sqrt(total(s, lid) / f32(hd) + bitcast<f32>(p.d)), !skip);
  let t = (p.f + wg.y) * hd;
  for (var i = lid; i < half; i += 64u) {
    let i0 = select(i, 2u * i, skip);
    let i1 = select(half + i, 2u * i + 1u, skip);
    let w0 = select(hn_w[e + i], 1.0, skip);
    let w1 = select(hn_w[e + half + i], 1.0, skip);
    if (p.g == 1u || p.g == 2u || skip) {
      let rot = norm_rotate_pair(
        hn_x[at + i0],
        hn_x[at + i1],
        w0,
        w1,
        hn_t[t + i],
        hn_t[t + half + i],
        r,
        p.g == 2u,
      );
      hn_x[at + i0] = rot.x;
      hn_x[at + i1] = rot.y;
    } else {
      hn_x[at + i0] = hn_x[at + i0] * r * w0;
      hn_x[at + i1] = hn_x[at + i1] * r * w1;
    }
  }
}

// SwiGLU over rows: y[r][c] = SiLU(gate) · x for c < a, rows of h 2·a wide.
// b == 0: h is [x | gate]; b == 1: h is interleaved [x0, gate0, x1, gate1, ...]. Grid: (a / 256, rows).

@group(0) @binding(0) var<storage, read> sw_h: array<f32>;
@group(0) @binding(1) var<storage, read_write> sw_y: array<f32>;

@compute @workgroup_size(256)
fn swiglu_rows(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c = wg.x * 256u + lid;
  if (c < p.a) {
    if (p.b == 1u) {
      let base = wg.y * 2u * p.a + 2u * c;
      sw_y[wg.y * p.a + c] = silu(sw_h[base + 1u]) * sw_h[base];
    } else {
      sw_y[wg.y * p.a + c] = silu(sw_h[wg.y * 2u * p.a + p.a + c]) * sw_h[wg.y * 2u * p.a + c];
    }
  }
}

// Fused single-token q_norm + k_norm + NeoX RoPE + F16 KV cache pack for GQA decoder steps.
// Grid: (heads + 2 * kv_heads, 1, 1).
// a: heads, b: kv_heads, c: hd, d: eps bits, e: cache cols, f: pos, g: 1 to rotate before norm,
// h: 1 to skip the learned head norm (rotate only).

@group(0) @binding(3) var<storage, read_write> qp_kv: array<u32>;

var<workgroup> qp_tmp: array<f32, 128>;

@compute @workgroup_size(64)
fn qkv_norm_pack(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let heads = p.a;
  let kvh = p.b;
  let hd = p.c;
  let half = hd / 2u;
  let pairs = half;
  let cols = p.e;
  let pos = p.f;
  let kv_pairs = kvh * pairs;
  let q_len = heads * hd;
  let kv_len = kvh * hd;
  let h = wg.x;

  if (h >= heads + kvh) {
    let vh = h - heads - kvh;
    let src = q_len + kv_len + vh * hd;
    let dst = kv_pairs * cols + pos * kv_pairs + vh * pairs;
    for (var i = lid; i < pairs; i += 64u) {
      qp_kv[dst + i] = pack_half2(hn_x[src + 2u * i], hn_x[src + 2u * i + 1u]);
    }
    return;
  }

  let is_k = h >= heads;
  let idx = select(h, h - heads, is_k);
  let at = select(idx * hd, q_len + idx * hd, is_k);
  // h == 1: no learned head norm, only the rotation (a model without q/k head norms). The
  // reduction still runs (a barrier is never under a branch), but its result is ignored.
  let skip = p.h == 1u;
  let w_off = select(select(0u, hd, is_k), 0u, skip);
  var s = 0.0;
  for (var i = lid; i < hd; i += 64u) {
    let v = hn_x[at + i];
    s += v * v;
  }
  let r = select(inverseSqrt(total(s, lid) / f32(hd) + bitcast<f32>(p.d)), 1.0, skip);
  let t = pos * hd;
  for (var i = lid; i < half; i += 64u) {
    let i0 = select(i, 2u * i, skip);
    let i1 = select(half + i, 2u * i + 1u, skip);
    let w0 = select(hn_w[w_off + i], 1.0, skip);
    let w1 = select(hn_w[w_off + half + i], 1.0, skip);
    let rot = norm_rotate_pair(
      hn_x[at + i0],
      hn_x[at + i1],
      w0,
      w1,
      hn_t[t + i],
      hn_t[t + half + i],
      r,
      p.g == 1u,
    );
    if (is_k) {
      qp_tmp[i0] = rot.x;
      qp_tmp[i1] = rot.y;
    } else {
      hn_x[at + i0] = rot.x;
      hn_x[at + i1] = rot.y;
    }
  }
  if (is_k) {
    workgroupBarrier();
    let dst_base = idx * pairs * cols + pos;
    for (var i = lid; i < pairs; i += 64u) {
      qp_kv[dst_base + i * cols] = pack_half2(qp_tmp[2u * i], qp_tmp[2u * i + 1u]);
    }
  }
}
