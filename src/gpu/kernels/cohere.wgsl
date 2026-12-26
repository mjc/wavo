// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

// @section cohere_norm_rotate_pair
// Shared Cohere head-norm + NeoX rotary pair helper.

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

// @section cohere_head_norm
// RMS norm of head wg.x of row wg.y in place, with optional NeoX rotary embedding.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let hd = p.hd;
  let half = hd / 2u;
  let at = wg.y * p.stride + p.first + wg.x * hd;
  // mode == 3: no learned norm, only the rotation (a model without q/k head norms). The reduction
  // still runs (a barrier is never under a branch), but its result and the weights are ignored.
  let skip = p.mode == 3u;
  let e = select(p.w_off, p.w_off + hd, wg.x >= p.split);
  var s = 0.0;
  for (var i = lid; i < hd; i += 64u) {
    let v = hn_x[at + i];
    s += v * v;
  }
  let r = select(1.0, 1.0 / sqrt(sum64(s, lid) / f32(hd) + p.eps), !skip);
  let t = (p.pos + wg.y) * hd;
  for (var i = lid; i < half; i += 64u) {
    let i0 = select(i, 2u * i, skip);
    let i1 = select(half + i, 2u * i + 1u, skip);
    let w0 = select(hn_w[e + i], 1.0, skip);
    let w1 = select(hn_w[e + half + i], 1.0, skip);
    if (p.mode == 1u || p.mode == 2u || skip) {
      let rot = norm_rotate_pair(
        hn_x[at + i0],
        hn_x[at + i1],
        w0,
        w1,
        hn_t[t + i],
        hn_t[t + half + i],
        r,
        p.mode == 2u,
      );
      hn_x[at + i0] = rot.x;
      hn_x[at + i1] = rot.y;
    } else {
      hn_x[at + i0] = hn_x[at + i0] * r * w0;
      hn_x[at + i1] = hn_x[at + i1] * r * w1;
    }
  }
}

// @section cohere_qkv_norm_pack
// Fused single-token q_norm + k_norm + NeoX RoPE + F16 KV cache pack for GQA decoder steps.

var<workgroup> qp_tmp: array<f32, 128>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let heads = p.heads;
  let kvh = p.kv_heads;
  let hd = p.hd;
  let half = hd / 2u;
  let pairs = half;
  let cols = p.cols;
  let pos = p.pos;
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
  } else {
    let is_k = h >= heads;
    let idx = select(h, h - heads, is_k);
    let at = select(idx * hd, q_len + idx * hd, is_k);
    // skip_norm == 1: no learned head norm, only the rotation. The reduction still runs (a barrier
    // is never under a branch), but its result is ignored.
    let skip = p.skip_norm == 1u;
    let w_off = select(select(0u, hd, is_k), 0u, skip);
    var s = 0.0;
    for (var i = lid; i < hd; i += 64u) {
      let v = hn_x[at + i];
      s += v * v;
    }
    let r = select(inverseSqrt(sum64(s, lid) / f32(hd) + p.eps), 1.0, skip);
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
        p.rope_first == 1u,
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
}

// @section cohere_swiglu_rows
// SwiGLU over rows: y[r][c] = SiLU(gate) * x for split ([x | gate]) or interleaved rows.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c = wg.x * 256u + lid;
  if (c < p.ch) {
    if (p.interleaved == 1u) {
      let base = wg.y * 2u * p.ch + 2u * c;
      sw_y[wg.y * p.ch + c] = silu(sw_h[base + 1u]) * sw_h[base];
    } else {
      sw_y[wg.y * p.ch + c] = silu(sw_h[wg.y * 2u * p.ch + p.ch + c]) * sw_h[wg.y * 2u * p.ch + c];
    }
  }
}
