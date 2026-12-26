// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

// @section g4_attend_row
// Shared online-softmax causal attention helper over Gemma 4 F16-packed KV caches (head_dim <= 512).

const G4_TILE: u32 = 256u;
var<workgroup> g4_w: array<f32, 256>;

fn g4_attend_row(row: u32, h: u32, pos: u32, base: u32, lid: u32) {
  let hd = p.head_dim;
  let heads = p.heads;
  let kvh = p.kv_heads;
  let kh = h / (heads / kvh);
  let qb = row * heads * hd + h * hd;
  let ob = qb;
  var start = 0u;
  if (p.window != 0u && pos + 1u > p.window) {
    start = pos + 1u - p.window;
  }
  let count = pos + 1u - start;
  let pairs = hd / 2u;

  let c0 = lid;
  let c1 = lid + 64u;
  let c2 = lid + 128u;
  let c3 = lid + 192u;
  var o0 = vec2(0.0);
  var o1 = vec2(0.0);
  var o2 = vec2(0.0);
  var o3 = vec2(0.0);
  var mx = -3.0e38;
  var lsum = 0.0;

  let tiles = (count + G4_TILE - 1u) / G4_TILE;
  for (var tile = 0u; tile < tiles; tile++) {
    let t0 = tile * G4_TILE;
    let tn = min(G4_TILE, count - t0);
    for (var t = lid; t < tn; t += 64u) {
      let kw = (((base + start + t0 + t) * kvh + kh) * hd) / 2u;
      var s = 0.0;
      for (var i = 0u; i < pairs; i++) {
        let kp = unpack2x16float(g4_k[kw + i]);
        s += dot(vec2(g4_q[qb + 2u * i], g4_q[qb + 2u * i + 1u]), kp);
      }
      g4_w[t] = s;
    }
    workgroupBarrier();
    var tm = -3.0e38;
    for (var t = lid; t < tn; t += 64u) {
      tm = max(tm, g4_w[t]);
    }
    let nm = max(mx, max64(tm, lid));
    let corr = exp(mx - nm);
    mx = nm;
    lsum *= corr;
    o0 *= corr;
    o1 *= corr;
    o2 *= corr;
    o3 *= corr;
    for (var t = lid; t < tn; t += 64u) {
      let w = exp(g4_w[t] - mx);
      g4_w[t] = w;
      lsum += w;
    }
    workgroupBarrier();
    for (var t = 0u; t < tn; t++) {
      let w = g4_w[t];
      let vw = (((base + start + t0 + t) * kvh + kh) * hd) / 2u;
      if (c0 < pairs) {
        o0 += w * unpack2x16float(g4_v[vw + c0]);
      }
      if (c1 < pairs) {
        o1 += w * unpack2x16float(g4_v[vw + c1]);
      }
      if (c2 < pairs) {
        o2 += w * unpack2x16float(g4_v[vw + c2]);
      }
      if (c3 < pairs) {
        o3 += w * unpack2x16float(g4_v[vw + c3]);
      }
    }
    workgroupBarrier();
  }

  let total = sum64(lsum, lid);
  let s = select(0.0, 1.0 / total, total > 0.0);
  if (c0 < pairs) {
    g4_o[ob + 2u * c0] = o0.x * s;
    g4_o[ob + 2u * c0 + 1u] = o0.y * s;
  }
  if (c1 < pairs) {
    g4_o[ob + 2u * c1] = o1.x * s;
    g4_o[ob + 2u * c1 + 1u] = o1.y * s;
  }
  if (c2 < pairs) {
    g4_o[ob + 2u * c2] = o2.x * s;
    g4_o[ob + 2u * c2 + 1u] = o2.y * s;
  }
  if (c3 < pairs) {
    g4_o[ob + 2u * c3] = o3.x * s;
    g4_o[ob + 2u * c3 + 1u] = o3.y * s;
  }
}

// @section g4_gelu_mul
// Gemma 4 GeGLU / PLE gate: o[row][i] = gelu_tanh(a[row][i]) * b[row * b_stride + b_off + i].

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = wg.x * 256u + lid;
  if (i < p.cols) {
    let row = wg.y;
    g4_o[row * p.cols + i] = gelu_tanh(g4_a[row * p.cols + i]) * g4_b[row * p.b_stride + p.b_off + i];
  }
}

// @section g4_ple
// Gemma 4 per-layer input mix: o = (ctx + tok * tok_scale) * scale.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = (wg.y * 65535u + wg.x) * 256u + lid;
  if (i < p.n) {
    g4_o[i] = (g4_ctx[i] + g4_tok[i] * p.tok_scale) * p.scale;
  }
}

// @section g4_rms_add_scale
// Gemma 4 post-norm residual add with optional output scale: dst = (x + rms_norm(out, w)) * scale.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let cols = p.cols;
  let base = wg.x * cols;
  var sq = 0.0;
  for (var i = lid; i < cols; i += 64u) {
    let v = g4_out[base + i];
    sq += v * v;
  }
  let inv = inverseSqrt(sum64(sq, lid) / f32(cols) + p.eps);
  let s = p.scale;
  for (var i = lid; i < cols; i += 64u) {
    g4_dst[base + i] = (g4_x[base + i] + g4_out[base + i] * inv * g4_w[i]) * s;
  }
}

// @section g4_pack
// Gemma 4 F16 KV row packer: packs F32 rows as F16 pairs into dst starting at row dst_row.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = wg.x * 256u + lid;
  if (i < p.pairs) {
    let row = wg.y;
    let s = row * p.src_stride + i * 2u;
    g4_dst[(p.dst_row + row) * p.pairs + i] = pack2x16float(vec2<f32>(g4_src[s], g4_src[s + 1u]));
  }
}

// @section g4_pack_rows
// Gemma 4 batched F16 KV row packer: one row per lane at pos[row], lane caches dst_row rows apart.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = wg.x * 256u + lid;
  if (i < p.pairs) {
    let row = wg.y;
    let s = row * p.src_stride + i * 2u;
    let at = (row * p.dst_row + g4_pos[row]) * p.pairs + i;
    g4_dst[at] = pack2x16float(vec2<f32>(g4_src[s], g4_src[s + 1u]));
  }
}

// @section g4_head_norm_rows
// Gemma 4 per-head RMS norm followed by NeoX RoPE at per-row position pos[wg.y].

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let hd = p.hd;
  let half = hd / 2u;
  let at = wg.y * p.stride + p.first + wg.x * hd;
  var s = 0.0;
  for (var i = lid; i < hd; i += 64u) {
    let v = g4_x[at + i];
    s += v * v;
  }
  let r = 1.0 / sqrt(sum64(s, lid) / f32(hd) + p.eps);
  let t = g4_pos[wg.y] * hd;
  for (var i = lid; i < half; i += 64u) {
    let rot = rope_rot(
      g4_x[at + i] * r * g4_w[p.w_off + i],
      g4_x[at + half + i] * r * g4_w[p.w_off + half + i],
      g4_table[t + i],
      g4_table[t + half + i],
    );
    g4_x[at + i] = rot.x;
    g4_x[at + half + i] = rot.y;
  }
}

// @section g4_attend_rows
// Gemma 4 causal attention: row r at position p.pos + r, cache starting at p.base.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  g4_attend_row(wg.y, wg.x, p.pos + wg.y, p.base, lid);
}

// @section g4_attend_rows_pos
// Gemma 4 batched causal attention: row r at g4_pos[r], lane cache stride p.base.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  g4_attend_row(wg.y, wg.x, g4_pos[wg.y], wg.y * p.base, lid);
}
