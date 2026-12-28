// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

// @section tdt_common
// Shared Q8_0 scale/dot helpers for Parakeet TDT GPU-resident decoding.

fn tdt_scale(block: u32) -> f32 {
  let s = unpack2x16float(scales[block / 2u]);
  return select(s.x, s.y, (block & 1u) == 1u);
}

fn tdt_dot8(row: u32, k: u32, j: u32, a0: vec4<f32>, a1: vec4<f32>) -> f32 {
  let x = row * k + 8u * j;
  let q = x / 4u;
  let d = dot(vec4<f32>(unpack4xI8(w[q])), a0) + dot(vec4<f32>(unpack4xI8(w[q + 1u])), a1);
  return d * tdt_scale(x / 32u);
}

fn tdt_group_sum(v: f32, lid: u32) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  let lane = lid % 32u;
  let base = lid - lane;
  if (lane < 16u) { red[lid] = red[lid] + red[lid + 16u]; }
  workgroupBarrier();
  if (lane < 8u) { red[lid] = red[lid] + red[lid + 8u]; }
  workgroupBarrier();
  if (lane < 4u) { red[lid] = red[lid] + red[lid + 4u]; }
  workgroupBarrier();
  if (lane < 2u) { red[lid] = red[lid] + red[lid + 2u]; }
  workgroupBarrier();
  let out = red[base] + red[base + 1u];
  workgroupBarrier();
  return out;
}

// @section tdt_embed
// Writes row `st[2]` of Q8_0 `pred.embed` into `x[..k]`, or zeros when `st[8] != 0`.
// Skips all work when `st[7] != 0` (done) or `st[3] == 0` (no token emitted).

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let is_on = st[7] == 0u && st[3] != 0u;
  if (!is_on) { return; }
  let q = wg.x * 64u + lid;
  let nq = p.k / 4u;
  if (q >= nq) { return; }
  if (st[8] != 0u) {
    x4[q] = vec4<f32>(0.0);
    return;
  }
  let row = st[2];
  let elem = row * p.k + q * 4u;
  let d = tdt_scale(elem / 32u);
  x4[q] = vec4<f32>(unpack4xI8(w[elem / 4u])) * d;
}

// @section tdt_gemv_cond
// Conditional Q8_0 matvec: `out[row] = dot(W[row], a) + (add_bias ? bias[row] : 0)`.
// Early-exits weight loads when `st[7] != 0` or `st[3] == 0`, keeping barriers uniform.

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let is_on = st[7] == 0u && st[3] != 0u;
  let lane = lid % 32u;
  let row = wg.x * 8u + lid / 32u;
  var s = 0.0;
  if (is_on && row < p.n) {
    let nj = p.k / 8u;
    var j = lane;
    let ab = p.a_off;
    for (; j + 96u < nj; j += 128u) {
      let a0 = a4[ab + 2u * j];
      let a1 = a4[ab + 2u * j + 1u];
      s += tdt_dot8(row, p.k, j, a0, a1);
      let j1 = j + 32u;
      s += tdt_dot8(row, p.k, j1, a4[ab + 2u * j1], a4[ab + 2u * j1 + 1u]);
      let j2 = j + 64u;
      s += tdt_dot8(row, p.k, j2, a4[ab + 2u * j2], a4[ab + 2u * j2 + 1u]);
      let j3 = j + 96u;
      s += tdt_dot8(row, p.k, j3, a4[ab + 2u * j3], a4[ab + 2u * j3 + 1u]);
    }
    for (; j < nj; j += 32u) {
      s += tdt_dot8(row, p.k, j, a4[ab + 2u * j], a4[ab + 2u * j + 1u]);
    }
  }
  let t = tdt_group_sum(s, lid);
  if (is_on && lane == 0u && row < p.n) {
    let b = select(0.0, bias[row], p.add_bias != 0u);
    out[row] = t + b;
  }
}

// @section tdt_lstm_update
// One conditional LSTM layer update over `k` hidden units:
// `nc = sig(f) * c + sig(i) * tanh(g)`, `nh = sig(o) * tanh(nc)`, copying `nh` to `x`.

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let is_on = st[7] == 0u && st[3] != 0u;
  if (!is_on) { return; }
  let k = wg.x * 256u + lid;
  let n = p.k;
  if (k >= n) { return; }
  let gi = gx[k] + gh[k];
  let gf = gx[n + k] + gh[n + k];
  let gg = gx[2u * n + k] + gh[2u * n + k];
  let go = gx[3u * n + k] + gh[3u * n + k];
  let base = p.layer * 2u * n;
  let c = state[base + n + k];
  let si = 1.0 / (1.0 + exp(-gi));
  let sf = 1.0 / (1.0 + exp(-gf));
  let so = 1.0 / (1.0 + exp(-go));
  let nc = sf * c + si * tanh_f(gg);
  let nh = so * tanh_f(nc);
  state[base + k] = nh;
  state[base + n + k] = nc;
  x[k] = nh;
}

// @section tdt_joint_out
// Fused `z = relu(enc[st[0]] + pred)` + Q8_0 matvec + bias.
// When `p.write_logits == 0`, writes per-workgroup lowest-index token `(val_bits, idx)` max to
// `part[2*wg .. 2*wg+1]` and duration logits directly to `part[dur_off + (row - classes)]`.
// When `p.write_logits != 0` (hotwords), writes raw logits to `part[row]`.

var<workgroup> wg_vals: array<f32, 8>;
var<workgroup> wg_idxs: array<u32, 8>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let is_on = st[7] == 0u;
  let lane = lid % 32u;
  let grp = lid / 32u;
  let row = wg.x * 8u + grp;
  let classes = st[13];
  let n_dur = st[14];
  let total = classes + n_dur;
  let t_idx = st[0];
  let enc_base = t_idx * (p.enc_stride / 4u);
  var s = 0.0;
  if (is_on && row < total) {
    let nj = p.k / 8u;
    var j = lane;
    for (; j + 96u < nj; j += 128u) {
      let a0 = max(vec4<f32>(0.0), enc4[enc_base + 2u * j] + pred4[2u * j]);
      let a1 = max(vec4<f32>(0.0), enc4[enc_base + 2u * j + 1u] + pred4[2u * j + 1u]);
      s += tdt_dot8(row, p.k, j, a0, a1);
      let j1 = j + 32u;
      let b0 = max(vec4<f32>(0.0), enc4[enc_base + 2u * j1] + pred4[2u * j1]);
      let b1 = max(vec4<f32>(0.0), enc4[enc_base + 2u * j1 + 1u] + pred4[2u * j1 + 1u]);
      s += tdt_dot8(row, p.k, j1, b0, b1);
      let j2 = j + 64u;
      let c0 = max(vec4<f32>(0.0), enc4[enc_base + 2u * j2] + pred4[2u * j2]);
      let c1 = max(vec4<f32>(0.0), enc4[enc_base + 2u * j2 + 1u] + pred4[2u * j2 + 1u]);
      s += tdt_dot8(row, p.k, j2, c0, c1);
      let j3 = j + 96u;
      let d0 = max(vec4<f32>(0.0), enc4[enc_base + 2u * j3] + pred4[2u * j3]);
      let d1 = max(vec4<f32>(0.0), enc4[enc_base + 2u * j3 + 1u] + pred4[2u * j3 + 1u]);
      s += tdt_dot8(row, p.k, j3, d0, d1);
    }
    for (; j < nj; j += 32u) {
      let a0 = max(vec4<f32>(0.0), enc4[enc_base + 2u * j] + pred4[2u * j]);
      let a1 = max(vec4<f32>(0.0), enc4[enc_base + 2u * j + 1u] + pred4[2u * j + 1u]);
      s += tdt_dot8(row, p.k, j, a0, a1);
    }
  }
  let val = tdt_group_sum(s, lid) + select(0.0, bias[row], is_on && row < total);
  if (p.write_logits != 0u) {
    if (is_on && lane == 0u && row < total) {
      part[row] = bitcast<u32>(val);
    }
  } else {
    if (lane == 0u) {
      wg_vals[grp] = val;
      wg_idxs[grp] = row;
      if (is_on && row >= classes && row < total) {
        part[st[15] + (row - classes)] = bitcast<u32>(val);
      }
    }
    workgroupBarrier();
    if (is_on && lid == 0u && wg.x * 8u < classes) {
      var best_v = wg_vals[0];
      var best_i = wg_idxs[0];
      for (var g = 1u; g < 8u; g++) {
        let gi = wg_idxs[g];
        if (gi < classes && wg_vals[g] > best_v) {
          best_v = wg_vals[g];
          best_i = gi;
        }
      }
      part[wg.x * 2u] = bitcast<u32>(best_v);
      part[wg.x * 2u + 1u] = best_i;
    }
  }
}

// @section tdt_step
// Reduces token workgroup maxima with lowest-index tie-break, picks duration, and advances the
// exact TDT greedy state (blank, zero duration, PerFrame/Global budget, Global ABABA cycle guard).

var<workgroup> red_v: array<f32, 256>;
var<workgroup> red_i: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  let is_on = st[7] == 0u;
  let tok_wgs = p.tok_wgs;
  var has = false;
  var bv = 0.0;
  var bi = 0u;
  if (is_on) {
    for (var w = lid; w < tok_wgs; w += 256u) {
      let v = bitcast<f32>(part[w * 2u]);
      let idx = part[w * 2u + 1u];
      if (!has || v > bv || (v == bv && idx < bi)) {
        has = true;
        bv = v;
        bi = idx;
      }
    }
  }
  // Unused lanes encode `idx = 0xFFFFFFFF` so they never win a tie.
  red_v[lid] = bv;
  red_i[lid] = select(0xFFFFFFFFu, bi, has);
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    if (lid < stride) {
      let li = red_i[lid];
      let ri = red_i[lid + stride];
      let lv = red_v[lid];
      let rv = red_v[lid + stride];
      let take_r = ri != 0xFFFFFFFFu && (li == 0xFFFFFFFFu || rv > lv || (rv == lv && ri < li));
      if (take_r) {
        red_v[lid] = rv;
        red_i[lid] = ri;
      }
    }
    workgroupBarrier();
  }
  if (!is_on || lid != 0u) {
    return;
  }

  var t = st[0];
  let frames = st[1];
  var symbols = st[4];
  var left = st[5];
  var out_len = st[6];
  let max_out = st[9];
  let global = st[10] != 0u;
  let max_symbols = st[11];
  let blank = st[12];
  let n_dur = st[14];
  let dur_off = st[15];

  var token = red_i[0];
  var best_d = 0u;
  var best_dv = bitcast<f32>(part[dur_off]);
  for (var d = 1u; d < n_dur; d++) {
    let dv = bitcast<f32>(part[dur_off + d]);
    if (dv > best_dv) {
      best_dv = dv;
      best_d = d;
    }
  }
  let dur = st[16u + best_d];

  if (global && dur == 0u && out_len >= 4u) {
    let a = out[2u * (out_len - 4u)];
    let b = out[2u * (out_len - 3u)];
    let c = out[2u * (out_len - 2u)];
    let c_frame = out[2u * (out_len - 2u) + 1u];
    let dd = out[2u * (out_len - 1u)];
    if (c_frame == t && a == c && b == dd && a == token) {
      token = blank;
    }
  }

  // Stop before overflowing `out` without committing or losing this decision.
  if (token != blank && out_len >= max_out) {
    st[3] = 0u;
    st[7] = 1u;
    return;
  }

  st[8] = 0u;
  if (token != blank) {
    out[2u * out_len] = token;
    out[2u * out_len + 1u] = t;
    out_len += 1u;
    st[2] = token;
    st[3] = 1u;
  } else {
    st[3] = 0u;
  }

  if (global) {
    left -= 1u;
    t += select(dur, max(dur, 1u), token == blank);
  } else {
    t += dur;
    symbols += 1u;
    if (dur != 0u) {
      symbols = 0u;
    } else if (symbols >= max_symbols || token == blank) {
      t += 1u;
      symbols = 0u;
    }
  }

  st[0] = t;
  st[4] = symbols;
  st[5] = left;
  st[6] = out_len;
  st[7] = u32(t >= frames || (global && left == 0u));
}

// @section tdt_step_boost
// Finds the raw token argmax over `part[0..classes]`, ranks non-negative `boost` candidates only
// when the raw argmax is non-blank, checks duration and ABABA cycle guards, and advances the
// packed Aho-Corasick state in `st[15]` only when a non-blank token is committed.

var<workgroup> red_v: array<f32, 256>;
var<workgroup> red_i: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  let is_on = st[7] == 0u;
  let classes = p.classes;
  var has = false;
  var bv = 0.0;
  var bi = 0u;
  if (is_on) {
    for (var i = lid; i < classes; i += 256u) {
      let v = bitcast<f32>(part[i]);
      if (!has || v > bv) {
        has = true;
        bv = v;
        bi = i;
      }
    }
  }
  // Unused lanes encode `idx = 0xFFFFFFFF` so they never win a tie.
  red_v[lid] = bv;
  red_i[lid] = select(0xFFFFFFFFu, bi, has);
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    if (lid < stride) {
      let li = red_i[lid];
      let ri = red_i[lid + stride];
      let lv = red_v[lid];
      let rv = red_v[lid + stride];
      let take_r = ri != 0xFFFFFFFFu && (li == 0xFFFFFFFFu || rv > lv || (rv == lv && ri < li));
      if (take_r) {
        red_v[lid] = rv;
        red_i[lid] = ri;
      }
    }
    workgroupBarrier();
  }
  if (!is_on || lid != 0u) {
    return;
  }

  var t = st[0];
  let frames = st[1];
  var symbols = st[4];
  var left = st[5];
  var out_len = st[6];
  let max_out = st[9];
  let global = st[10] != 0u;
  let max_symbols = st[11];
  let blank = st[12];
  let n_dur = st[14];
  var bstate = st[15];

  var token = red_i[0];
  var best_v = red_v[0];
  let n_states = boost[0];
  let child_off = boost[2];
  let bonus_off = boost[3];
  if (token != blank && bstate < n_states) {
    let b_base = 4u + 5u * bstate;
    let b_start = boost[b_base + 3u];
    let b_len = boost[b_base + 4u];
    for (var k = 0u; k < b_len; k++) {
      let p_idx = bonus_off + 2u * (b_start + k);
      let bt = boost[p_idx];
      let bonus = bitcast<f32>(boost[p_idx + 1u]);
      if (bt < classes && bt != blank) {
        let cand = bitcast<f32>(part[bt]) + bonus;
        if (cand > best_v || (cand == best_v && bt < token)) {
          best_v = cand;
          token = bt;
        }
      }
    }
  }

  var best_d = 0u;
  var best_dv = bitcast<f32>(part[classes]);
  for (var d = 1u; d < n_dur; d++) {
    let dv = bitcast<f32>(part[classes + d]);
    if (dv > best_dv) {
      best_dv = dv;
      best_d = d;
    }
  }
  let dur = st[16u + best_d];

  if (global && dur == 0u && out_len >= 4u) {
    let a = out[2u * (out_len - 4u)];
    let b = out[2u * (out_len - 3u)];
    let c = out[2u * (out_len - 2u)];
    let c_frame = out[2u * (out_len - 2u) + 1u];
    let dd = out[2u * (out_len - 1u)];
    if (c_frame == t && a == c && b == dd && a == token) {
      token = blank;
    }
  }

  // Stop before overflowing `out` without committing or advancing `bstate`.
  if (token != blank && out_len >= max_out) {
    st[3] = 0u;
    st[7] = 1u;
    return;
  }

  st[8] = 0u;
  if (token != blank) {
    out[2u * out_len] = token;
    out[2u * out_len + 1u] = t;
    out_len += 1u;
    st[2] = token;
    st[3] = 1u;
    if (bstate < n_states) {
      var cur = bstate;
      for (var step = 0u; step <= n_states; step++) {
        let node_base = 4u + 5u * cur;
        let c_start = boost[node_base + 1u];
        let c_len = boost[node_base + 2u];
        var lo = 0u;
        var hi = c_len;
        var found = false;
        var next_st = 0u;
        while (lo < hi) {
          let mid = (lo + hi) >> 1u;
          let cp = child_off + 2u * (c_start + mid);
          let ct = boost[cp];
          if (ct == token) {
            next_st = boost[cp + 1u];
            found = true;
            break;
          } else if (ct < token) {
            lo = mid + 1u;
          } else {
            hi = mid;
          }
        }
        if (found) {
          bstate = next_st;
          break;
        }
        if (cur == 0u) {
          bstate = 0u;
          break;
        }
        cur = boost[node_base];
      }
    }
  } else {
    st[3] = 0u;
  }

  if (global) {
    left -= 1u;
    t += select(dur, max(dur, 1u), token == blank);
  } else {
    t += dur;
    symbols += 1u;
    if (dur != 0u) {
      symbols = 0u;
    } else if (symbols >= max_symbols || token == blank) {
      t += 1u;
      symbols = 0u;
    }
  }

  st[0] = t;
  st[4] = symbols;
  st[5] = left;
  st[6] = out_len;
  st[7] = u32(t >= frames || (global && left == 0u));
  st[15] = bstate;
}
