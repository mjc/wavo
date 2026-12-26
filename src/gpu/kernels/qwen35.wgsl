// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

// @section q35_gdn_step
// Shared Gated DeltaNet recurrence step helpers (expects `gr_qkv`, `gr_state`, `gr_out`, `group_sum`).

fn gdn_step_128(
  m_in: vec4<f32>,
  q_base: u32,
  k_base: u32,
  v_val: f32,
  dec: f32,
  beta: f32,
  out_idx: u32,
  scale: f32,
  lid: u32,
) -> vec4<f32> {
  var m = m_in * dec;
  let k0 = gr_qkv[k_base + lid];
  let k1 = gr_qkv[k_base + lid + 32u];
  let k2 = gr_qkv[k_base + lid + 64u];
  let k3 = gr_qkv[k_base + lid + 96u];
  let pred = group_sum(m.x * k0 + m.y * k1 + m.z * k2 + m.w * k3, lid);
  let delta = (v_val - pred) * beta;
  m += vec4(k0, k1, k2, k3) * delta;
  let q0 = gr_qkv[q_base + lid];
  let q1 = gr_qkv[q_base + lid + 32u];
  let q2 = gr_qkv[q_base + lid + 64u];
  let q3 = gr_qkv[q_base + lid + 96u];
  let out_val = group_sum(m.x * q0 + m.y * q1 + m.z * q2 + m.w * q3, lid) * scale;
  if (lid == 0u) {
    gr_out[out_idx] = out_val;
  }
  return m;
}

fn gdn_step_generic(
  state_base: u32,
  q_base: u32,
  k_base: u32,
  v_val: f32,
  hd: u32,
  dec: f32,
  beta: f32,
  out_idx: u32,
  scale: f32,
  zero_prev: bool,
  lid: u32,
) {
  var pred_part = 0.0;
  for (var i = lid; i < hd; i += 32u) {
    let prev = select(gr_state[state_base + i], 0.0, zero_prev);
    let mv = prev * dec;
    gr_state[state_base + i] = mv;
    pred_part += mv * gr_qkv[k_base + i];
  }
  let pred = group_sum(pred_part, lid);
  let delta = (v_val - pred) * beta;
  var out_part = 0.0;
  for (var i = lid; i < hd; i += 32u) {
    let mv = gr_state[state_base + i] + delta * gr_qkv[k_base + i];
    gr_state[state_base + i] = mv;
    out_part += mv * gr_qkv[q_base + i];
  }
  let out_val = group_sum(out_part, lid) * scale;
  if (lid == 0u) {
    gr_out[out_idx] = out_val;
  }
}

// @section q35_attn_prep_impl
// Shared Q/K RMSNorm + partial NeoX RoPE + F16 KV pack helper (expects `ap_*` bindings, `sum64`, `rope_rot`, `pack_half2`).

var<workgroup> ap_tmp: array<f32, 256>;

fn attn_prep_impl(
  h: u32,
  row_base: u32,
  p_pos: u32,
  kv_lane_idx: u32,
  heads: u32,
  kvh: u32,
  hd: u32,
  rope_dim: u32,
  cols: u32,
  eps: f32,
  lid: u32,
) {
  let half_rot = rope_dim / 2u;
  let q_total = heads * 2u * hd;
  let kv_len = kvh * hd;
  let pairs = hd / 2u;
  let kv_pairs = kvh * pairs;
  let kv_lane = kv_lane_idx * kvh * hd * cols;

  if (h >= heads + kvh) {
    let vh = h - heads - kvh;
    let src = row_base + q_total + kv_len + vh * hd;
    let dst = kv_lane + kv_pairs * cols + p_pos * kv_pairs + vh * pairs;
    for (var i = lid; i < pairs; i += 64u) {
      ap_kv[dst + i] = pack_half2(ap_qkv[src + 2u * i], ap_qkv[src + 2u * i + 1u]);
    }
  } else {
    let is_k = h >= heads;
    let idx = select(h, h - heads, is_k);
    let at = row_base + select(idx * 2u * hd, q_total + idx * hd, is_k);
    let w_off = select(0u, hd, is_k);
    var s = 0.0;
    for (var i = lid; i < hd; i += 64u) {
      let v = ap_qkv[at + i];
      s += v * v;
    }
    let inv = inverseSqrt(sum64(s, lid) / f32(hd) + eps);
    let t = p_pos * rope_dim;
    for (var i = lid; i < half_rot; i += 64u) {
      let rot = rope_rot(
        ap_qkv[at + i] * inv * ap_w[w_off + i],
        ap_qkv[at + half_rot + i] * inv * ap_w[w_off + half_rot + i],
        ap_rope[t + i],
        ap_rope[t + half_rot + i],
      );
      if (is_k) {
        ap_tmp[i] = rot.x;
        ap_tmp[half_rot + i] = rot.y;
      } else {
        ap_qkv[at + i] = rot.x;
        ap_qkv[at + half_rot + i] = rot.y;
      }
    }
    for (var i = rope_dim + lid; i < hd; i += 64u) {
      let val = ap_qkv[at + i] * inv * ap_w[w_off + i];
      if (is_k) {
        ap_tmp[i] = val;
      } else {
        ap_qkv[at + i] = val;
      }
    }
    if (is_k) {
      workgroupBarrier();
      let dst_base = kv_lane + idx * pairs * cols + p_pos;
      for (var i = lid; i < pairs; i += 64u) {
        ap_kv[dst_base + i * cols] = pack_half2(ap_tmp[2u * i], ap_tmp[2u * i + 1u]);
      }
    }
  }
}

// @section q35_attend_impl
// Shared causal gated GQA attention helper over F16 KV cache (expects `at_*` bindings, `reduce`, `kv_dot_k`, `kv_v_acc`, `sigmoid`).

var<workgroup> att_q: array<f32, 256>;
var<workgroup> att_s: array<f32, 256>;
var<workgroup> att_rv: array<vec2<f32>, 256>;

fn attend_gated_impl(
  max_n: u32,
  part_row: u32,
  kv_lane_idx: u32,
  keys: u32,
  q_base: u32,
  out_head_base: u32,
  h: u32,
  hd: u32,
  scale: f32,
  cols: u32,
  group: u32,
  nwg_y: u32,
  wg_x: u32,
  lid: u32,
) {
  let pairs = hd / 2u;
  let kv = h / group;
  let v_stride = (nwg_y / group) * pairs;
  let kv_lane = kv_lane_idx * 2u * v_stride * cols;
  let k0 = kv_lane + kv * pairs * cols;
  let v0 = kv_lane + v_stride * cols + kv * pairs;
  if (lid < hd) {
    att_q[lid] = at_q[q_base + lid];
  }
  workgroupBarrier();

  let j0 = wg_x * KEYS;
  let n = select(0u, min(keys - j0, KEYS), keys > j0);
  var x = -3.0e38;
  if (lid < n) {
    x = kv_dot_k(k0 + j0 + lid, cols, pairs) * scale;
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
  att_rv[lid] = o;
  workgroupBarrier();

  let parts = (max_n + KEYS - 1u) / KEYS;
  let part = ((part_row * nwg_y + h) * parts + wg_x) * (hd + 2u);
  if (lid < pairs) {
    var t = vec2(0.0);
    for (var k = 0u; k < groups; k++) {
      t += att_rv[k * pairs + lid];
    }
    if (parts == 1u) {
      let gate_base = q_base + hd + 2u * lid;
      let at = out_head_base * hd + 2u * lid;
      at_o[at] = (t.x / l) * sigmoid(at_q[gate_base]);
      at_o[at + 1u] = (t.y / l) * sigmoid(at_q[gate_base + 1u]);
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

// @section q35_combine_gated_row
// Shared gated split-attention combine helper (expects `cb_part`, `cb_q`, `cb_o`, `reduce`, `sigmoid`).

var<workgroup> cb_w: array<f32, 256>;

fn combine_gated_row(
  hd: u32,
  parts: u32,
  base: u32,
  out_base: u32,
  gate_base: u32,
  lid: u32,
) {
  let stride = hd + 2u;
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
    cb_o[out_base + i] = (o * inv) * sigmoid(cb_q[gate_base + i]);
  }
}

// @section q35_conv_silu
// Causal depthwise conv1d + SiLU over `[rows][in_stride]`, updating state in place.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c = wg.x * 256u + lid;
  let conv_dim = p.conv_dim;
  if (c >= conv_dim) {
    return;
  }
  let rows = p.rows;
  let k = p.conv_k;
  let stride = p.in_stride;
  let start = p.start_row;
  let state_off = p.state_off;
  let reset = p.reset != 0u;
  if (k == 4u) {
    let sb = state_off + c * 3u;
    let wb = c * 4u;
    var s0 = select(cs_state[sb], 0.0, reset);
    var s1 = select(cs_state[sb + 1u], 0.0, reset);
    var s2 = select(cs_state[sb + 2u], 0.0, reset);
    let w0 = cs_w[wb];
    let w1 = cs_w[wb + 1u];
    let w2 = cs_w[wb + 2u];
    let w3 = cs_w[wb + 3u];
    for (var ri = 0u; ri < rows; ri++) {
      let r = start + ri;
      let x = cs_in[r * stride + c];
      let y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
      cs_out[r * conv_dim + c] = silu(y);
      s0 = s1;
      s1 = s2;
      s2 = x;
    }
    cs_state[sb] = s0;
    cs_state[sb + 1u] = s1;
    cs_state[sb + 2u] = s2;
    return;
  }
  let st_len = k - 1u;
  let sb = state_off + c * st_len;
  let wb = c * k;
  var st: array<f32, 16>;
  for (var i = 0u; i < st_len; i++) {
    st[i] = select(cs_state[sb + i], 0.0, reset);
  }
  for (var ri = 0u; ri < rows; ri++) {
    let r = start + ri;
    let x = cs_in[r * stride + c];
    var y = x * cs_w[wb + st_len];
    for (var i = 0u; i < st_len; i++) {
      y += st[i] * cs_w[wb + i];
    }
    cs_out[r * conv_dim + c] = silu(y);
    for (var i = 0u; i + 1u < st_len; i++) {
      st[i] = st[i + 1u];
    }
    if (st_len > 0u) {
      st[st_len - 1u] = x;
    }
  }
  for (var i = 0u; i < st_len; i++) {
    cs_state[sb + i] = st[i];
  }
}

// @section q35_gdn_prep
// Fused L2 norm of Q/K heads in `gp_qkv` plus decay `g` and `beta` in `gp_ba`.

fn softplus(x: f32) -> f32 {
  if (x > 0.0) {
    return x + log(1.0 + exp(-x));
  }
  return log(1.0 + exp(x));
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let r = wg.y;
  let hk_total = 2u * p.num_k_heads;
  if (wg.x < hk_total) {
    let hd = p.head_k_dim;
    let base = r * p.conv_dim + wg.x * hd;
    var s = 0.0;
    for (var i = lid; i < hd; i += 64u) {
      let v = gp_qkv[base + i];
      s += v * v;
    }
    let inv = inverseSqrt(sum64(s, lid) + p.eps);
    for (var i = lid; i < hd; i += 64u) {
      gp_qkv[base + i] *= inv;
    }
    return;
  }
  let hv = p.num_v_heads;
  let ba_base = r * p.ba_stride + p.ba_off;
  for (var h = lid; h < hv; h += 64u) {
    let alpha = gp_ba[ba_base + h];
    let beta_raw = gp_ba[ba_base + hv + h];
    let dt_bias = gp_dt_a[h];
    let ssm_a = gp_dt_a[hv + h];
    gp_ba[ba_base + h] = ssm_a * softplus(alpha + dt_bias);
    gp_ba[ba_base + hv + h] = sigmoid(beta_raw);
  }
}

// @section q35_gdn_recur
// Gated DeltaNet recurrence over `rows` tokens starting at `p.start_row` for one batch lane.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let rows = q35_rr_rows(p.rows_reset);
  let reset = q35_rr_reset(p.rows_reset) != 0u;
  let conv_dim = p.conv_dim;
  let num_k_heads = p.num_k_heads;
  let hd = p.hd;
  let num_v_heads = q35_hl_num_v_heads(p.head_lane);
  let lane = q35_hl_lane(p.head_lane);
  let ba_stride = q35_ba_stride(p.ba);
  let ba_off = q35_ba_off(p.ba);
  let scale = p.scale;
  let start_row = p.start_row;
  let j = wg.x;
  let hv = wg.y;
  let hk = hv % num_k_heads;
  let key_dim = num_k_heads * hd;
  let state_base = ((lane * num_v_heads + hv) * hd + j) * hd;

  if (hd == 128u) {
    var m = vec4(
      select(gr_state[state_base + lid], 0.0, reset),
      select(gr_state[state_base + lid + 32u], 0.0, reset),
      select(gr_state[state_base + lid + 64u], 0.0, reset),
      select(gr_state[state_base + lid + 96u], 0.0, reset),
    );
    for (var ri = 0u; ri < rows; ri++) {
      let r = start_row + ri;
      let row_qkv = r * conv_dim;
      let ba_row = r * ba_stride + ba_off;
      m = gdn_step_128(
        m,
        row_qkv + hk * 128u,
        row_qkv + key_dim + hk * 128u,
        gr_qkv[row_qkv + 2u * key_dim + hv * 128u + j],
        exp(gr_ba[ba_row + hv]),
        gr_ba[ba_row + num_v_heads + hv],
        (r * num_v_heads + hv) * 128u + j,
        scale,
        lid,
      );
    }
    gr_state[state_base + lid] = m.x;
    gr_state[state_base + lid + 32u] = m.y;
    gr_state[state_base + lid + 64u] = m.z;
    gr_state[state_base + lid + 96u] = m.w;
  } else {
    for (var ri = 0u; ri < rows; ri++) {
      let r = start_row + ri;
      let row_qkv = r * conv_dim;
      let ba_row = r * ba_stride + ba_off;
      gdn_step_generic(
        state_base,
        row_qkv + hk * hd,
        row_qkv + key_dim + hk * hd,
        gr_qkv[row_qkv + 2u * key_dim + hv * hd + j],
        hd,
        exp(gr_ba[ba_row + hv]),
        gr_ba[ba_row + num_v_heads + hv],
        (r * num_v_heads + hv) * hd + j,
        scale,
        reset && ri == 0u,
        lid,
      );
    }
  }
}

// @section q35_norm_gated
// Per-head gated RMSNorm in place on `ng_x` using `z` from `ng_z` and `ng_w`.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let h = wg.x;
  let r = wg.y;
  let hv = p.num_v_heads;
  let hd = p.hd;
  let x_base = (r * hv + h) * hd;
  let z_base = r * p.qkvz_stride + p.conv_dim + h * hd;
  var s = 0.0;
  for (var i = lid; i < hd; i += 64u) {
    let v = ng_x[x_base + i];
    s += v * v;
  }
  let inv = inverseSqrt(sum64(s, lid) / f32(hd) + p.eps);
  for (var i = lid; i < hd; i += 64u) {
    let z = ng_z[z_base + i];
    ng_x[x_base + i] = ng_x[x_base + i] * inv * ng_w[i] * silu(z);
  }
}

// @section q35_attn_prep
// Full-attention Q/K RMSNorm + partial NeoX RoPE + F16 KV pack over packed rows.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  attn_prep_impl(
    wg.x,
    (p.start_row + wg.y) * p.stride,
    p.pos + wg.y,
    p.lane,
    q35_hc_heads(p.counts),
    q35_hc_kv_heads(p.counts),
    q35_hr_hd(p.dims),
    q35_hr_rope_dim(p.dims),
    p.cols,
    p.eps,
    lid,
  );
}

// @section q35_attend_gated
// Causal gated GQA attention for `head_dim <= 256` over the F16 KV cache.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hd = p.hd;
  let r = wg.z;
  let h = wg.y;
  attend_gated_impl(
    p.keys,
    r,
    p.lane,
    p.keys + r + 1u - num_workgroups.z,
    (p.start_row + r) * p.stride + h * 2u * hd,
    (p.start_row + r) * num_workgroups.y + h,
    h,
    hd,
    p.scale,
    p.cols,
    max(p.group, 1u),
    num_workgroups.y,
    wg.x,
    lid,
  );
}

// @section q35_combine_gated
// Split-attention gated combine for `q35_attend_gated`.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hd = p.hd;
  let parts = (p.keys + KEYS - 1u) / KEYS;
  let head = wg.y * num_workgroups.x + wg.x;
  let base = head * parts * (hd + 2u);
  let out_base = ((p.start_row + wg.y) * num_workgroups.x + wg.x) * hd;
  let gate_base = (p.start_row + wg.y) * p.stride + wg.x * 2u * hd + hd;
  combine_gated_row(hd, parts, base, out_base, gate_base, lid);
}

// @section q35_copy_u32
// Copies `p.count` 32-bit elements from `cp_src[p.src_off..]` to `cp_dst[p.dst_off..]`.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let i = (wg.y * 65535u + wg.x) * 256u + lid;
  if (i < p.count) {
    cp_dst[p.dst_off + i] = cp_src[p.src_off + i];
  }
}

// @section q35_conv_silu_b
// Batched single-row causal depthwise conv1d + SiLU over active lanes.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = wg.y;
  if (((p.active_mask >> lane) & 1u) == 0u) {
    return;
  }
  let c = wg.x * 256u + lid;
  let conv_dim = p.conv_dim;
  if (c >= conv_dim) {
    return;
  }
  let phys = lane_phys(p.lane_map, lane, 32u);
  let k = p.conv_k;
  let st_len = k - 1u;
  let in_base = lane * p.in_stride + c;
  let out_base = lane * conv_dim + c;
  let state_lane = phys * conv_dim * st_len;
  let wb = c * k;
  let x = cs_in[in_base];
  if (k == 4u) {
    let sb = state_lane + c * 3u;
    let s0 = cs_state[sb];
    let s1 = cs_state[sb + 1u];
    let s2 = cs_state[sb + 2u];
    let y = s0 * cs_w[wb] + s1 * cs_w[wb + 1u] + s2 * cs_w[wb + 2u] + x * cs_w[wb + 3u];
    cs_out[out_base] = silu(y);
    cs_state[sb] = s1;
    cs_state[sb + 1u] = s2;
    cs_state[sb + 2u] = x;
    return;
  }
  let sb = state_lane + c * st_len;
  var y = x * cs_w[wb + st_len];
  for (var i = 0u; i < st_len; i++) {
    y += cs_state[sb + i] * cs_w[wb + i];
  }
  cs_out[out_base] = silu(y);
  for (var i = 0u; i + 1u < st_len; i++) {
    cs_state[sb + i] = cs_state[sb + i + 1u];
  }
  if (st_len > 0u) {
    cs_state[sb + st_len - 1u] = x;
  }
}

// @section q35_gdn_recur_b
// Batched single-row Gated DeltaNet recurrence over active lanes.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = wg.z;
  if (((p.active_mask >> lane) & 1u) != 0u) {
    let conv_dim = p.conv_dim;
    let phys = lane_phys(p.lane_map, lane, 32u);
    let num_k_heads = p.num_k_heads;
    let hd = p.hd;
    let num_v_heads = p.num_v_heads;
    let ba_stride = q35_ba_stride(p.ba);
    let ba_off = q35_ba_off(p.ba);
    let scale = p.scale;
    let j = wg.x;
    let hv = wg.y;
    let hk = hv % num_k_heads;
    let key_dim = num_k_heads * hd;
    let state_base = ((phys * num_v_heads + hv) * hd + j) * hd;
    let row_qkv = lane * conv_dim;
    let q_base = row_qkv + hk * hd;
    let k_base = row_qkv + key_dim + hk * hd;
    let v_val = gr_qkv[row_qkv + 2u * key_dim + hv * hd + j];
    let dec = exp(gr_ba[lane * ba_stride + ba_off + hv]);
    let beta = gr_ba[lane * ba_stride + ba_off + num_v_heads + hv];

    if (hd == 128u) {
      let m = gdn_step_128(
        vec4(
          gr_state[state_base + lid],
          gr_state[state_base + lid + 32u],
          gr_state[state_base + lid + 64u],
          gr_state[state_base + lid + 96u],
        ),
        q_base,
        k_base,
        v_val,
        dec,
        beta,
        (lane * num_v_heads + hv) * 128u + j,
        scale,
        lid,
      );
      gr_state[state_base + lid] = m.x;
      gr_state[state_base + lid + 32u] = m.y;
      gr_state[state_base + lid + 64u] = m.z;
      gr_state[state_base + lid + 96u] = m.w;
    } else {
      gdn_step_generic(
        state_base,
        q_base,
        k_base,
        v_val,
        hd,
        dec,
        beta,
        (lane * num_v_heads + hv) * hd + j,
        scale,
        false,
        lid,
      );
    }
  }
}

// @section q35_attn_prep_b
// Batched single-row full-attention Q/K RMSNorm + partial NeoX RoPE + F16 KV pack.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = wg.y;
  if (((p.active_mask >> lane) & 1u) != 0u) {
    let phys = lane_phys(p.lane_map, lane, 32u);
    attn_prep_impl(
      wg.x,
      lane * p.stride,
      ab_pos[phys],
      phys,
      q35_hc_heads(p.counts),
      q35_hc_kv_heads(p.counts),
      q35_hr_hd(p.dims),
      q35_hr_rope_dim(p.dims),
      p.cols,
      p.eps,
      lid,
    );
  }
}

// @section q35_attend_gated_b
// Batched causal gated GQA attention over per-lane F16 KV caches.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let lane = wg.z;
  if (((p.active_mask >> lane) & 1u) != 0u) {
    let phys = lane_phys(p.lane_map, lane, 32u);
    let hd = p.hd;
    let h = wg.y;
    attend_gated_impl(
      p.max_n,
      lane,
      phys,
      ab_pos[phys] + 1u,
      lane * p.stride + h * 2u * hd,
      lane * num_workgroups.y + h,
      h,
      hd,
      p.scale,
      p.cols,
      max(p.group, 1u),
      num_workgroups.y,
      wg.x,
      lid,
    );
  }
}

// @section q35_combine_gated_b
// Batched split-attention gated combine for `q35_attend_gated_b`.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  if (((p.active_mask >> wg.y) & 1u) != 0u) {
    let hd = p.hd;
    let parts = (p.max_n + KEYS - 1u) / KEYS;
    let head = wg.y * num_workgroups.x + wg.x;
    let base = head * parts * (hd + 2u);
    let out_base = head * hd;
    let gate_base = wg.y * p.stride + wg.x * 2u * hd + hd;
    combine_gated_row(hd, parts, base, out_base, gate_base, lid);
  }
}

// @section q35_argmax_b_part
// Stage 1 of batched per-lane argmax: emits `(value_bits, index)` pairs per chunk.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let part = wg.x;
  let lane = wg.y;
  let parts = p.parts;
  if (((p.active_mask >> lane) & 1u) == 0u) {
    if (lid == 0u) {
      let o = (lane * parts + part) * 2u;
      ambp_out[o] = bitcast<u32>(-3.0e38);
      ambp_out[o + 1u] = 0xffffffffu;
    }
  } else {
    let n = p.n;
    let base = lane * p.stride;
    var best_v = -3.0e38;
    var best_i = 0xffffffffu;
    var i = part * 256u + lid;
    let step = parts * 256u;
    for (; i + 3u * step < n; i += 4u * step) {
      let i0 = i;
      let v0 = ambp_x[base + i0];
      let i1 = i + step;
      let v1 = ambp_x[base + i1];
      let i2 = i + 2u * step;
      let v2 = ambp_x[base + i2];
      let i3 = i + 3u * step;
      let v3 = ambp_x[base + i3];
      if (v0 > best_v || (v0 == best_v && i0 < best_i)) { best_v = v0; best_i = i0; }
      if (v1 > best_v || (v1 == best_v && i1 < best_i)) { best_v = v1; best_i = i1; }
      if (v2 > best_v || (v2 == best_v && i2 < best_i)) { best_v = v2; best_i = i2; }
      if (v3 > best_v || (v3 == best_v && i3 < best_i)) { best_v = v3; best_i = i3; }
    }
    for (; i < n; i += step) {
      let v = ambp_x[base + i];
      if (v > best_v || (v == best_v && i < best_i)) {
        best_v = v;
        best_i = i;
      }
    }
    argmax_reduce256(best_v, best_i, lid);
    if (lid == 0u) {
      let o = (lane * parts + part) * 2u;
      ambp_out[o] = bitcast<u32>(am_v[0]);
      ambp_out[o + 1u] = am_i[0];
    }
  }
}

// @section q35_argmax_b_merge
// Stage 2 of batched per-lane argmax: merges chunk pairs with lowest-index tie-breaking.

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = wg.x;
  let parts = p.parts;
  if (((p.active_mask >> lane) & 1u) != 0u) {
    var best_v = -3.0e38;
    var best_i = 0xffffffffu;
    for (var i = lid; i < parts; i += 256u) {
      let o = (lane * parts + i) * 2u;
      let v = bitcast<f32>(ambm_in[o]);
      let idx = ambm_in[o + 1u];
      if (v > best_v || (v == best_v && idx < best_i)) {
        best_v = v;
        best_i = idx;
      }
    }
    argmax_reduce256(best_v, best_i, lid);
    if (lid == 0u) {
      ambm_out[p.out_off + lane] = select(0u, am_i[0], am_i[0] != 0xffffffffu);
    }
  }
}

// @section q35_inc_pos
// Increments `ip_pos[lane]` by 1 for each active lane in `p.active_mask`.

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) lid: u32) {
  if (lid < p.batch && ((p.active_mask >> lid) & 1u) != 0u) {
    ip_pos[lid] += 1u;
  }
}
