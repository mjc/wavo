// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Batched 8-row unrolled RMSNorm+SwiGLU GEMV (matches emit_gemv_b8(B8Kind::RmsSwiGlu)).

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let lane = lid % 32u;
  let grp = lid / 32u;
  let pair = (wg.y * 65535u + wg.x) * 4u + grp;
  let valid = pair < p.n;
  let pw = min(pair, p.n - 1u);
  let up_row = 2u * pw;
  let gate_row = up_row + 1u;
  let m = min(p.m, 8u);
  let r0 = p.offset;
  let a_stride = p.k / 4u;
  // The high plane of `a_lds` starts after all `M_MAX` low rows.
  let hi_off = 32u * M_MAX;
  var q = vec4<f32>(0.0);
  var u0 = 0.0; var u1 = 0.0; var u2 = 0.0; var u3 = 0.0; var u4 = 0.0; var u5 = 0.0; var u6 = 0.0; var u7 = 0.0;
  var g0 = 0.0; var g1 = 0.0; var g2 = 0.0; var g3 = 0.0; var g4 = 0.0; var g5 = 0.0; var g6 = 0.0; var g7 = 0.0;
  let nj = p.k / 8u;
  let up_w2 = up_row * nj;
  let gate_w2 = gate_row * nj;
  let l_row = lid >> 6u;
  let l_col = lid & 63u;
  let col_h = l_col >> 1u;
  let plane = (l_col & 1u) * hi_off;
  for (var base = 0u; base < nj; base += 32u) {
    let tile_q = 2u * base;
    q = rms_stage_tile(q, r0, m, a_stride, tile_q, l_row, l_col, col_h, plane);
    workgroupBarrier();
    let j = base + lane;
    if (j < nj) {
      let ww0 = load_w8_fast(up_row, up_w2, j);
      let ww1 = load_w8_fast(gate_row, gate_w2, j);
      let wua = ww0.a; let wub = ww0.b;
      let wga = ww1.a; let wgb = ww1.b;
      let va0 = a_lds[lane]; let vb0 = a_lds[hi_off + lane];
      u0 += dot(wua, va0) + dot(wub, vb0);
      g0 += dot(wga, va0) + dot(wgb, vb0);
      if (M_MAX > 1u && m > 1u) {
        let va = a_lds[32u + lane]; let vb = a_lds[hi_off + 32u + lane];
        u1 += dot(wua, va) + dot(wub, vb);
        g1 += dot(wga, va) + dot(wgb, vb);
      }
      if (M_MAX > 2u && m > 2u) {
        let va = a_lds[64u + lane]; let vb = a_lds[hi_off + 64u + lane];
        u2 += dot(wua, va) + dot(wub, vb);
        g2 += dot(wga, va) + dot(wgb, vb);
      }
      if (M_MAX > 3u && m > 3u) {
        let va = a_lds[96u + lane]; let vb = a_lds[hi_off + 96u + lane];
        u3 += dot(wua, va) + dot(wub, vb);
        g3 += dot(wga, va) + dot(wgb, vb);
      }
      if (M_MAX > 4u && m > 4u) {
        let va = a_lds[128u + lane]; let vb = a_lds[hi_off + 128u + lane];
        u4 += dot(wua, va) + dot(wub, vb);
        g4 += dot(wga, va) + dot(wgb, vb);
      }
      if (M_MAX > 5u && m > 5u) {
        let va = a_lds[160u + lane]; let vb = a_lds[hi_off + 160u + lane];
        u5 += dot(wua, va) + dot(wub, vb);
        g5 += dot(wga, va) + dot(wgb, vb);
      }
      if (M_MAX > 6u && m > 6u) {
        let va = a_lds[192u + lane]; let vb = a_lds[hi_off + 192u + lane];
        u6 += dot(wua, va) + dot(wub, vb);
        g6 += dot(wga, va) + dot(wgb, vb);
      }
      if (M_MAX > 7u && m > 7u) {
        let va = a_lds[224u + lane]; let vb = a_lds[hi_off + 224u + lane];
        u7 += dot(wua, va) + dot(wub, vb);
        g7 += dot(wga, va) + dot(wgb, vb);
      }
    }
    if (base + 32u < nj) { workgroupBarrier(); }
  }
  rms_finish(q, lid, lane, grp);
  let iv = q_red[16u];
  let t = group_sum(u0, lid) * iv; let v = group_sum(g0, lid) * iv;
  if (lane == 0u && valid) { c[r0 * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  if (M_MAX > 1u && m > 1u) {
    let iv = q_red[17u];
    let t = group_sum(u1, lid) * iv; let v = group_sum(g1, lid) * iv;
    if (lane == 0u && valid) { c[(r0 + 1u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
  if (M_MAX > 2u && m > 2u) {
    let iv = q_red[18u];
    let t = group_sum(u2, lid) * iv; let v = group_sum(g2, lid) * iv;
    if (lane == 0u && valid) { c[(r0 + 2u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
  if (M_MAX > 3u && m > 3u) {
    let iv = q_red[19u];
    let t = group_sum(u3, lid) * iv; let v = group_sum(g3, lid) * iv;
    if (lane == 0u && valid) { c[(r0 + 3u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
  if (M_MAX > 4u && m > 4u) {
    let iv = q_red[20u];
    let t = group_sum(u4, lid) * iv; let v = group_sum(g4, lid) * iv;
    if (lane == 0u && valid) { c[(r0 + 4u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
  if (M_MAX > 5u && m > 5u) {
    let iv = q_red[21u];
    let t = group_sum(u5, lid) * iv; let v = group_sum(g5, lid) * iv;
    if (lane == 0u && valid) { c[(r0 + 5u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
  if (M_MAX > 6u && m > 6u) {
    let iv = q_red[22u];
    let t = group_sum(u6, lid) * iv; let v = group_sum(g6, lid) * iv;
    if (lane == 0u && valid) { c[(r0 + 6u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
  if (M_MAX > 7u && m > 7u) {
    let iv = q_red[23u];
    let t = group_sum(u7, lid) * iv; let v = group_sum(g7, lid) * iv;
    if (lane == 0u && valid) { c[(r0 + 7u) * p.n + pair] = (v / (1.0 + exp(-v))) * t; }
  }
}
