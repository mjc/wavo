// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared RMS tile staging and inverse-RMS finalization for `gemv_b8_rms*` kernels.

fn rms_stage_tile(
  q_in: vec4<f32>,
  r0: u32,
  m: u32,
  a_stride: u32,
  tile_q: u32,
  l_row: u32,
  l_col: u32,
  col_h: u32,
  plane: u32,
) -> vec4<f32> {
  var q = q_in;
  let load_ok = (tile_q + l_col) < a_stride;
  var nw = vec4<f32>(0.0);
  if (load_ok) { nw = norm_w4[tile_q + l_col]; }
  if (l_row < m && load_ok) {
    let rr = l_row;
    let xv = a4[(r0 + rr) * a_stride + tile_q + l_col];
    q.x += dot(xv, xv);
    a_lds[plane + rr * 32u + col_h] = xv * nw;
  }
  if (M_MAX > 2u && (2u + l_row) < m && load_ok) {
    let rr = 2u + l_row;
    let xv = a4[(r0 + rr) * a_stride + tile_q + l_col];
    q.y += dot(xv, xv);
    a_lds[plane + rr * 32u + col_h] = xv * nw;
  }
  if (M_MAX > 4u && (4u + l_row) < m && load_ok) {
    let rr = 4u + l_row;
    let xv = a4[(r0 + rr) * a_stride + tile_q + l_col];
    q.z += dot(xv, xv);
    a_lds[plane + rr * 32u + col_h] = xv * nw;
  }
  if (M_MAX > 6u && (6u + l_row) < m && load_ok) {
    let rr = 6u + l_row;
    let xv = a4[(r0 + rr) * a_stride + tile_q + l_col];
    q.w += dot(xv, xv);
    a_lds[plane + rr * 32u + col_h] = xv * nw;
  }
  return q;
}

fn rms_finish(q: vec4<f32>, lid: u32, lane: u32, grp: u32) {
  let gq0 = group_sum(q.x, lid);
  if (lane == 0u) { q_red[grp] = gq0; }
  if (M_MAX > 2u) {
    let gq1 = group_sum(q.y, lid);
    if (lane == 0u) { q_red[1u * 4u + grp] = gq1; }
  }
  if (M_MAX > 4u) {
    let gq2 = group_sum(q.z, lid);
    if (lane == 0u) { q_red[2u * 4u + grp] = gq2; }
  }
  if (M_MAX > 6u) {
    let gq3 = group_sum(q.w, lid);
    if (lane == 0u) { q_red[3u * 4u + grp] = gq3; }
  }
  workgroupBarrier();
  let inv_k = 1.0 / f32(p.k);
  if (lid < M_MAX) {
    let ss = q_red[lid * 2u] + q_red[lid * 2u + 1u];
    q_red[16u + lid] = inverseSqrt(ss * inv_k + p.alpha);
  }
  workgroupBarrier();
}
