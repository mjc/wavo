// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Split-attention combine for `q3b_attend` and `q3b_attend_q8`.

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(num_workgroups) num_workgroups: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let hd = p.hd;
  let part_keys = max(q3b_ht_tpw(p.heads_tpw), 1u) * KEYS;
  let parts = (p.max_n + part_keys - 1u) / part_keys;
  let head = wg.y * num_workgroups.x + wg.x;
  let stride = hd + 2u;
  let base = head * parts * stride;
  let out_base = head * hd;
  if (parts <= 128u) {
    let inv = combine_weights_128(base, stride, hd, parts, lid);
    for (var i = lid; i < hd; i += 128u) {
      var o = 0.0;
      for (var c = 0u; c < parts; c++) {
        let wc = cb_w[c];
        if (wc > 0.0) { o += wc * cb_part[base + c * stride + i]; }
      }
      cb_o[out_base + i] = o * inv;
    }
  } else {
    combine_weights_256(base, stride, hd, parts, lid);
    for (var i = lid; i < hd; i += 128u) {
      var o = 0.0;
      for (var c = 0u; c < parts; c++) {
        let wc = cb_w[c];
        if (wc > 0.0) { o += wc * cb_part[base + c * stride + i]; }
      }
      cb_o[out_base + i] = o;
    }
  }
}
