// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Portable `WG`-thread workgroup dynamic reduction (sum or max).

var<workgroup> red: array<f32, WG>;
fn reduce(v: f32, lid: u32, is_max: bool) -> f32 {
  red[lid] = v;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s >>= 1u) {
    if (lid < s) {
      if (is_max) { red[lid] = max(red[lid], red[lid + s]); } else { red[lid] += red[lid + s]; }
    }
    workgroupBarrier();
  }
  let r = red[0];
  workgroupBarrier();
  return r;
}
