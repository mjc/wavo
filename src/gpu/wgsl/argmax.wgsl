// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared workgroup argmax reduction with lowest-index tie-breaking (portable, FXC-safe).

var<workgroup> am_v: array<f32, 256>;
var<workgroup> am_i: array<u32, 256>;

fn argmax_step(lid: u32, h: u32) {
  if (lid < h) {
    let rv = am_v[lid + h];
    let ri = am_i[lid + h];
    let lv = am_v[lid];
    let li = am_i[lid];
    if (rv > lv || (rv == lv && ri < li)) {
      am_v[lid] = rv;
      am_i[lid] = ri;
    }
  }
}

fn argmax_reduce256(best_v: f32, best_i: u32, lid: u32) {
  am_v[lid] = best_v;
  am_i[lid] = best_i;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h >>= 1u) {
    argmax_step(lid, h);
    workgroupBarrier();
  }
}
