// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared split-attention part weight calculation for `decode_combine` and `q3b_combine`.

var<workgroup> cb_w: array<f32, 256>;

fn combine_weights_128(base: u32, stride: u32, hd: u32, parts: u32, lid: u32) -> f32 {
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
  return 1.0 / reduce(w * lc, lid, false);
}

fn combine_weights_256(base: u32, stride: u32, hd: u32, parts: u32, lid: u32) {
  if (lid == 0u) {
    var m = -3.0e38;
    for (var c = 0u; c < parts; c++) { m = max(m, cb_part[base + c * stride + hd]); }
    var l = 0.0;
    for (var c = 0u; c < parts; c++) {
      let at = base + c * stride + hd;
      let w = exp(cb_part[at] - m);
      cb_w[c] = w;
      l += w * cb_part[at + 1u];
    }
    let inv = 1.0 / l;
    for (var c = 0u; c < parts; c++) { cb_w[c] *= inv; }
  }
  workgroupBarrier();
}
