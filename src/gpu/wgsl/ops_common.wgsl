// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared workgroup buffers and argmax bindings/helper for ops.wgsl and ops_test.wgsl.

var<workgroup> red: array<f32, 256>;
// One row of up to 1024 channels.
var<workgroup> row: array<f32, 1024>;

@group(0) @binding(0) var<storage, read> am_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> am_out: array<u32>;

fn argmax_scan(base: u32, start: u32, step: u32, lid: u32) {
  var best_v = -3.0e38;
  var best_i = 0xffffffffu;
  for (var i = start; i < p.t; i += step) {
    let v = am_x[base + i];
    if (v > best_v || (v == best_v && i < best_i)) {
      best_v = v;
      best_i = i;
    }
  }
  argmax_reduce256(best_v, best_i, lid);
}
