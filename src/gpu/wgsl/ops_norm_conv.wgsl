// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared LayerNorm and Conformer conv_glu bindings and element helpers for ops.wgsl and ops_fast.wgsl.

@group(0) @binding(0) var<storage, read> norm_x: array<f32>;
@group(0) @binding(1) var<storage, read> norm_g: array<f32>;
@group(0) @binding(2) var<storage, read> norm_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> norm_y: array<f32>;
@group(0) @binding(4) var<storage, read> rope: array<f32>;
@group(0) @binding(5) var<storage, read_write> norm_yr: array<f32>;

fn normalized(t: u32, i: u32, st: vec2<f32>) -> f32 {
  return (norm_x[t * p.ch + i] - st.x) * st.y * norm_g[i] + norm_b[i];
}

@group(0) @binding(0) var<storage, read> conv_h: array<f32>;
@group(0) @binding(1) var<storage, read> conv_w: array<f32>;
@group(0) @binding(2) var<storage, read> conv_b: array<f32>;
@group(0) @binding(3) var<storage, read> conv_g: array<f32>;
@group(0) @binding(4) var<storage, read> conv_beta: array<f32>;
@group(0) @binding(5) var<storage, read_write> conv_y: array<f32>;

fn conv_glu_acc(t: u32, i: u32, pad: u32) -> f32 {
  var acc = conv_b[i];
  for (var k = 0u; k < p.kernel; k++) {
    // Source frame plus the padding.
    let src = t + k;
    if (src >= pad && src - pad < p.t) {
      let base = (src - pad) * 2u * p.ch;
      acc += conv_w[i * p.kernel + k] * conv_h[base + i] / (1.0 + exp(-conv_h[base + p.ch + i]));
    }
  }
  return acc;
}
