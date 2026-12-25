// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared 8-lane vec2<f32> subgroup reductions for flash_causal, flash_sg, and relative_f16.

fn max_lanes(v: vec2<f32>) -> vec2<f32> {
  var r = max(v, subgroupShuffleXor(v, 1u));
  r = max(r, subgroupShuffleXor(r, 2u));
  return max(r, subgroupShuffleXor(r, 4u));
}

fn sum_lanes(v: vec2<f32>) -> vec2<f32> {
  var r = v + subgroupShuffleXor(v, 1u);
  r += subgroupShuffleXor(r, 2u);
  return r + subgroupShuffleXor(r, 4u);
}

fn vec4_max(v: vec4<f32>) -> f32 {
  return max(max(v.x, v.y), max(v.z, v.w));
}

struct OnlineSoftmax {
  m: vec2<f32>,
  alpha: vec2<f32>,
  e0: vec4<f32>,
  e1: vec4<f32>,
  sum: vec2<f32>,
}

fn online_softmax_exp2(
  m: vec2<f32>,
  sum: vec2<f32>,
  x0: vec4<f32>,
  x1: vec4<f32>,
) -> OnlineSoftmax {
  let row_max = vec2(vec4_max(x0), vec4_max(x1));
  let top = max(m, max_lanes(row_max));
  let alpha = exp2(m - top);
  let e0 = exp2(x0 - top.x);
  let e1 = exp2(x1 - top.y);
  let next_sum = sum * alpha + vec2(dot(e0, vec4(1.0)), dot(e1, vec4(1.0)));
  return OnlineSoftmax(top, alpha, e0, e1, next_sum);
}
