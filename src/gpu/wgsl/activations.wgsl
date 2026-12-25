// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared activation helpers (portable, no extensions).

fn sigmoid(x: f32) -> f32 {
  return 1.0 / (1.0 + exp(-x));
}

fn silu(x: f32) -> f32 {
  return x / (1.0 + exp(-x));
}

fn tanh_f(x: f32) -> f32 {
  // Via exp, so it stays on FXC (DX12), which has no tanh intrinsic; clamp avoids exp overflow.
  let c = clamp(x, -44.0, 44.0);
  return 1.0 - 2.0 / (exp(2.0 * c) + 1.0);
}

fn gelu(x: f32) -> f32 {
  let z = abs(0.70710678118654752440 * x);
  let t = 1.0 / (1.0 + 0.3275911 * z);
  let e = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-z * z);
  return 0.5 * x * (1.0 + sign(x) * e);
}

// GELU tanh approximation (`gelu_pytorch_tanh`).
fn gelu_tanh(x: f32) -> f32 {
  return 0.5 * x * (1.0 + tanh_f(0.7978845608028654 * (x + 0.044715 * x * x * x)));
}

fn swish_r(v: f32) -> f32 {
  return silu(0.683202862739563 * v - 0.31602001190185547) - 0.012898006476461887 * v + 0.133248575988922;
}

fn swish_l(v: f32) -> f32 {
  return silu(0.639521598815918 * v - 2.087040662765503) - 0.021007252857089043 * v + 0.2303316444158554;
}
