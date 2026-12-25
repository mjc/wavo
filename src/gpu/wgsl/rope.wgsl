// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared rotary-embedding pair rotation helper (portable, no extensions).

fn rope_rot(x0: f32, x1: f32, cs: f32, sn: f32) -> vec2<f32> {
  return vec2(x0 * cs - x1 * sn, x1 * cs + x0 * sn);
}
