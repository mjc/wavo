// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Pure arithmetic and `scales`-only decoders for 32-weight blocks (no `w` binding).

fn codes4(g: u32) -> vec4<f32> {
  return vec4(f32(g & 31u), f32((g >> 5u) & 31u), f32((g >> 10u) & 31u), f32((g >> 15u) & 31u));
}

fn nibbles4(bits: u32) -> vec4<f32> {
  return vec4(f32(bits & 15u), f32((bits >> 4u) & 15u), f32((bits >> 8u) & 15u), f32((bits >> 12u) & 15u));
}

fn dm(block: u32) -> vec2<f32> {
  return unpack2x16float(scales[block]);
}
