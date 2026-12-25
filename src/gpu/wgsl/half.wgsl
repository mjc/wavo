// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared binary16 rounding and packing helpers.

// Rounds to the nearest f16, ties to even, keeping the f32 exponent past binary16's range.
// Written by hand because NVIDIA's Vulkan driver folds unpack2x16float(pack2x16float(x)) into x
// and AMD's truncates. Normal halves keep 10 mantissa bits; subnormals are multiples of 2^-24.
fn to_half(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  let normal = bitcast<f32>((b + 0xfffu + ((b >> 13u) & 1u)) & 0xffffe000u);
  return select(normal, round(x * 0x1p24) * 0x1p-24, abs(x) < 0x1p-14);
}

fn half4(v: vec4<f32>) -> vec4<f32> {
  return vec4(to_half(v.x), to_half(v.y), to_half(v.z), to_half(v.w));
}

fn pack_half2(a: f32, b: f32) -> u32 {
  return pack2x16float(vec2(to_half(a), to_half(b)));
}
