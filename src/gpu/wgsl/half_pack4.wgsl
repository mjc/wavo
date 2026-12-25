// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared 4×f16 <-> vec2<u32> pack/unpack helpers (kept out of half.wgsl so F32-staged gemm has no
// pack2x16float).

fn pack4(v: vec4<f32>) -> vec2<u32> {
  return vec2(pack2x16float(v.xy), pack2x16float(v.zw));
}

fn unpack4(u: vec2<u32>) -> vec4<f32> {
  return vec4(unpack2x16float(u.x), unpack2x16float(u.y));
}
