// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared workgroup tiles, query-pair packing, and QK scoring for flash_causal and flash_sg.

// K as [col][key quad], later V as [key][col quad], packed as 4×f16 (4 KiB).
var<workgroup> fk: array<vec2<u32>, 512>;
// Exponentiated block probabilities P[32 keys][16 query pairs] (4 KiB).
var<workgroup> fp: array<vec2<f32>, 512>;

fn pack_q_pair(x: vec4<f32>, y: vec4<f32>) -> vec4<u32> {
  return vec4(
    pack2x16float(vec2(x.x, y.x)),
    pack2x16float(vec2(x.y, y.y)),
    pack2x16float(vec2(x.z, y.z)),
    pack2x16float(vec2(x.w, y.w)),
  );
}

fn score_chunk(qc: vec4<u32>, col_base: u32, row_base: u32, lx: u32) -> array<vec4<f32>, 2> {
  var s0 = vec4(0.0);
  var s1 = vec4(0.0);
  for (var col = 0u; col < 8u; col++) {
    let src = row_base + col;
    let qv = array(
      subgroupShuffle(qc.x, src),
      subgroupShuffle(qc.y, src),
      subgroupShuffle(qc.z, src),
      subgroupShuffle(qc.w, src),
    );
    for (var i = 0u; i < 4u; i++) {
      let c = col_base + col * 4u + i;
      let q = unpack2x16float(qv[i]);
      let k = unpack4(fk[c * 8u + lx]);
      s0 += q.x * k;
      s1 += q.y * k;
    }
  }
  return array(s0, s1);
}
