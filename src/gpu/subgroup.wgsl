// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Subgroup reductions: `Portable::compile` puts `reduce` into `ops.wgsl` and
// `compile_subgroup_attention` puts `max_pair`/`sum_pair`/`sync_kv`/`probe_reduce` into
// `attention.wgsl` when `Features::SUBGROUP` is available, and `Gpu::decoder` puts `reduce`
// (plus `group_sums` for 32-lane subgroups) into `gemm.wgsl` and `decode.wgsl`.

fn group_sums(s: vec4<f32>, lid: u32) -> vec4<f32> {
  return subgroupAdd(s);
}

fn reduce(v: f32, lid: u32, sg: vec2<u32>, dims: vec2<u32>, is_max: bool) -> f32 {
  let sg_id = sg.x;
  let sl = sg.y;
  let width = dims.x;
  let count = dims.y;
  let r = select(subgroupAdd(v), subgroupMax(v), is_max);
  if (count <= 1u) {
    return r;
  }
  if (sl == subgroupBroadcastFirst(sl)) {
    red[sg_id] = r;
  }
  workgroupBarrier();
  var t: f32;
  if (count <= width && subgroupAdd(1u) == width) {
    let p = red[select(0u, sl, sl < count)];
    t = select(subgroupAdd(select(0.0, p, sl < count)), subgroupMax(p), is_max);
  } else {
    t = red[0];
    for (var i = 1u; i < count; i++) {
      t = select(t + red[i], max(t, red[i]), is_max);
    }
  }
  workgroupBarrier();
  return t;
}

fn max_pair(v: vec2<f32>, l: vec2<u32>) -> vec2<f32> {
  var t = max(v, subgroupShuffleXor(v, 1u));
  t = max(t, subgroupShuffleXor(t, 2u));
  return max(t, subgroupShuffleXor(t, 4u));
}

fn sum_pair(v: vec2<f32>, l: vec2<u32>) -> vec2<f32> {
  var s = v + subgroupShuffleXor(v, 1u);
  s += subgroupShuffleXor(s, 2u);
  return s + subgroupShuffleXor(s, 4u);
}

fn sync_kv() {
  workgroupBarrier();
}

fn probe_reduce(l: vec2<u32>, lid: u32, sg_size: u32) -> f32 {
  let chk = sum_pair(vec2(f32(l.y * 256u + (1u << l.x)), 0.0), l);
  let ok = sg_size >= 8u && chk.x == f32(8u * l.y * 256u + 255u);
  fp[lid] = vec2(select(0.0, 1.0, ok), 0.0);
  workgroupBarrier();
  var all_ok = 1.0;
  for (var i = 0u; i < 128u; i++) {
    all_ok *= fp[i].x;
  }
  return all_ok;
}
