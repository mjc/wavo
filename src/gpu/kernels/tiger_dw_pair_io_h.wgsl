// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Packed F16x2 I/O and store helpers for `tiger_dw_conv_norm_pair.wgsl`.

alias PairVal = vec2<f32>;
const PAIR_ZERO: PairVal = vec2(0.0);
const PAIR_EQ_CH: u32 = 128u;
const PAIR_LANES: u32 = 2u;
fn pair_chans(c: u32) -> u32 { return c / 2u; }
fn pair_load_x(idx: u32) -> PairVal { return unpack2x16float(gph_x[idx]); }
fn pair_load_p(idx: u32) -> PairVal { return gph_p[idx]; }
fn pair_collapse(
  ag: PairVal,
  sg1: PairVal,
  sg2: PairVal,
  av: PairVal,
  sv1: PairVal,
  sv2: PairVal,
  in_len: u32,
  inv_l: f32,
) -> vec4<f32> {
  return vec4(
    collapse_vec2_moments(ag, sg1, sg2, in_len, inv_l),
    collapse_vec2_moments(av, sv1, sv2, in_len, inv_l),
  );
}
fn pair_store(
  idx: u32,
  vg: PairVal,
  vv: PairVal,
  scale_g: PairVal,
  bias_g: PairVal,
  scale_v: PairVal,
  bias_v: PairVal,
) {
  let g = sigmoid_vec2(vg * scale_g + bias_g);
  let v = vv * scale_v + bias_v;
  gph_gv[idx] = vec2(pack_f16x2(vec2(g.x, v.x)), pack_f16x2(vec2(g.y, v.y)));
}
