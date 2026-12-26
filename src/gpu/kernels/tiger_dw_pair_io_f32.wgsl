// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// F32 I/O and store helpers for `tiger_dw_conv_norm_pair.wgsl`.

alias PairVal = f32;
const PAIR_ZERO: PairVal = 0.0;
const PAIR_EQ_CH: u32 = 256u;
const PAIR_LANES: u32 = 1u;
fn pair_chans(c: u32) -> u32 { return c; }
fn pair_load_x(idx: u32) -> PairVal { return gp_x[idx]; }
fn pair_load_p(idx: u32) -> PairVal { return gp_p[idx]; }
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
    ag + sg1 * inv_l,
    max(sg2 - sg1 * sg1 * inv_l, 0.0),
    av + sv1 * inv_l,
    max(sv2 - sv1 * sv1 * inv_l, 0.0),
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
  gp_gv[idx] = pack_f16x2(vec2(sigmoid_safe(vg * scale_g + bias_g), vv * scale_v + bias_v));
}
