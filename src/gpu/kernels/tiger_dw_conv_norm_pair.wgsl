// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
// Shared fused IMS gate + val depthwise conv parameterized by `tiger_dw_pair_io_{f32,h}.wgsl`.

fn dw_pair_stats(
  base: u32,
  in_len: u32,
  c: u32,
  ch: u32,
  kernel: u32,
  pad: u32,
  gw_off: u32,
  vw_off: u32,
  inv_l: f32,
) -> vec4<f32> {
  var ag = PAIR_ZERO; var sg1 = PAIR_ZERO; var sg2 = PAIR_ZERO;
  var av = PAIR_ZERO; var sv1 = PAIR_ZERO; var sv2 = PAIR_ZERO;
  if (kernel == 1u) {
    let gw0 = pair_load_p(gw_off + ch);
    let vw0 = pair_load_p(vw_off + ch);
    for (var lo = 0u; lo < in_len; lo++) {
      let x = pair_load_x(base + lo * c + ch);
      let vg = gw0 * x;
      let vv = vw0 * x;
      if (lo == 0u) {
        ag = vg; av = vv;
      } else {
        let dg = vg - ag; sg1 += dg; sg2 += dg * dg;
        let dv = vv - av; sv1 += dv; sv2 += dv * dv;
      }
    }
  } else if (kernel == 5u) {
    let gw0 = pair_load_p(gw_off + ch);
    let gw1 = pair_load_p(gw_off + c + ch);
    let gw2 = pair_load_p(gw_off + 2u * c + ch);
    let gw3 = pair_load_p(gw_off + 3u * c + ch);
    let gw4 = pair_load_p(gw_off + 4u * c + ch);
    let vw0 = pair_load_p(vw_off + ch);
    let vw1 = pair_load_p(vw_off + c + ch);
    let vw2 = pair_load_p(vw_off + 2u * c + ch);
    let vw3 = pair_load_p(vw_off + 3u * c + ch);
    let vw4 = pair_load_p(vw_off + 4u * c + ch);
    var x0 = PAIR_ZERO;
    var x1 = PAIR_ZERO;
    var x2 = pair_load_x(base + ch);
    if (in_len >= 5u) {
      var x3 = pair_load_x(base + c + ch);
      var x4 = pair_load_x(base + 2u * c + ch);
      ag = gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4;
      av = vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4;
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      x4 = pair_load_x(base + 3u * c + ch);
      {
        let dg = (gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4) - ag;
        let dv = (vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4) - av;
        sg1 += dg; sg2 += dg * dg; sv1 += dv; sv2 += dv * dv;
      }
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      let mid_end = in_len - 2u;
      for (var lo = 2u; lo < mid_end; lo++) {
        x4 = pair_load_x(base + (lo + 2u) * c + ch);
        let dg = (gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4) - ag;
        let dv = (vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4) - av;
        sg1 += dg; sg2 += dg * dg; sv1 += dv; sv2 += dv * dv;
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
      x4 = PAIR_ZERO;
      {
        let dg = (gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4) - ag;
        let dv = (vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4) - av;
        sg1 += dg; sg2 += dg * dg; sv1 += dv; sv2 += dv * dv;
      }
      x0 = x1; x1 = x2; x2 = x3; x3 = PAIR_ZERO;
      {
        let dg = (gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4) - ag;
        let dv = (vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4) - av;
        sg1 += dg; sg2 += dg * dg; sv1 += dv; sv2 += dv * dv;
      }
    } else {
      var x3 = PAIR_ZERO;
      if (in_len > 1u) {
        x3 = pair_load_x(base + c + ch);
      }
      for (var lo = 0u; lo < in_len; lo++) {
        var x4 = PAIR_ZERO;
        if (lo + 2u < in_len) {
          x4 = pair_load_x(base + (lo + 2u) * c + ch);
        }
        let vg = gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4;
        let vv = vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4;
        if (lo == 0u) {
          ag = vg; av = vv;
        } else {
          let dg = vg - ag; sg1 += dg; sg2 += dg * dg;
          let dv = vv - av; sv1 += dv; sv2 += dv * dv;
        }
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
    }
  } else {
    for (var lo = 0u; lo < in_len; lo++) {
      var vg = PAIR_ZERO;
      var vv = PAIR_ZERO;
      let base_i = i32(lo) - i32(pad);
      for (var kk = 0u; kk < kernel; kk++) {
        let li = base_i + i32(kk);
        if (li >= 0 && u32(li) < in_len) {
          let x = pair_load_x(base + u32(li) * c + ch);
          vg += pair_load_p(gw_off + kk * c + ch) * x;
          vv += pair_load_p(vw_off + kk * c + ch) * x;
        }
      }
      if (lo == 0u) {
        ag = vg; av = vv;
      } else {
        let dg = vg - ag; sg1 += dg; sg2 += dg * dg;
        let dv = vv - av; sv1 += dv; sv2 += dv * dv;
      }
    }
  }
  return pair_collapse(ag, sg1, sg2, av, sv1, sv2, in_len, inv_l);
}

fn dw_pair_apply(
  base: u32,
  in_len: u32,
  c: u32,
  ch: u32,
  kernel: u32,
  pad: u32,
  gw_off: u32,
  vw_off: u32,
  scale_g: PairVal,
  bias_g: PairVal,
  scale_v: PairVal,
  bias_v: PairVal,
) {
  if (kernel == 1u) {
    let gw0 = pair_load_p(gw_off + ch);
    let vw0 = pair_load_p(vw_off + ch);
    for (var lo = 0u; lo < in_len; lo++) {
      let x = pair_load_x(base + lo * c + ch);
      pair_store(base + lo * c + ch, gw0 * x, vw0 * x, scale_g, bias_g, scale_v, bias_v);
    }
  } else if (kernel == 5u) {
    let gw0 = pair_load_p(gw_off + ch);
    let gw1 = pair_load_p(gw_off + c + ch);
    let gw2 = pair_load_p(gw_off + 2u * c + ch);
    let gw3 = pair_load_p(gw_off + 3u * c + ch);
    let gw4 = pair_load_p(gw_off + 4u * c + ch);
    let vw0 = pair_load_p(vw_off + ch);
    let vw1 = pair_load_p(vw_off + c + ch);
    let vw2 = pair_load_p(vw_off + 2u * c + ch);
    let vw3 = pair_load_p(vw_off + 3u * c + ch);
    let vw4 = pair_load_p(vw_off + 4u * c + ch);
    var x0 = PAIR_ZERO;
    var x1 = PAIR_ZERO;
    var x2 = pair_load_x(base + ch);
    if (in_len >= 5u) {
      var x3 = pair_load_x(base + c + ch);
      var x4 = pair_load_x(base + 2u * c + ch);
      pair_store(base + ch, gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4, vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4, scale_g, bias_g, scale_v, bias_v);
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      x4 = pair_load_x(base + 3u * c + ch);
      pair_store(base + c + ch, gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4, vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4, scale_g, bias_g, scale_v, bias_v);
      x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      let mid_end = in_len - 2u;
      for (var lo = 2u; lo < mid_end; lo++) {
        x4 = pair_load_x(base + (lo + 2u) * c + ch);
        let vg = gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4;
        let vv = vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4;
        pair_store(base + lo * c + ch, vg, vv, scale_g, bias_g, scale_v, bias_v);
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
      x4 = PAIR_ZERO;
      pair_store(base + mid_end * c + ch, gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4, vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4, scale_g, bias_g, scale_v, bias_v);
      x0 = x1; x1 = x2; x2 = x3; x3 = PAIR_ZERO;
      pair_store(base + (mid_end + 1u) * c + ch, gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4, vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4, scale_g, bias_g, scale_v, bias_v);
    } else {
      var x3 = PAIR_ZERO;
      if (in_len > 1u) {
        x3 = pair_load_x(base + c + ch);
      }
      for (var lo = 0u; lo < in_len; lo++) {
        var x4 = PAIR_ZERO;
        if (lo + 2u < in_len) {
          x4 = pair_load_x(base + (lo + 2u) * c + ch);
        }
        let vg = gw0 * x0 + gw1 * x1 + gw2 * x2 + gw3 * x3 + gw4 * x4;
        let vv = vw0 * x0 + vw1 * x1 + vw2 * x2 + vw3 * x3 + vw4 * x4;
        pair_store(base + lo * c + ch, vg, vv, scale_g, bias_g, scale_v, bias_v);
        x0 = x1; x1 = x2; x2 = x3; x3 = x4;
      }
    }
  } else {
    for (var lo = 0u; lo < in_len; lo++) {
      var vg = PAIR_ZERO;
      var vv = PAIR_ZERO;
      let base_i = i32(lo) - i32(pad);
      for (var kk = 0u; kk < kernel; kk++) {
        let li = base_i + i32(kk);
        if (li >= 0 && u32(li) < in_len) {
          let x = pair_load_x(base + u32(li) * c + ch);
          vg += pair_load_p(gw_off + kk * c + ch) * x;
          vv += pair_load_p(vw_off + kk * c + ch) * x;
        }
      }
      pair_store(base + lo * c + ch, vg, vv, scale_g, bias_g, scale_v, bias_v);
    }
  }
}

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let o = wg.y * 65535u + wg.x;
  let valid = o < p.other_len;
  let in_len = p.in_len;
  let c = pair_chans(p.c);
  let kernel = p.kernel;
  let pad = kernel / 2u;
  let base = o * in_len * c;
  let inv_l = 1.0 / f32(max(in_len, 1u));
  let gw_off = 0u;
  let gnw_off = kernel * c;
  let gnb_off = gnw_off + c;
  let vw_off = gnb_off + c;
  let vnw_off = vw_off + kernel * c;
  let vnb_off = vnw_off + c;

  var mg: vec2<f32>;
  var mv: vec2<f32>;
  if (c == PAIR_EQ_CH) {
    var m4 = vec4(0.0);
    if (valid) {
      m4 = dw_pair_stats(base, in_len, c, lid, kernel, pad, gw_off, vw_off, inv_l);
    }
    let res = moments_pair_eq(in_len, m4.x, m4.y, m4.z, m4.w, p.eps, lid);
    mg = res.xy;
    mv = res.zw;
  } else {
    var tg = vec3(0.0);
    var tv = vec3(0.0);
    if (valid) {
      for (var ch = lid; ch < c; ch += WG) {
        let m4 = dw_pair_stats(base, in_len, c, ch, kernel, pad, gw_off, vw_off, inv_l);
        tg = chan_merge(tg, f32(PAIR_LANES * in_len), m4.x, m4.y);
        tv = chan_merge(tv, f32(PAIR_LANES * in_len), m4.z, m4.w);
      }
    }
    mg = moments(tg.x, tg.y, tg.z, p.eps, lid);
    mv = moments(tv.x, tv.y, tv.z, p.eps, lid);
  }
  if (valid) {
    for (var ch = lid; ch < c; ch += WG) {
      let scale_g = mg.y * pair_load_p(gnw_off + ch);
      let bias_g = pair_load_p(gnb_off + ch) - mg.x * scale_g;
      let scale_v = mv.y * pair_load_p(vnw_off + ch);
      let bias_v = pair_load_p(vnb_off + ch) - mv.x * scale_v;
      dw_pair_apply(base, in_len, c, ch, kernel, pad, gw_off, vw_off, scale_g, bias_g, scale_v, bias_v);
    }
  }
}
