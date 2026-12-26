// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::*;

// Round inputs once so both storage paths see exactly the same samples.
fn pack(x: &[f32]) -> Vec<f32> {
  let (pairs, tail) = x.as_chunks::<2>();
  assert!(tail.is_empty());
  pairs
    .iter()
    .map(|v| {
      let [lo, hi] = v.map(|x| u32::from(f16::from_f32(x).to_bits()));
      f32::from_bits(lo | hi << 16)
    })
    .collect()
}

fn unpack(words: &[f32]) -> Vec<f32> {
  words
    .iter()
    .flat_map(|w| [w.to_bits(), w.to_bits() >> 16].map(|bits| f16::from_bits(bits as u16).to_f32()))
    .collect()
}

// Direct padded convolution, then one population mean and variance per sequence.
// The parameters are laid out as in one half of the fused gate/value buffer.
fn normalized(
  x: &[f32],
  params: &[f32],
  bias: &[f32],
  dims: TigerConvDims,
  stride: usize,
) -> Vec<f32> {
  let TigerConvDims { other, in_len, c, kernel } = dims;
  let (w, affine) = params.split_at(kernel * c);
  let (scale, shift) = affine.split_at(c);
  let len = in_len.div_ceil(stride);
  let mut y = vec![0.0; other * len * c];
  for (seq, dst) in x.chunks_exact(in_len * c).zip(y.chunks_exact_mut(len * c)) {
    for (i, v) in dst.iter_mut().enumerate() {
      let ch = i % c;
      *v = bias[ch];
      for k in 0..kernel {
        let t = (i / c * stride + k).wrapping_sub(kernel / 2);
        if t < in_len {
          *v += seq[t * c + ch] * w[k * c + ch];
        }
      }
    }
  }
  layer_norm_eps(&y, &scale.repeat(len), &shift.repeat(len), 1e-8)
}

#[test]
fn depthwise_norm() {
  // Generic channels and the one-channel-per-lane reduction, including short and ragged tails.
  for (c, in_len, kernel, stride) in
    [(6, 3, 5, 1), (10, 9, 3, 1), (256, 7, 5, 1), (256, 9, 5, 2), (6, 8, 5, 2)]
  {
    let dims = TigerConvDims { other: 2, in_len, c, kernel };
    let args =
      TigerDwConvArgs { other: dims.other, in_len, c, kernel, stride, sigmoid: false, relu: false };
    let packed = pack(&random(dims.other * in_len * c, 97));
    let x = unpack(&packed);
    let params = random((kernel + 2) * c, 23);
    let bias = random(c, 49);
    let want = normalized(&x, &params, &bias, dims, stride);
    for gpu in gpus() {
      let (w, affine) = params.split_at(kernel * c);
      let (w, b) = (up(gpu, w), up(gpu, &bias));
      let (nw, nb) = (up(gpu, &affine[..c]), up(gpu, &affine[c..]));
      let got = run(gpu, &vec![0.; want.len()], |p, out| {
        p.tiger_dw_conv_norm(&up(gpu, &x), &w, Some(&b), Some((&nw, &nb)), out, args);
      });
      assert_close(&got, &want);
      let half = run(gpu, &vec![0.; want.len() / 2], |p, out| {
        p.tiger_dw_conv_norm_h(&up(gpu, &packed), &w, Some(&b), (&nw, &nb), out, args);
      });
      assert_near(&unpack(&half), &want, 1e-3);
    }
  }
}

#[test]
fn fused_gate_value() {
  for (c, in_len, kernel) in [(6, 4, 5), (10, 7, 3), (256, 7, 1), (256, 9, 5)] {
    let dims = TigerConvDims { other: 2, in_len, c, kernel };
    let packed = pack(&random(dims.other * in_len * c, 31));
    let x = unpack(&packed);
    let params = random(2 * (kernel + 2) * c, 37);
    let (gate, value) = params.split_at(params.len() / 2);
    let conv = |p: &[f32]| normalized(&x, p, &vec![0.; c], dims, 1);
    let want: Vec<_> = conv(gate)
      .into_iter()
      .zip(conv(value))
      .flat_map(|(g, v)| [1.0 / (1.0 + (-g).exp()), v])
      .collect();
    for gpu in gpus() {
      let params = up(gpu, &params);
      let init = vec![0.; x.len()];
      let got = run(gpu, &init, |p, out| {
        p.tiger_dw_conv_norm_pair(&up(gpu, &x), &params, out, dims);
      });
      let half = run(gpu, &init, |p, out| {
        p.tiger_dw_conv_norm_pair_h(&up(gpu, &packed), &params, out, dims);
      });
      for words in [got, half] {
        assert_near(&unpack(&words), &want, 1e-3);
      }
    }
  }
}

#[test]
fn fused_injection() {
  // The local and global sequences have different, non-divisible lengths.
  let (other, local_len, global_len, c, kernel) = (2, 9, 4, 256, 5);
  let args = TigerImsArgs { other, local_len, global_len, c, kernel };
  let dims = TigerConvDims { other, in_len: local_len, c, kernel };
  let x = pack(&random(other * local_len * c, 17));
  let params = random((kernel + 2) * c, 41);
  let gv = pack(&random(other * global_len * c * 2, 71));
  let pairs = unpack(&gv);
  let mut want = normalized(&unpack(&x), &params, &vec![0.; c], dims, 1);
  for (i, v) in want.iter_mut().enumerate() {
    let pos = (i / c * global_len / local_len) * c + i % c;
    *v = *v * pairs[2 * pos] + pairs[2 * pos + 1];
  }
  for gpu in gpus() {
    let (w, affine) = params.split_at(kernel * c);
    let (nw, nb) = (up(gpu, &affine[..c]), up(gpu, &affine[c..]));
    let (x, w, gv) = (up(gpu, &x), up(gpu, w), up(gpu, &gv));
    let inject = |size, f32_out| {
      run(gpu, &vec![0.; size], |pass, out| {
        pass.tiger_dw_conv_norm_ims_h(&x, &w, (&nw, &nb), &gv, out, args, f32_out);
      })
    };
    assert_close(&inject(want.len(), true), &want);
    assert_near(&unpack(&inject(want.len() / 2, false)), &want, 1e-3);
  }
}
