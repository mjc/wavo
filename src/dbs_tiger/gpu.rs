// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! GPU execution for the DBS-TIGER-DnR separator using portable FXC-safe `tiger.wgsl` kernels
//! and `Pass::gemm` for all 1x1 convs and `Mhsa2d` `Q@K^T` / `Attn@V` products.

use super::separator::transpose_dw_weight;
use super::{Config, load_dw_conv_norm, load_f32, load_glob_ln, load_scalar};
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::gpu::{
  Buffer, Epilogue, Gpu, Groups, Linear, Pass, TigerAvgPoolArgs, TigerConvDims, TigerDwConvArgs,
  TigerGlobLnArgs, TigerImsArgs, TigerLnResDims, TigerPackDims, TigerQkvPostArgs,
  TigerScatterCtxArgs, TigerTransposeDims, tiger_linear_view,
};

struct GpuGlobLn {
  w: Buffer,
  b: Buffer,
}

struct GpuDwConvNorm {
  kernel: usize,
  stride: usize,
  dw_w: Buffer,
  dw_b: Option<Buffer>,
  norm: GpuGlobLn,
}

struct GpuIms {
  local_kernel: usize,
  local_w: Buffer,
  local_nw: Buffer,
  local_nb: Buffer,
  gv_kernel: usize,
  gv_params: Buffer,
}

struct GpuGlobalAtt {
  fc1: Linear,
  fc1_norm: GpuGlobLn,
  dw_w: Buffer,
  dw_b: Buffer,
  fc2: Linear,
  fc2_norm: GpuGlobLn,
}

struct GpuUConv {
  hidden: usize,
  proj_in: Linear,
  in_norm: GpuGlobLn,
  in_prelu: f32,
  spp: Vec<GpuDwConvNorm>,
  globalatt: GpuGlobalAtt,
  fuse: Vec<GpuIms>, // depth - 1: fused[depth - 1] is never read (upstream quirk)
  last: Vec<GpuIms>, // depth - 1
  proj_out: Linear,
}

struct GpuMhsa {
  n_head: usize,
  hid_chan: usize,
  v_head: usize,
  qkv_all: Linear,
  head_params: Buffer,
  out_proj: Linear,
  out_norm: GpuGlobLn,
  out_prelu: f32,
}

struct GpuPath {
  uconv: GpuUConv,
  attn: GpuMhsa,
  norm: GpuGlobLn,
}

struct GpuArena {
  n_bands: usize,
  n_frames: usize,
  mixture: Buffer,
  x: Buffer,
  buf_a: Buffer,
  buf_b: Buffer,
  buf_d_n: Buffer,
  buf_proj: Buffer,
  spp: Vec<Buffer>,
  fused: Vec<Buffer>, // fused[0] aliases buf_proj; stores levels 1..depth-1
  global_f: Buffer,
  global_ctx: Buffer,
  tmp_g1: Buffer,
  tmp_g2: Buffer,
  tmp_gv: Buffer,
  q_pack: Buffer,
  k_pack: Buffer,
  v_t: Buffer,
  scores: Buffer,
  ctx: Buffer,
  zero_bias: Buffer,
  read: Buffer,
  groups: Groups,
}

/// GPU-resident DBS-TIGER-DnR separator.
pub struct GpuSeparator {
  gpu: Gpu,
  dim: usize,
  d_k: usize,
  d_n: usize,
  qkv_all_n: usize,
  depth: usize,
  n_iter: usize,
  concat_w: Buffer,
  concat_b: Buffer,
  concat_prelu: f32,
  freq_path: GpuPath,
  frame_path: GpuPath,
  arena: Option<GpuArena>,
}

fn upload_glob_ln(gpu: &Gpu, g: &Gguf, prefix: &str, c: usize) -> Result<GpuGlobLn> {
  let ln = load_glob_ln(g, prefix, c)?;
  Ok(GpuGlobLn { w: gpu.upload(&ln.weight)?, b: gpu.upload(&ln.bias)? })
}

fn upload_dw_conv_norm(
  gpu: &Gpu,
  g: &Gguf,
  prefix: &str,
  c: usize,
  kernel: usize,
  stride: usize,
  has_bias: bool,
) -> Result<GpuDwConvNorm> {
  let dcn = load_dw_conv_norm(g, prefix, c, kernel, stride, has_bias)?;
  let dw_w = gpu.upload(&dcn.conv.weight)?;
  let dw_b = if dcn.conv.has_bias { Some(gpu.upload(&dcn.conv.bias)?) } else { None };
  let norm = GpuGlobLn { w: gpu.upload(&dcn.norm.weight)?, b: gpu.upload(&dcn.norm.bias)? };
  Ok(GpuDwConvNorm { kernel: dcn.conv.kernel, stride: dcn.conv.stride, dw_w, dw_b, norm })
}

fn load_ims(gpu: &Gpu, g: &Gguf, prefix: &str, c: usize, kernel: usize) -> Result<GpuIms> {
  let local = upload_dw_conv_norm(gpu, g, &format!("{prefix}.local"), c, kernel, 1, false)?;
  let mut gv = Vec::with_capacity(2 * (kernel + 2) * c);
  for tag in ["gate", "val"] {
    let raw = load_f32(g, &format!("{prefix}.{tag}.weight"), &[kernel, c])?;
    gv.extend(transpose_dw_weight(&raw, c, kernel));
    gv.extend(load_f32(g, &format!("{prefix}.{tag}.norm.weight"), &[c])?);
    gv.extend(load_f32(g, &format!("{prefix}.{tag}.norm.bias"), &[c])?);
  }
  Ok(GpuIms {
    local_kernel: local.kernel,
    local_w: local.dw_w,
    local_nw: local.norm.w,
    local_nb: local.norm.b,
    gv_kernel: kernel,
    gv_params: gpu.upload(&gv)?,
  })
}

fn load_path(gpu: &Gpu, g: &Gguf, cfg: &Config, name: &str) -> Result<GpuPath> {
  let d = cfg.embed_dim;
  let h = cfg.hidden_dim;
  let p = format!("sep.{name}");
  let up = format!("{p}.uconv");

  let proj_in_w = g.tensor(&format!("{up}.in.weight"), &[d, h])?;
  let proj_in_b = load_f32(g, &format!("{up}.in.bias"), &[h])?;
  let proj_in = gpu.linear_padded(&[proj_in_w], &proj_in_b)?;
  let in_norm = upload_glob_ln(gpu, g, &format!("{up}.in.norm"), h)?;
  let in_prelu = load_scalar(g, &format!("{up}.in.prelu"))?;

  let spp = (0..cfg.depth)
    .map(|l| {
      upload_dw_conv_norm(gpu, g, &format!("{up}.spp.{l}"), h, 5, if l == 0 { 1 } else { 2 }, true)
    })
    .collect::<Result<Vec<_>>>()?;
  let fuse = (0..cfg.depth - 1)
    .map(|l| load_ims(gpu, g, &format!("{up}.fuse.{l}"), h, 1))
    .collect::<Result<Vec<_>>>()?;
  let last = (0..cfg.depth - 1)
    .map(|l| load_ims(gpu, g, &format!("{up}.last.{l}"), h, 5))
    .collect::<Result<Vec<_>>>()?;

  let gp = format!("{up}.global");
  let g_dw_raw = load_f32(g, &format!("{gp}.dw.weight"), &[5, h])?;
  let globalatt = GpuGlobalAtt {
    fc1: gpu.linear_padded(&[g.tensor(&format!("{gp}.fc1.weight"), &[h, h])?], &[])?,
    fc1_norm: upload_glob_ln(gpu, g, &format!("{gp}.fc1.norm"), h)?,
    dw_w: gpu.upload(&transpose_dw_weight(&g_dw_raw, h, 5))?,
    dw_b: gpu.upload(&load_f32(g, &format!("{gp}.dw.bias"), &[h])?)?,
    fc2: gpu.linear_padded(&[g.tensor(&format!("{gp}.fc2.weight"), &[h, h])?], &[])?,
    fc2_norm: upload_glob_ln(gpu, g, &format!("{gp}.fc2.norm"), h)?,
  };

  let proj_out = gpu.linear_padded(
    &[g.tensor(&format!("{up}.out.weight"), &[h, d])?],
    &load_f32(g, &format!("{up}.out.bias"), &[d])?,
  )?;

  let uconv =
    GpuUConv { hidden: h, proj_in, in_norm, in_prelu, spp, globalatt, fuse, last, proj_out };

  let ap = format!("{p}.attn");
  let hc = cfg.hid_chan;
  let vh = cfg.v_head;
  let mut qkv_tensors = Vec::with_capacity(cfg.n_head * 3);
  let mut qkv_bias = Vec::with_capacity(cfg.n_head * (2 * hc + vh));
  let mut head_params = Vec::with_capacity(cfg.n_head * (2 * (2 * hc + vh) + 3));

  for hi in 0..cfg.n_head {
    let hp = format!("{ap}.h{hi}");
    qkv_tensors.push(g.tensor(&format!("{hp}.q.weight"), &[d, hc])?);
    qkv_tensors.push(g.tensor(&format!("{hp}.k.weight"), &[d, hc])?);
    qkv_tensors.push(g.tensor(&format!("{hp}.v.weight"), &[d, vh])?);
    qkv_bias.extend(load_f32(g, &format!("{hp}.q.bias"), &[hc])?);
    qkv_bias.extend(load_f32(g, &format!("{hp}.k.bias"), &[hc])?);
    qkv_bias.extend(load_f32(g, &format!("{hp}.v.bias"), &[vh])?);

    head_params.extend(load_f32(g, &format!("{hp}.q.norm.weight"), &[hc])?);
    head_params.extend(load_f32(g, &format!("{hp}.q.norm.bias"), &[hc])?);
    head_params.extend(load_f32(g, &format!("{hp}.k.norm.weight"), &[hc])?);
    head_params.extend(load_f32(g, &format!("{hp}.k.norm.bias"), &[hc])?);
    head_params.extend(load_f32(g, &format!("{hp}.v.norm.weight"), &[vh])?);
    head_params.extend(load_f32(g, &format!("{hp}.v.norm.bias"), &[vh])?);
    head_params.push(load_scalar(g, &format!("{hp}.q.prelu"))?);
    head_params.push(load_scalar(g, &format!("{hp}.k.prelu"))?);
    head_params.push(load_scalar(g, &format!("{hp}.v.prelu"))?);
  }

  let qkv_all = gpu.linear_padded(&qkv_tensors, &qkv_bias)?;
  let out_proj = gpu.linear_padded(
    &[g.tensor(&format!("{ap}.out.weight"), &[d, d])?],
    &load_f32(g, &format!("{ap}.out.bias"), &[d])?,
  )?;
  let out_norm = upload_glob_ln(gpu, g, &format!("{ap}.out.norm"), d)?;
  let out_prelu = load_scalar(g, &format!("{ap}.out.prelu"))?;

  let attn = GpuMhsa {
    n_head: cfg.n_head,
    hid_chan: hc,
    v_head: vh,
    qkv_all,
    head_params: gpu.upload(&head_params)?,
    out_proj,
    out_norm,
    out_prelu,
  };
  let norm = upload_glob_ln(gpu, g, &format!("{p}.norm"), d)?;
  Ok(GpuPath { uconv, attn, norm })
}

fn spp_lens(len0: usize, depth: usize) -> Vec<usize> {
  let mut lens = Vec::with_capacity(depth);
  let mut cur = len0;
  for l in 0..depth {
    if l > 0 {
      cur = cur.div_ceil(2);
    }
    lens.push(cur);
  }
  lens
}

#[inline]
fn gemm_out_stride(cols: usize) -> usize {
  if cols.is_multiple_of(32) { cols } else { cols.next_multiple_of(64) }
}

impl GpuSeparator {
  /// Loads the separator onto a GPU adapter (`index` from `crate::devices()`).
  pub fn load(g: &Gguf, cfg: &Config, fast: bool, index: Option<usize>) -> Result<Self> {
    let gpu = Gpu::new(fast, index)?;
    Self::from_gpu(gpu, g, cfg)
  }

  fn from_gpu(gpu: Gpu, g: &Gguf, cfg: &Config) -> Result<Self> {
    if !cfg.hidden_dim.is_multiple_of(64) {
      bail!("dbs_tiger GPU separator requires hidden_dim % 64 == 0, got {}", cfg.hidden_dim);
    }
    let d = cfg.embed_dim;
    let d_k = d.next_multiple_of(32);
    let d_n = gemm_out_stride(d);
    let concat_w = gpu.upload(&load_f32(g, "sep.concat.dw.weight", &[1, d])?)?;
    let concat_b = gpu.upload(&load_f32(g, "sep.concat.dw.bias", &[d])?)?;
    let concat_prelu = load_scalar(g, "sep.concat.prelu")?;
    let freq_path = load_path(&gpu, g, cfg, "freq")?;
    let frame_path = load_path(&gpu, g, cfg, "frame")?;
    let qkv_all_n = freq_path.attn.qkv_all.width().max(frame_path.attn.qkv_all.width());
    Ok(Self {
      gpu,
      dim: d,
      d_k,
      d_n,
      qkv_all_n,
      depth: cfg.depth,
      n_iter: cfg.n_iter,
      concat_w,
      concat_b,
      concat_prelu,
      freq_path,
      frame_path,
      arena: None,
    })
  }

  /// Adapter information for logging and benchmarks.
  pub fn device(&self) -> &crate::gpu::Device {
    self.gpu.info()
  }

  fn ensure_arena(&mut self, n_bands: usize, n_frames: usize) -> Result<&mut GpuArena> {
    let keep = self.arena.as_ref().is_some_and(|a| a.n_bands == n_bands && a.n_frames == n_frames);
    if !keep {
      self.arena = None;
      let total = n_bands * n_frames;
      let h = self.freq_path.uconv.hidden;
      let hc = self.freq_path.attn.hid_chan;
      let vh = self.freq_path.attn.v_head;
      let b_lens = spp_lens(n_bands, self.depth);
      let t_lens = spp_lens(n_frames, self.depth);
      let max_level_elems = |l: usize| (n_frames * b_lens[l]).max(n_bands * t_lens[l]) * h;

      let spp = (0..self.depth).map(|l| self.gpu.buffer(max_level_elems(l) / 2)).collect();
      let fused = (1..self.depth - 1).map(|l| self.gpu.buffer(max_level_elems(l) / 2)).collect();
      let global_sz = max_level_elems(self.depth - 1);
      let tmp_gv_sz = max_level_elems(1);

      let b_ld = gemm_out_stride(n_bands);
      let t_ld = gemm_out_stride(n_frames);
      let qk_b = (n_frames * hc).next_multiple_of(32);
      let qk_t = (n_bands * hc).next_multiple_of(32);
      let v_b_n = (n_frames * vh).next_multiple_of(64);
      let v_t_n = (n_bands * vh).next_multiple_of(64);

      let q_sz = (n_bands * qk_b).max(n_frames * qk_t);
      let k_sz = (b_ld * qk_b).max(t_ld * qk_t);
      let vt_sz = (v_b_n * b_ld).max(v_t_n * t_ld);
      let scores_sz = (n_bands * b_ld).max(n_frames * t_ld);
      let ctx_sz = (n_bands * v_b_n).max(n_frames * v_t_n);
      let zero_len = b_ld.max(t_ld).max(v_b_n).max(v_t_n);

      let d_n_stride = self.d_n.max(self.qkv_all_n).max(h / 2);
      self.arena = Some(GpuArena {
        n_bands,
        n_frames,
        mixture: self.gpu.buffer(total * self.dim),
        x: self.gpu.buffer(total * self.d_k),
        buf_a: self.gpu.buffer(total * self.d_k),
        buf_b: self.gpu.buffer(total * self.d_k),
        buf_d_n: self.gpu.buffer(total * d_n_stride),
        buf_proj: self.gpu.buffer(total * h),
        spp,
        fused,
        global_f: self.gpu.buffer(global_sz),
        global_ctx: self.gpu.buffer(global_sz),
        tmp_g1: self.gpu.buffer(global_sz),
        tmp_g2: self.gpu.buffer(global_sz),
        tmp_gv: self.gpu.buffer(tmp_gv_sz),
        q_pack: self.gpu.buffer(q_sz),
        k_pack: self.gpu.buffer(k_sz),
        v_t: self.gpu.buffer(vt_sz),
        scores: self.gpu.buffer(scores_sz),
        ctx: self.gpu.buffer(ctx_sz),
        zero_bias: self.gpu.upload(&vec![0.0; zero_len])?,
        read: self.gpu.readback(total * self.dim),
        groups: Groups::new(),
      });
    }
    Ok(self.arena.as_mut().expect("just built"))
  }

  /// Runs the weight-shared recurrent separator over `[n_bands, n_frames, dim]` on the GPU.
  pub fn forward(&mut self, mixture: &[f32], n_bands: usize, n_frames: usize) -> Result<Vec<f32>> {
    let total = n_bands * n_frames;
    if total == 0 {
      return Ok(Vec::new());
    }
    assert!(self.depth >= 3, "GPU separator requires depth >= 3, got {}", self.depth);

    self.ensure_arena(n_bands, n_frames)?;
    let d = self.dim;
    let d_k = self.d_k;
    let d_n = self.d_n;
    let n_iter = self.n_iter;
    let concat_w = &self.concat_w;
    let concat_b = &self.concat_b;
    let concat_prelu = self.concat_prelu;
    let freq_path = &self.freq_path;
    let frame_path = &self.frame_path;
    let gpu = &self.gpu;
    let arena = self.arena.as_mut().expect("just built");

    gpu.write(&arena.mixture, mixture);

    let b_lens = spp_lens(n_bands, self.depth);
    let t_lens = spp_lens(n_frames, self.depth);

    let record_uconv = |pass: &mut Pass<'_>,
                        uconv: &GpuUConv,
                        inp: &Buffer,
                        out_res: &Buffer,
                        seq_len: usize,
                        other_len: usize,
                        lens: &[usize],
                        buf_d_n: &Buffer,
                        buf_proj: &Buffer,
                        spp: &[Buffer],
                        fused: &[Buffer],
                        global_f: &Buffer,
                        global_ctx: &Buffer,
                        tmp_g1: &Buffer,
                        tmp_g2: &Buffer,
                        tmp_gv: &Buffer| {
      let h = uconv.hidden;
      // 1. proj_in -> buf_proj (F32), then GlobLN+PReLU packed into buf_d_n (F16x2, dead until
      //    proj_out).
      pass.gemm(inp, &uconv.proj_in, buf_proj, total, Epilogue::Bias);
      pass.tiger_glob_ln_to_h(
        buf_proj,
        &uconv.in_norm.w,
        &uconv.in_norm.b,
        buf_d_n,
        TigerGlobLnArgs {
          other: other_len,
          len: seq_len,
          c: h,
          eps: 1e-8,
          prelu: Some(uconv.in_prelu),
        },
      );
      for l in 0..uconv.spp.len() {
        let src = if l == 0 { buf_d_n } else { &spp[l - 1] };
        let in_l = if l == 0 { seq_len } else { lens[l - 1] };
        let s = &uconv.spp[l];
        pass.tiger_dw_conv_norm_h(
          src,
          &s.dw_w,
          s.dw_b.as_ref(),
          (&s.norm.w, &s.norm.b),
          &spp[l],
          TigerDwConvArgs {
            other: other_len,
            in_len: in_l,
            c: h,
            kernel: s.kernel,
            stride: s.stride,
            sigmoid: false,
            relu: false,
          },
        );
      }
      let g_len = lens[lens.len() - 1];
      if spp.len() == 5 {
        pass.tiger_avg_pool5_h(
          [&spp[0], &spp[1], &spp[2], &spp[3], &spp[4]],
          [lens[0], lens[1], lens[2], lens[3], lens[4]],
          global_f,
          other_len,
          h,
          g_len,
        );
      } else {
        for l in 0..spp.len() {
          pass.tiger_avg_pool_add_h(
            &spp[l],
            global_f,
            TigerAvgPoolArgs {
              other: other_len,
              c: h,
              src_len: lens[l],
              dst_len: g_len,
              overwrite: l == 0,
            },
          );
        }
      }
      let g_rows = other_len * g_len;
      let ga = &uconv.globalatt;
      pass.gemm(global_f, &ga.fc1, tmp_g1, g_rows, Epilogue::Bias);
      pass.tiger_glob_ln(
        tmp_g1,
        &ga.fc1_norm.w,
        &ga.fc1_norm.b,
        TigerGlobLnArgs { other: other_len, len: g_len, c: h, eps: 1e-8, prelu: None },
      );
      pass.tiger_dw_conv_norm(
        tmp_g1,
        &ga.dw_w,
        Some(&ga.dw_b),
        None,
        tmp_g2,
        TigerDwConvArgs {
          other: other_len,
          in_len: g_len,
          c: h,
          kernel: 5,
          stride: 1,
          sigmoid: false,
          relu: true,
        },
      );
      pass.gemm(tmp_g2, &ga.fc2, global_ctx, g_rows, Epilogue::Bias);
      pass.tiger_glob_ln(
        global_ctx,
        &ga.fc2_norm.w,
        &ga.fc2_norm.b,
        TigerGlobLnArgs { other: other_len, len: g_len, c: h, eps: 1e-8, prelu: None },
      );

      // Fuse levels 0..depth-1 in packed F16x2 (fused[0] aliases buf_d_n; fused[depth-1] is never
      // read).
      for l in 0..uconv.fuse.len() {
        let ims = &uconv.fuse[l];
        let dst = if l == 0 { buf_d_n } else { &fused[l - 1] };
        pass.tiger_dw_conv_norm_pair(
          global_ctx,
          &ims.gv_params,
          tmp_gv,
          TigerConvDims { other: other_len, in_len: g_len, c: h, kernel: ims.gv_kernel },
        );
        pass.tiger_dw_conv_norm_ims_h(
          &spp[l],
          &ims.local_w,
          (&ims.local_nw, &ims.local_nb),
          tmp_gv,
          dst,
          TigerImsArgs {
            other: other_len,
            local_len: lens[l],
            global_len: g_len,
            c: h,
            kernel: ims.local_kernel,
          },
          false,
        );
      }

      // Decode last_layer from depth-2 down to 0 into spp[i] (F16x2), except i == 0 writes F32
      // straight into buf_proj for proj_out.
      for i in (0..uconv.last.len()).rev() {
        let ims = &uconv.last[i];
        let loc = if i == 0 { buf_d_n } else { &fused[i - 1] };
        let (glo, g_l) = if i == uconv.last.len() - 1 {
          // Upstream quirk: i == depth - 2 reads fused[i - 1], not fused[depth - 1].
          let src = if i - 1 == 0 { buf_d_n } else { &fused[i - 2] };
          (src, lens[i - 1])
        } else {
          (&spp[i + 1], lens[i + 1])
        };
        pass.tiger_dw_conv_norm_pair_h(
          glo,
          &ims.gv_params,
          tmp_gv,
          TigerConvDims { other: other_len, in_len: g_l, c: h, kernel: ims.gv_kernel },
        );
        let (dst, out_f32) = if i == 0 { (buf_proj, true) } else { (&spp[i], false) };
        pass.tiger_dw_conv_norm_ims_h(
          loc,
          &ims.local_w,
          (&ims.local_nw, &ims.local_nb),
          tmp_gv,
          dst,
          TigerImsArgs {
            other: other_len,
            local_len: lens[i],
            global_len: g_l,
            c: h,
            kernel: ims.local_kernel,
          },
          out_f32,
        );
      }

      pass.gemm(buf_proj, &uconv.proj_out, buf_d_n, total, Epilogue::Bias);
      pass.tiger_add_pack_res(buf_d_n, inp, out_res, TigerPackDims { rows: total, d, d_n, d_k });
    };

    let record_mhsa = |pass: &mut Pass<'_>,
                       attn: &GpuMhsa,
                       x_buf: &Buffer,
                       concat_buf: &Buffer,
                       buf_d_n: &Buffer,
                       seq_len: usize,
                       other_len: usize,
                       q_pack: &Buffer,
                       k_pack: &Buffer,
                       v_t: &Buffer,
                       scores: &Buffer,
                       ctx: &Buffer,
                       zero_bias: &Buffer| {
      let hc = attn.hid_chan;
      let vh = attn.v_head;
      let qk_dim = other_len * hc;
      let qk_dim_p = qk_dim.next_multiple_of(32);
      let seq_len_ld = gemm_out_stride(seq_len);
      let scale = 1.0 / (qk_dim as f32).sqrt();
      let qkv_w = attn.qkv_all.width();

      let k_lin = tiger_linear_view(k_pack, zero_bias, seq_len, qk_dim_p);
      let v_lin = tiger_linear_view(v_t, zero_bias, other_len * vh, seq_len_ld);
      let v_out_stride = v_lin.width();

      pass.gemm(x_buf, &attn.qkv_all, buf_d_n, total, Epilogue::Bias);
      for hi in 0..attn.n_head {
        pass.tiger_qkv_post(
          buf_d_n,
          &attn.head_params,
          q_pack,
          k_pack,
          v_t,
          TigerQkvPostArgs {
            seq_len,
            other_len,
            hc,
            vh,
            qkv_all_n: qkv_w,
            qk_dim_p,
            seq_len_k: seq_len_ld,
            head_idx: hi,
          },
        );
        pass.gemm(q_pack, &k_lin, scores, seq_len, Epilogue::Bias);
        pass.tiger_softmax_rows(scores, seq_len, seq_len_ld, seq_len_ld, scale);
        pass.gemm(scores, &v_lin, ctx, seq_len, Epilogue::Bias);
        pass.tiger_scatter_ctx(
          ctx,
          concat_buf,
          TigerScatterCtxArgs {
            seq_len,
            other_len,
            vh,
            v_dim_n: v_out_stride,
            d,
            d_k,
            head_idx: hi,
            is_last: hi + 1 == attn.n_head,
          },
        );
      }
      pass.gemm(concat_buf, &attn.out_proj, buf_d_n, total, Epilogue::Bias);
      pass.tiger_out_proj_post(
        buf_d_n,
        &attn.out_norm.w,
        &attn.out_norm.b,
        x_buf,
        TigerPackDims { rows: total, d, d_n, d_k },
        attn.out_prelu,
      );
    };

    gpu.run(&mut arena.groups, &arena.mixture, &arena.read, total * d, |pass| {
      pass.layers_range(n_iter, |pass, iter| {
        let concat = (iter > 0).then_some((concat_w, concat_b, concat_prelu));
        let x_in = if iter == 0 { &arena.mixture } else { &arena.x };
        pass.tiger_concat_transpose(
          &arena.mixture,
          x_in,
          concat,
          &arena.buf_a,
          TigerTransposeDims { d0: n_bands, d1: n_frames, d, d_k },
        );

        // freq_path: [T, B, D_k], concat scratch in arena.x.
        record_uconv(
          pass,
          &freq_path.uconv,
          &arena.buf_a,
          &arena.buf_b,
          n_bands,
          n_frames,
          &b_lens,
          &arena.buf_d_n,
          &arena.buf_proj,
          &arena.spp,
          &arena.fused,
          &arena.global_f,
          &arena.global_ctx,
          &arena.tmp_g1,
          &arena.tmp_g2,
          &arena.tmp_gv,
        );
        record_mhsa(
          pass,
          &freq_path.attn,
          &arena.buf_b,
          &arena.x,
          &arena.buf_d_n,
          n_bands,
          n_frames,
          &arena.q_pack,
          &arena.k_pack,
          &arena.v_t,
          &arena.scores,
          &arena.ctx,
          &arena.zero_bias,
        );
        pass.tiger_ln_add_res_transpose(
          &arena.buf_b,
          &arena.buf_a,
          &freq_path.norm.w,
          &freq_path.norm.b,
          &arena.x,
          TigerTransposeDims { d0: n_frames, d1: n_bands, d, d_k },
        );

        // frame_path: [B, T, D_k], concat scratch in arena.buf_a.
        record_uconv(
          pass,
          &frame_path.uconv,
          &arena.x,
          &arena.buf_b,
          n_frames,
          n_bands,
          &t_lens,
          &arena.buf_d_n,
          &arena.buf_proj,
          &arena.spp,
          &arena.fused,
          &arena.global_f,
          &arena.global_ctx,
          &arena.tmp_g1,
          &arena.tmp_g2,
          &arena.tmp_gv,
        );
        record_mhsa(
          pass,
          &frame_path.attn,
          &arena.buf_b,
          &arena.buf_a,
          &arena.buf_d_n,
          n_frames,
          n_bands,
          &arena.q_pack,
          &arena.k_pack,
          &arena.v_t,
          &arena.scores,
          &arena.ctx,
          &arena.zero_bias,
        );
        if iter + 1 == n_iter {
          // `arena.mixture` is dead after the final `concat_transpose`; pack unpadded output here.
          pass.tiger_ln_add_res_pack(
            &arena.buf_b,
            &arena.x,
            &frame_path.norm.w,
            &frame_path.norm.b,
            &arena.mixture,
            TigerLnResDims { rows: total, d, d_k },
          );
          &arena.mixture
        } else {
          pass.tiger_ln_add_res_inplace(
            &arena.buf_b,
            &frame_path.norm.w,
            &frame_path.norm.b,
            &arena.x,
            TigerLnResDims { rows: total, d, d_k },
          );
          &arena.x
        }
      });
    })
  }
}
