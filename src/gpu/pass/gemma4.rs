// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::super::{Buffer, Channels, G4_MAX_HEAD, Gpu, Pipeline, module, pipeline, shader};
use super::Pass;

/// `gemma4.wgsl`.
pub(in crate::gpu) struct Gemma4 {
  pub(super) gelu_mul: Pipeline,
  pub(super) ple: Pipeline,
  pub(super) rms_add_scale: Pipeline,
  pub(super) pack: Pipeline,
  pub(super) pack_rows: Pipeline,
  pub(super) head_norm_rows: Pipeline,
  pub(super) attend: Pipeline,
  pub(super) attend_pos: Pipeline,
}

impl Gemma4 {
  pub(super) fn compile(gpu: &Gpu) -> Self {
    let m = module(&gpu.device, &shader::gemma4_source(gpu.reduction(0)));
    let k = |entry: &str| pipeline(&gpu.device, &m, entry, &[]);
    Gemma4 {
      gelu_mul: k("g4_gelu_mul"),
      ple: k("g4_ple"),
      rms_add_scale: k("g4_rms_add_scale"),
      pack: k("g4_pack"),
      pack_rows: k("g4_pack_rows"),
      head_norm_rows: k("g4_head_norm_rows"),
      attend: k("g4_attend_rows"),
      attend_pos: k("g4_attend_rows_pos"),
    }
  }

  fn get(gpu: &Gpu) -> &Self {
    gpu.kernels.gemma4.get_or_init(|| Self::compile(gpu))
  }
}

/// Parameters for [`Pass::g4_rms_add_scale`].
#[derive(Clone, Copy)]
pub(crate) struct G4RmsAddArgs {
  pub rows: usize,
  pub cols: usize,
  pub eps: f32,
  pub scale: f32,
}

/// Parameters for [`Pass::g4_head_norm_rows`].
#[derive(Clone, Copy)]
pub(crate) struct G4HeadNormArgs {
  pub rows: usize,
  /// `[stride, first, heads, head_dim]`.
  pub dims: [usize; 4],
  pub eps: f32,
}

/// Shape and window parameters for [`Pass::g4_attend`], [`Pass::g4_attend_from`], and
/// [`Pass::g4_attend_pos`].
#[derive(Clone, Copy)]
pub(crate) struct G4AttendArgs {
  /// `[heads, kv_heads, head_dim]`.
  pub dims: [usize; 3],
  /// Cache width in positions (or lane cache stride for [`Pass::g4_attend_pos`]).
  pub cols: usize,
  /// Sliding window width in keys (`0` attends to all keys).
  pub window: usize,
  pub rows: usize,
}

impl Pass<'_> {
  /// `o[r][i] = gelu(a[r][i]) · b[r · stride + off + i]` for `rows` rows of `n` columns.
  pub(crate) fn g4_gelu_mul(
    &mut self,
    a: &Buffer,
    b: &Buffer,
    o: &Buffer,
    (rows, n): (usize, usize),
    (stride, off): (usize, usize),
  ) {
    let p = [n as u32, stride as u32, off as u32, 0, 0, 0, 0, 0];
    self.run(&Gemma4::get(self.gpu).gelu_mul, &[a, b, o], &p, [n.div_ceil(256), rows, 1]);
  }

  /// `o = (ctx + tok · tok_scale) · scale` over `n` floats.
  pub(crate) fn g4_ple(
    &mut self,
    ctx: &Buffer,
    tok: &Buffer,
    o: &Buffer,
    n: usize,
    (tok_scale, scale): (f32, f32),
  ) {
    let p = [n as u32, tok_scale.to_bits(), scale.to_bits(), 0, 0, 0, 0, 0];
    let groups = n.div_ceil(256);
    let size = [groups.min(65535), groups.div_ceil(65535), 1];
    self.run(&Gemma4::get(self.gpu).ple, &[ctx, tok, o], &p, size);
  }

  /// `dst = (x + args.scale · rms_norm(out, n))` over `args.rows` rows of `args.cols` floats, the
  /// residual add after a post-norm with an optional output scale.
  pub(crate) fn g4_rms_add_scale(
    &mut self,
    out: &Buffer,
    n: &Channels,
    x: &Buffer,
    dst: &Buffer,
    args: G4RmsAddArgs,
  ) {
    let p =
      [args.cols as u32, args.rows as u32, args.scale.to_bits(), args.eps.to_bits(), 0, 0, 0, 0];
    self.run(&Gemma4::get(self.gpu).rms_add_scale, &[out, &n.w, x, dst], &p, [args.rows, 1, 1]);
  }

  /// Packs `rows` f32 rows of `src` (`len` floats each) as F16 pairs into `dst` from row `at`:
  /// the packed K/V cache, two halves per word.
  pub(crate) fn g4_pack(&mut self, src: &Buffer, dst: &Buffer, len: usize, rows: usize, at: usize) {
    let pairs = len / 2;
    let p = [pairs as u32, len as u32, at as u32, 0, 0, 0, 0, 0];
    self.run(&Gemma4::get(self.gpu).pack, &[src, dst], &p, [pairs.div_ceil(256), rows, 1]);
  }

  /// Like [`g4_pack`](Self::g4_pack), one row per lane at its own position `pos[row]`, each lane's
  /// cache `stride` rows apart: `dst[(row · stride + pos[row]) · pairs + i]`.
  pub(crate) fn g4_pack_rows(
    &mut self,
    src: &Buffer,
    dst: &Buffer,
    pos: &Buffer,
    len: usize,
    rows: usize,
    stride: usize,
  ) {
    let pairs = len / 2;
    let p = [pairs as u32, len as u32, stride as u32, 0, 0, 0, 0, 0];
    self.run(
      &Gemma4::get(self.gpu).pack_rows,
      &[src, dst, pos],
      &p,
      [pairs.div_ceil(256), rows, 1],
    );
  }

  /// The RMS norm of each head of `args.rows` rows followed by NeoX RoPE, at each row's own
  /// position `pos[row]`: `x[row][head][..hd]`, `heads` heads from float `first`, `hd` wide, norm
  /// weights `w[offset..]`.
  pub(crate) fn g4_head_norm_rows(
    &mut self,
    x: &Buffer,
    w: &Buffer,
    table: &Buffer,
    pos: &Buffer,
    args: G4HeadNormArgs,
  ) {
    let [stride, first, heads, hd] = args.dims;
    let p = [stride as u32, first as u32, hd as u32, args.eps.to_bits(), 0, 0, 0, 0];
    let kernel = &Gemma4::get(self.gpu).head_norm_rows;
    self.run(kernel, &[x, w, table, pos], &p, [heads, args.rows, 1]);
  }

  /// Causal attention of `args.rows` query rows over the F16-packed caches `k` and `v` of
  /// `args.cols` positions, `args.window` keys at most (0: all), one workgroup per (head, row);
  /// row `r` sits at position `pos + r`.
  #[cfg(test)]
  pub(crate) fn g4_attend(
    &mut self,
    q: &Buffer,
    k: &Buffer,
    v: &Buffer,
    o: &Buffer,
    pos: usize,
    args: G4AttendArgs,
  ) {
    self.g4_attend_from(q, k, v, o, [pos, 0], args);
  }

  /// [`g4_attend`](Self::g4_attend) reading the cache from row `base` on (a batch lane's slice).
  pub(crate) fn g4_attend_from(
    &mut self,
    q: &Buffer,
    k: &Buffer,
    v: &Buffer,
    o: &Buffer,
    [pos, base]: [usize; 2],
    args: G4AttendArgs,
  ) {
    let [heads, kv_heads, hd] = args.dims;
    assert!(hd <= G4_MAX_HEAD, "g4_attend_rows supports head_dim <= {G4_MAX_HEAD}, got {hd}");
    let p = [
      hd as u32,
      heads as u32,
      kv_heads as u32,
      args.cols as u32,
      pos as u32,
      args.window as u32,
      0,
      base as u32,
    ];
    self.run(&Gemma4::get(self.gpu).attend, &[q, k, v, o], &p, [heads, args.rows, 1]);
  }

  /// [`g4_attend`](Self::g4_attend) of a batched decode step: row `r` is lane `r`, at position
  /// `pos[r]`, its cache `args.cols` rows into the shared buffer.
  pub(crate) fn g4_attend_pos(
    &mut self,
    q: &Buffer,
    k: &Buffer,
    v: &Buffer,
    o: &Buffer,
    pos: &Buffer,
    args: G4AttendArgs,
  ) {
    let [heads, kv_heads, hd] = args.dims;
    assert!(hd <= G4_MAX_HEAD, "g4_attend_rows supports head_dim <= {G4_MAX_HEAD}, got {hd}");
    let p = [
      hd as u32,
      heads as u32,
      kv_heads as u32,
      args.cols as u32,
      0,
      args.window as u32,
      0,
      args.cols as u32,
    ];
    let kernel = &Gemma4::get(self.gpu).attend_pos;
    self.run(kernel, &[q, k, v, o, pos], &p, [heads, args.rows, 1]);
  }
}
