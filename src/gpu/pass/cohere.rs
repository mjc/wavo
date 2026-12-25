// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::super::{Buffer, Gpu, Pipeline, module, pipeline, shader};
use super::{HeadNormMode, Pass};

/// `cohere.wgsl`.
pub(in crate::gpu) struct Cohere {
  pub(super) head_norm: Pipeline,
  pub(super) qkv_norm_pack: Pipeline,
  pub(super) swiglu_rows: Pipeline,
}

impl Cohere {
  pub(super) fn compile(gpu: &Gpu) -> Self {
    let m = module(&gpu.device, &shader::cohere_source(gpu.reduction(0)));
    let k = |entry: &str| pipeline(&gpu.device, &m, entry, &[]);
    Cohere {
      head_norm: k("head_norm"),
      qkv_norm_pack: k("qkv_norm_pack"),
      swiglu_rows: k("swiglu_rows"),
    }
  }

  fn get(gpu: &Gpu) -> &Self {
    gpu.kernels.cohere.get_or_init(|| Self::compile(gpu))
  }
}

struct HeadNormArgs<'a> {
  dims: [usize; 4],
  split: usize,
  mode: HeadNormMode,
  rope: Option<(&'a Buffer, usize)>,
}

/// Shared shape and normalization options for [`Pass::qk_norm_order`] and [`Pass::qk_norm_lane`].
#[derive(Clone, Copy)]
pub(crate) struct QkNormArgs {
  /// `[stride, heads, kv_heads, head_dim]`.
  pub dims: [usize; 4],
  pub eps: f32,
  pub rope_first: bool,
}

/// Shape and normalization options for [`Pass::qkv_norm_pack`] and
/// [`Pass::qkv_norm_pack_order`].
#[derive(Clone, Copy)]
pub(crate) struct QkvNormPackArgs {
  /// `[heads, kv_heads, head_dim]`.
  pub dims: [usize; 3],
  pub eps: f32,
  /// `[cols, pos]` in the KV cache.
  pub pos_cols: [usize; 2],
}

impl Pass<'_> {
  /// The RMS norm of each attention head in place, `x · w / √(mean(x²) + eps)` over its `hd`
  /// values with `w` from `w[offset..]`: `heads` heads from float `first` of each of `rows` rows
  /// `stride` floats apart. With `rope` (a table and the first row's position) the pairs (i, i +
  /// hd/2) then rotate as GPT-NeoX does, the table holding per position hd/2 cosines, then as
  /// many sines.
  pub fn head_norm(
    &mut self,
    x: &Buffer,
    (w, offset): (&Buffer, usize),
    rows: usize,
    [stride, first, heads, hd]: [usize; 4],
    eps: f32,
    rope: Option<(&Buffer, usize)>,
  ) {
    self.head_norms_mode(
      x,
      (w, offset),
      rows,
      HeadNormArgs {
        dims: [stride, first, heads, hd],
        split: usize::MAX,
        mode: HeadNormMode::from_rope_order(eps, false, rope.is_some()),
        rope,
      },
    );
  }

  /// `head_norm` of q's `heads` heads from float 0 of each row with `w[..hd]`, and of k's
  /// `kv_heads` right after them with `w[hd..]`, in one dispatch.
  pub fn qk_norm(
    &mut self,
    x: &Buffer,
    w: &Buffer,
    rows: usize,
    dims: [usize; 4],
    eps: f32,
    rope: Option<(&Buffer, usize)>,
  ) {
    self.qk_norm_order(x, w, rows, rope, QkNormArgs { dims, eps, rope_first: false });
  }

  /// Like [`qk_norm`](Self::qk_norm), applying RoPE before the learned norm weights when
  /// `args.rope_first` is true.
  pub fn qk_norm_order(
    &mut self,
    x: &Buffer,
    w: &Buffer,
    rows: usize,
    rope: Option<(&Buffer, usize)>,
    args: QkNormArgs,
  ) {
    let [stride, heads, kv_heads, hd] = args.dims;
    self.head_norms_mode(
      x,
      (w, 0),
      rows,
      HeadNormArgs {
        dims: [stride, 0, heads + kv_heads, hd],
        split: heads,
        mode: HeadNormMode::from_rope_order(args.eps, args.rope_first, rope.is_some()),
        rope,
      },
    );
  }

  /// Rotary embedding in place over `heads` heads of `hd` from float `first` of each of `rows`
  /// rows `stride` floats apart, at the positions `pos..`, for a model whose heads have no learned
  /// norm. The pairs (i, i + hd / 2) rotate by the table's per-position hd / 2 cosines, then as
  /// many sines.
  pub fn rope_heads(
    &mut self,
    x: &Buffer,
    rows: usize,
    dims: [usize; 4],
    (table, pos): (&Buffer, usize),
  ) {
    self.head_norms_mode(
      x,
      (table, 0),
      rows,
      HeadNormArgs {
        dims,
        split: usize::MAX,
        mode: HeadNormMode::RopeOnly,
        rope: Some((table, pos)),
      },
    );
  }

  /// [`qk_norm_order`](Self::qk_norm_order) of one row `row` of a batch's `x`, whose rows are
  /// `args.dims[0]` floats apart, at the position `rope.1`.
  #[cfg(test)]
  pub fn qk_norm_lane(
    &mut self,
    x: &Buffer,
    w: &Buffer,
    row: usize,
    rope: (&Buffer, usize),
    args: QkNormArgs,
  ) {
    let [stride, heads, kv_heads, hd] = args.dims;
    self.head_norms_mode(
      x,
      (w, 0),
      1,
      HeadNormArgs {
        dims: [stride, row * stride, heads + kv_heads, hd],
        split: heads,
        mode: HeadNormMode::from_rope_order(args.eps, args.rope_first, true),
        rope: Some(rope),
      },
    );
  }

  fn head_norms_mode(
    &mut self,
    x: &Buffer,
    (w, offset): (&Buffer, usize),
    rows: usize,
    args: HeadNormArgs<'_>,
  ) {
    let [stride, first, heads, hd] = args.dims;
    let (table, pos) = args.rope.unwrap_or((w, 0));
    let params = [
      stride as u32,
      first as u32,
      hd as u32,
      args.mode.eps_bits(),
      offset as u32,
      pos as u32,
      args.mode.cohere_opcode(),
      args.split.min(u32::MAX as usize) as u32,
    ];
    self.run(&Cohere::get(self.gpu).head_norm, &[x, w, table], &params, [heads, rows, 1]);
  }

  /// Like [`qkv_norm_pack_order`](Self::qkv_norm_pack_order), with norm before RoPE.
  #[allow(dead_code)]
  pub fn qkv_norm_pack(
    &mut self,
    qkv: &Buffer,
    w: &Buffer,
    table: &Buffer,
    cache: &Buffer,
    args: QkvNormPackArgs,
  ) {
    self.qkv_norm_pack_order(qkv, w, table, cache, args, false);
  }

  /// Like [`qkv_norm_pack`](Self::qkv_norm_pack), applying RoPE before learned norm weights when
  /// `rope_first` is true.
  pub fn qkv_norm_pack_order(
    &mut self,
    qkv: &Buffer,
    w: &Buffer,
    table: &Buffer,
    cache: &Buffer,
    args: QkvNormPackArgs,
    rope_first: bool,
  ) {
    let [heads, kv_heads, hd] = args.dims;
    let [cols, pos] = args.pos_cols;
    let params =
      [heads, kv_heads, hd, args.eps.to_bits() as usize, cols, pos, usize::from(rope_first)]
        .map(|v| v as u32);
    self.run(
      &Cohere::get(self.gpu).qkv_norm_pack,
      &[qkv, w, table, cache],
      &params,
      [heads + 2 * kv_heads, 1, 1],
    );
  }

  /// [`qkv_norm_pack_order`](Self::qkv_norm_pack_order) for a model whose heads have no learned
  /// norm: rotates q in place and k into the cache, and packs k and v into the F16 cache, at
  /// `pos`.
  pub fn qkv_rope_pack_order(
    &mut self,
    qkv: &Buffer,
    table: &Buffer,
    cache: &Buffer,
    [heads, kv_heads, hd]: [usize; 3],
    [cols, pos]: [usize; 2],
  ) {
    let params = [heads, kv_heads, hd, 0, cols, pos, 0, 1].map(|v| v as u32);
    self.run(
      &Cohere::get(self.gpu).qkv_norm_pack,
      &[qkv, table, table, cache],
      &params,
      [heads + 2 * kv_heads, 1, 1],
    );
  }

  /// SwiGLU over `rows` rows of `h` `[x | gate]` 2·`ch` wide: `y` `[rows][ch]` = SiLU(gate) · x.
  pub fn swiglu_rows(&mut self, h: &Buffer, y: &Buffer, rows: usize, ch: usize) {
    self.swiglu_rows_layout(h, y, rows, ch, false);
  }

  /// Like [`swiglu_rows`](Self::swiglu_rows), with `interleaved = true` for `[x0, gate0, ...]` rows.
  pub fn swiglu_rows_layout(
    &mut self,
    h: &Buffer,
    y: &Buffer,
    rows: usize,
    ch: usize,
    interleaved: bool,
  ) {
    let k = &Cohere::get(self.gpu).swiglu_rows;
    self.run(k, &[h, y], &[ch as u32, interleaved as u32], [ch.div_ceil(256), rows, 1]);
  }
}
