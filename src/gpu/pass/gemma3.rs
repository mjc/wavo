// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::super::{
  ATTEND_KEYS, Buffer, Channels, Gpu, Pipeline, attend_len, module, pipeline, shader,
};
use super::Pass;

/// `gemma3.wgsl`.
pub(in crate::gpu) struct Gemma3 {
  pub(super) geglu: Pipeline,
  pub(super) rms_add: Pipeline,
  pub(super) scale: Pipeline,
  pub(super) kv_pack: Pipeline,
  pub(super) attend: Pipeline,
  pub(super) combine: Pipeline,
}

impl Gemma3 {
  pub(super) fn compile(gpu: &Gpu) -> Self {
    let m = module(&gpu.device, &shader::gemma3_source());
    let k = |entry: &str| pipeline(&gpu.device, &m, entry, &[]);
    Gemma3 {
      geglu: k("geglu"),
      rms_add: k("rms_add"),
      scale: k("scale"),
      kv_pack: k("kv_pack"),
      attend: k("attend"),
      combine: k("combine"),
    }
  }

  fn get(gpu: &Gpu) -> &Self {
    gpu.kernels.gemma3.get_or_init(|| Self::compile(gpu))
  }
}

/// Parameters for [`Pass::g3_rms_add`].
#[derive(Clone, Copy)]
pub(crate) struct G3RmsAddArgs {
  pub rows: usize,
  pub cols: usize,
  pub offset: usize,
  pub eps: f32,
}

/// Parameters for [`Pass::g3_kv_pack`] and [`Pass::g3_kv_pack_at`].
#[derive(Clone, Copy)]
pub(crate) struct G3KvPackArgs {
  pub rows: usize,
  pub pos: usize,
  pub kv_heads: usize,
  pub hd: usize,
  pub cols: usize,
}

/// Shape and sliding-window parameters for [`Pass::g3_attend`] and [`Pass::g3_attend_lane`].
#[derive(Clone, Copy)]
pub(crate) struct G3AttendArgs {
  /// `[n, cols]`: valid key count and KV cache width.
  pub keys: [usize; 2],
  /// `[rows, stride]` for [`Pass::g3_attend`], or `[lane, stride]` for [`Pass::g3_attend_lane`].
  pub query: [usize; 2],
  /// `[heads, head_dim, group]`.
  pub heads: [usize; 3],
  /// Sliding window width in keys (`0` attends to all keys).
  pub window: usize,
}

impl Pass<'_> {
  /// GeGLU over `rows` rows of `ch`: `out = gelu(gate) · up`, in place when `out` is `up`.
  pub(crate) fn g3_geglu(
    &mut self,
    up: &Buffer,
    gate: &Buffer,
    out: &Buffer,
    rows: usize,
    ch: usize,
  ) {
    let params = [ch as u32, 0, 0, 0, 0, 0, 0, 0];
    self.run(&Gemma3::get(self.gpu).geglu, &[up, gate, out], &params, [ch.div_ceil(256), rows, 1]);
  }

  /// `x[args.offset..] += RMSNorm(t, w, args.eps)` over `args.rows` rows of `args.cols`, in place
  /// on `x`.
  pub(crate) fn g3_rms_add(&mut self, x: &Buffer, t: &Buffer, w: &Channels, args: G3RmsAddArgs) {
    let params = [args.cols as u32, args.offset as u32, args.eps.to_bits(), 0, 0, 0, 0, 0];
    self.run(&Gemma3::get(self.gpu).rms_add, &[x, t, &w.w], &params, [args.rows, 1, 1]);
  }

  /// `x[offset..offset + n] *= s`.
  pub(crate) fn g3_scale(&mut self, x: &Buffer, offset: usize, n: usize, s: f32) {
    let params = [n as u32, s.to_bits(), offset as u32, 0, 0, 0, 0, 0];
    self.run(&Gemma3::get(self.gpu).scale, &[x], &params, [n.div_ceil(256).min(65535), 1, 1]);
  }

  /// Packs `args.rows` rows of K and V into the F16 cache at positions `args.pos..`, K then V by
  /// position.
  pub(crate) fn g3_kv_pack(&mut self, k: &Buffer, v: &Buffer, cache: &Buffer, args: G3KvPackArgs) {
    self.g3_kv_pack_at(k, v, cache, args, 0);
  }

  /// [`g3_kv_pack`](Self::g3_kv_pack) reading the source rows from `src_row` on, so a batched
  /// lane packs straight out of the batch's K/V without copying its row first.
  pub(crate) fn g3_kv_pack_at(
    &mut self,
    k: &Buffer,
    v: &Buffer,
    cache: &Buffer,
    args: G3KvPackArgs,
    src_row: usize,
  ) {
    let params = [
      args.kv_heads as u32,
      args.hd as u32,
      args.cols as u32,
      args.pos as u32,
      src_row as u32,
      0,
      0,
      0,
    ];
    self.run(
      &Gemma3::get(self.gpu).kv_pack,
      &[k, v, cache],
      &params,
      [args.kv_heads, args.rows, 1],
    );
  }

  /// Causal GQA attention of `args.query[0]` query rows over the F16 cache, each row over at most
  /// the last `args.window` keys (every key when 0), through `part` (`attend_len` floats).
  pub(crate) fn g3_attend(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    (part, len): (&Buffer, usize),
    o: &Buffer,
    args: G3AttendArgs,
  ) {
    let [n, cols] = args.keys;
    let [rows, stride] = args.query;
    let [heads, hd, group] = args.heads;
    let scale = (1.0 / (hd as f32).sqrt()).to_bits();
    let per = (len / attend_len(n, heads, hd)).max(1);
    for first in (0..rows).step_by(per) {
      let r = per.min(rows - first);
      let keys = n + first + r - rows;
      let params = [
        keys as u32,
        hd as u32,
        scale,
        cols as u32,
        group as u32,
        first as u32,
        stride as u32,
        args.window as u32,
      ];
      let k = Gemma3::get(self.gpu);
      self.run(&k.attend, &[q, kv, part, o], &params, [keys.div_ceil(ATTEND_KEYS), heads, r]);
      if keys > ATTEND_KEYS {
        self.run(&k.combine, &[part, o], &params, [heads, r, 1]);
      }
    }
  }

  /// [`g3_attend`](Self::g3_attend) of one row `args.query[0]` of a batch's queries: `q` rows
  /// `args.query[1]` floats apart, over the cache `kv`, at `args.keys[0]` keys, into row
  /// `args.query[0]` of `o`.
  pub(crate) fn g3_attend_lane(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    part: &Buffer,
    o: &Buffer,
    args: G3AttendArgs,
  ) {
    let [n, cols] = args.keys;
    let [lane, stride] = args.query;
    let [heads, hd, group] = args.heads;
    let scale = (1.0 / (hd as f32).sqrt()).to_bits();
    let params = [
      n as u32,
      hd as u32,
      scale,
      cols as u32,
      group as u32,
      lane as u32,
      stride as u32,
      args.window as u32,
    ];
    let k = Gemma3::get(self.gpu);
    self.run(&k.attend, &[q, kv, part, o], &params, [n.div_ceil(ATTEND_KEYS), heads, 1]);
    if n > ATTEND_KEYS {
      self.run(&k.combine, &[part, o], &params, [heads, 1, 1]);
    }
  }
}
