// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use std::mem::MaybeUninit;

use wgpu::BindGroup;

use super::kernel::{ActiveOp, Facts, Interface, Kernel, LazyOp, OpSlot, SgPair};
use super::tiers::FastTier;
use super::{
  Buffer, Channels, ConvNorm, DeviceKind, Gpu, Groups, Kernels, Linear, Pipeline, kernels,
};
use crate::gpu::kernels::gemm::{Embed, EmbedBind, GemmParams};
#[cfg(any(test, feature = "cli"))]
use crate::gpu::kernels::ops_test;
use crate::gpu::kernels::{LayerNormFastKernel, decode};

mod attention;
mod cohere;
mod gemm;
mod gemma3;
mod gemma4;
mod qwen35;
mod qwen3_batch;
mod tdt;
mod tiger;
mod zap;

#[cfg(test)]
pub(crate) use attention::AttentionInput;
pub(crate) use attention::{AttendArgs, AttentionArgs};
pub(crate) use cohere::{QkNormArgs, QkvNormPackArgs};
pub(super) use gemm::OverflowDispatch;
pub(crate) use gemm::{GemvRmsArgs, StackedOut};
pub(crate) use gemma3::{G3AttendArgs, G3KvPackArgs, G3RmsAddArgs};
pub(crate) use gemma4::{G4AttendArgs, G4HeadNormArgs, G4RmsAddArgs};
pub(crate) use qwen3_batch::{KvCacheRef, Q3bAttendArgs, Q3bPackQ8Args, Q3bQkvArgs};
pub(crate) use qwen35::{
  Q35ArgmaxArgs, Q35AttendArgs, Q35AttnPrepArgs, Q35AttnPrepAt, Q35BatchLanes, Q35ConvArgs,
  Q35ConvAt, Q35GdnArgs, Q35GdnAt, Q35LaneMask, Q35LaneSlice,
};
pub(crate) use tiger::{
  TigerAvgPoolArgs, TigerConvDims, TigerDwConvArgs, TigerGlobLnArgs, TigerImsArgs, TigerLnResDims,
  TigerPackDims, TigerQkvPostArgs, TigerScatterCtxArgs, TigerTransposeDims, tiger_linear_view,
};
pub(crate) use zap::{Im2col2dArgs, MixNormArgs, RmsNormArgs, ZapConvArgs};

/// Head normalization and rotary ordering mode shared by head-norm / QKV-pack kernels.
#[derive(Clone, Copy)]
enum HeadNormMode {
  NormOnly { eps: f32 },
  NormThenRope { eps: f32 },
  RopeThenNorm { eps: f32 },
  RopeOnly,
}

impl HeadNormMode {
  const fn eps_bits(self) -> u32 {
    match self {
      Self::NormOnly { eps } | Self::NormThenRope { eps } | Self::RopeThenNorm { eps } => {
        eps.to_bits()
      }
      Self::RopeOnly => 0,
    }
  }

  /// `cohere.wgsl::head_norm` rotate opcode (`0`: norm, `1`: norm+rope, `2`: rope+norm,
  /// `3`: rope only).
  const fn cohere_opcode(self) -> u32 {
    match self {
      Self::NormOnly { .. } => 0,
      Self::NormThenRope { .. } => 1,
      Self::RopeThenNorm { .. } => 2,
      Self::RopeOnly => 3,
    }
  }

  const fn from_rope_order(eps: f32, rope_first: bool, has_rope: bool) -> Self {
    match (has_rope, rope_first) {
      (false, _) => Self::NormOnly { eps },
      (true, false) => Self::NormThenRope { eps },
      (true, true) => Self::RopeThenNorm { eps },
    }
  }

  const fn from_q3b(eps: f32, rope_first: bool, no_norm: bool) -> Self {
    match (no_norm, rope_first) {
      (true, _) => Self::RopeOnly,
      (false, true) => Self::RopeThenNorm { eps },
      (false, false) => Self::NormThenRope { eps },
    }
  }
}

/// Records kernel dispatches into a compute pass.
pub struct Pass<'a> {
  gpu: &'a Gpu,
  encoder: wgpu::CommandEncoder,
  pass: Option<wgpu::ComputePass<'static>>,
  groups: &'a mut Groups,
  /// Address of the last pipeline bound on the active compute pass (reset whenever a new pass
  /// begins). Every pipeline a dispatch uses outlives the pass -- it lives in the `Gpu` or in a
  /// caller scope around the `Pass` -- so comparing addresses skips `set_pipeline` without a
  /// reference-count clone, and two live pipelines never share one.
  last_pipeline: Option<*const Pipeline>,
  /// The call's number and the submissions marked so far (see `Gpu::marks`).
  call: u32,
  marked: u32,
  /// The last submission `flush` made.
  queued: Option<wgpu::SubmissionIndex>,
}

/// Row strides, destination column offset, and shape for [`Pass::copy_cols`].
#[derive(Clone, Copy)]
pub(crate) struct CopyColsArgs {
  pub src_stride: usize,
  pub dst_stride: usize,
  pub dst_off: usize,
  pub cols: usize,
  pub rows: usize,
}

/// Source slice, row count, K/V width, and destination cache coordinates for [`Pass::pack`] and
/// [`Pass::pack_at`].
#[derive(Clone, Copy)]
pub(crate) struct PackArgs {
  /// `[src, stride]`: start element and row stride in `x`.
  pub src: [usize; 2],
  pub rows: usize,
  /// K (and V) width in floats.
  pub d: usize,
  /// `[cols, col]`: cache capacity in positions and first position to write.
  pub cache: [usize; 2],
}

/// Kernel width, normalization kind, and `[t, ch]` shape for [`Pass::conv_glu`].
#[derive(Clone, Copy)]
pub(crate) struct ConvGluArgs {
  pub kernel: usize,
  pub norm: ConvNorm,
  pub t: usize,
  pub ch: usize,
}

/// Input image dimensions and output row slice for [`Pass::depthwise`].
#[derive(Clone, Copy)]
pub(crate) struct DepthwiseArgs {
  /// `[t, f, ch]`.
  pub image: [usize; 3],
  pub t0: usize,
  pub rows: usize,
}

impl<'a> Pass<'a> {
  pub(super) fn gpu(&self) -> &Gpu {
    self.gpu
  }

  pub(super) fn new(gpu: &'a Gpu, groups: &'a mut Groups, call: u32) -> Self {
    let (encoder, pass) = gpu.begin();
    Self {
      gpu,
      encoder,
      pass: Some(pass),
      groups,
      last_pipeline: None,
      call,
      marked: 0,
      queued: None,
    }
  }

  /// Ends the active compute pass and returns the underlying encoder for readback copies.
  pub(super) fn into_encoder(self) -> wgpu::CommandEncoder {
    drop(self.pass);
    self.encoder
  }

  /// Marks `out` complete, ends the active compute pass, and returns the encoder alongside the
  /// mark count and whether `flush` submitted intermediate work.
  pub(super) fn finish_call(mut self, out: &Buffer) -> (wgpu::CommandEncoder, u32, bool) {
    self.mark(out);
    let marked = self.marked;
    let queued = self.queued.is_some();
    drop(self.pass);
    (self.encoder, marked, queued)
  }

  /// Records an encoder's layers, `layer(pass, item)` for each item, each returning the buffer it
  /// wrote last; discrete GPUs flush every 8 layers (Apple M8 stays one submission), and other
  /// adapters flush every layer to stay well under driver timeouts.
  pub fn layers<'b, T>(&mut self, items: &[T], mut layer: impl FnMut(&mut Self, &T) -> &'b Buffer) {
    self.layers_range(items.len(), |p, i| layer(p, &items[i]));
  }

  /// [`layers`](Self::layers) over indices `0..count`, avoiding temporary index slices.
  pub(crate) fn layers_range<'b>(
    &mut self,
    count: usize,
    mut layer: impl FnMut(&mut Self, usize) -> &'b Buffer,
  ) {
    let every = if self.gpu.info.kind == DeviceKind::DiscreteGpu { 8 } else { 1 };
    let last = count.saturating_sub(1);
    for i in 0..count {
      let out = layer(self, i);
      if (i + 1) % every == 0 || i == last {
        self.flush(out);
      }
    }
  }

  /// Submits the work recorded so far, marked done once `after` is written, and waits for the
  /// submission before it. A driver may cancel a long request (i915 20 s after it was queued,
  /// while a slow GPU runs a minute of Parakeet for longer), so each request is short and at
  /// most two are queued. Errors show in `Gpu::run`'s last poll. With Apple's fast kernels (F = 8
  /// or Metal passthrough GEMM) a call stays one submission: splitting costs ~1% there, and a 20 s
  /// call ran fine.
  fn flush(&mut self, after: &Buffer) {
    if self.gpu.info.kernels == Kernels::Tensor
      || self.gpu.fast.metal_gemm.is_some()
      || self.gpu.fast.tier == Some(FastTier::Matrix8)
    {
      return;
    }
    self.mark(after);
    let (encoder, pass) = self.gpu.begin();
    self.pass = Some(pass);
    self.last_pipeline = None;
    let done = std::mem::replace(&mut self.encoder, encoder);
    let index = self.gpu.queue.submit([done.finish()]);
    if let Some(previous) = self.queued.replace(index) {
      let wait = wgpu::PollType::Wait { submission_index: Some(previous), timeout: None };
      let _ = self.gpu.device.poll(wait);
    }
  }

  /// Marks the work recorded since the last mark done, once `after` is written.
  /// Cached in `groups` by `(pipeline, buffers)` like every other dispatch.
  pub(super) fn mark(&mut self, after: &Buffer) {
    let ops = &self.gpu.kernels.ops;
    self.run_op_slot(
      &ops.mark,
      &kernels::MarkBind { mk_after: after, mk_marks: &self.gpu.marks },
      &kernels::MarkParams { slot: self.marked, call: self.call },
    );
    self.marked += 1;
  }

  /// Copies `(src_row, dst_row, count)` row ranges of `row_elems` floats from `src` to `dst`
  /// between compute passes, preserving queue order without reading back to the CPU.
  pub fn copy_rows(
    &mut self,
    src: &Buffer,
    dst: &Buffer,
    copies: &[(usize, usize, usize)],
    row_elems: usize,
  ) {
    if copies.iter().all(|&(_, _, n)| n == 0) {
      return;
    }
    let stride = (row_elems * 4) as u64;
    self.pass.take();
    for &(from, to, count) in copies {
      if count == 0 {
        continue;
      }
      self.encoder.copy_buffer_to_buffer(
        src,
        from as u64 * stride,
        dst,
        to as u64 * stride,
        count as u64 * stride,
      );
    }
    self.pass = Some(
      self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default()).forget_lifetime(),
    );
    self.last_pipeline = None;
  }

  /// Dispatches a portable [`OpSlot`] using its kernel's default `grid`.
  pub(super) fn run_op_slot<K: Kernel<Axis = ()>>(
    &mut self,
    op: &OpSlot<K>,
    bind: &<K::Abi as Interface>::Bind<'_>,
    params: &<K::Abi as Interface>::Params,
  ) {
    let pipe = op
      .get(self.gpu.compile_ctx(), ())
      .unwrap_or_else(|e| panic!("portable {} failed: {e}", K::DEF.name));
    self.dispatch_typed_shared::<K::Abi>(pipe, &op.abi.bgl, bind, params, K::grid(params));
  }

  /// Dispatches a portable [`OpSlot`] with an explicit external dispatch grid.
  fn run_op_slot_grid<K: Kernel<Axis = ()>>(
    &mut self,
    op: &OpSlot<K>,
    bind: &<K::Abi as Interface>::Bind<'_>,
    params: &<K::Abi as Interface>::Params,
    grid: [usize; 3],
  ) {
    let pipe = op
      .get(self.gpu.compile_ctx(), ())
      .unwrap_or_else(|e| panic!("portable {} failed: {e}", K::DEF.name));
    self.dispatch_typed_shared::<K::Abi>(pipe, &op.abi.bgl, bind, params, grid.map(|v| v as u32));
  }

  /// Dispatches a [`SgPair`] using `P::grid(params)`, recording any subgroup compile failure once
  /// and falling back cleanly to its portable sibling sharing the same [`Abi`].
  fn run_pair<P, S>(
    &mut self,
    pair: &SgPair<P, S>,
    use_sg: bool,
    bind: &<P::Abi as Interface>::Bind<'_>,
    params: &<P::Abi as Interface>::Params,
  ) where
    P: Kernel<Axis = ()>,
    S: Kernel<Abi = P::Abi, Axis = ()>,
  {
    let pipe = pair.get_or_panic(self.gpu.compile_ctx(), use_sg, (), |r| {
      self.gpu.record_lazy_rejected(r);
    });
    self.dispatch_typed_shared::<P::Abi>(pipe, &pair.abi.bgl, bind, params, P::grid(params));
  }

  /// Dispatches a [`SgPair`] with an explicit external dispatch grid, recording any subgroup
  /// compile failure once and falling back cleanly to its portable sibling sharing the same
  /// [`Abi`].
  fn run_pair_grid<P, S>(
    &mut self,
    pair: &SgPair<P, S>,
    use_sg: bool,
    bind: &<P::Abi as Interface>::Bind<'_>,
    params: &<P::Abi as Interface>::Params,
    grid: [usize; 3],
  ) where
    P: Kernel<Axis = ()>,
    S: Kernel<Abi = P::Abi, Axis = ()>,
  {
    let pipe = pair.get_or_panic(self.gpu.compile_ctx(), use_sg, (), |r| {
      self.gpu.record_lazy_rejected(r);
    });
    self.dispatch_typed_shared::<P::Abi>(pipe, &pair.abi.bgl, bind, params, grid.map(|v| v as u32));
  }

  /// Dispatches the first compiled candidate in `op` that accepts `params`.
  pub(super) fn run_op<I: Interface>(
    &mut self,
    op: &ActiveOp<I>,
    bind: &I::Bind<'_>,
    params: &I::Params,
  ) -> bool {
    let Some((selected, grid)) = op.pick(params) else { return false };
    let bytes = bytemuck::bytes_of(params);
    I::with_buffers(bind, |buffers| {
      self.run_with_bytes(&selected.pipeline, &op.abi.bgl, buffers, bytes, grid);
    });
    true
  }

  /// Lazily compiles and dispatches the first candidate in `op` that fits `facts` and accepts
  /// `params`, recording any compilation rejection once.
  pub(super) fn run_lazy_op<I: Interface>(
    &mut self,
    op: &LazyOp<I>,
    facts: &Facts,
    bind: &I::Bind<'_>,
    params: &I::Params,
  ) -> bool {
    let gpu = self.gpu;
    let Some((pipe, bgl, grid)) =
      op.pick(gpu.compile_ctx(), facts, params, |r| gpu.record_lazy_rejected(r))
    else {
      return false;
    };
    self.dispatch_typed_shared::<I>(pipe, bgl, bind, params, grid);
    true
  }

  /// Dispatches an already-compiled pipeline with a shared explicit bind-group layout.
  pub(super) fn dispatch_typed_shared<I: Interface>(
    &mut self,
    kernel: &Pipeline,
    bgl: &wgpu::BindGroupLayout,
    bind: &I::Bind<'_>,
    params: &I::Params,
    grid: [u32; 3],
  ) {
    let bytes = bytemuck::bytes_of(params);
    I::with_buffers(bind, |buffers| self.run_with_bytes(kernel, bgl, buffers, bytes, grid));
  }

  /// Dispatches a compiled probe pipeline with typed `bind`, shared layout, and zeroed `params`.
  pub(super) fn run_probe<I: Interface>(
    &mut self,
    kernel: &Pipeline,
    bgl: &wgpu::BindGroupLayout,
    bind: &I::Bind<'_>,
  ) {
    let params: I::Params = bytemuck::Zeroable::zeroed();
    self.dispatch_typed_shared::<I>(kernel, bgl, bind, &params, [1, 1, 1]);
  }

  /// Dispatches a custom compute pipeline with its explicit bind-group layout, reusing the
  /// pass's bind-group cache, pipeline deduplication, and active compute pass.
  ///
  /// `pipeline` must outlive this `Pass` (matching `last_pipeline`). `params` must have a
  /// byte length that is a multiple of 4 and at most 32 (`max_immediate_size`).
  pub(crate) fn dispatch_custom(
    &mut self,
    pipeline: &Pipeline,
    bgl: &wgpu::BindGroupLayout,
    buffers: &[&Buffer],
    params: &[u8],
    grid: [u32; 3],
  ) {
    if grid.contains(&0) {
      return;
    }
    debug_assert!(
      params.len().is_multiple_of(4) && params.len() <= 32,
      "dispatch_custom: immediate size {} must be a multiple of 4 and <= 32",
      params.len()
    );
    self.run_with_bytes(pipeline, bgl, buffers, params, grid);
  }

  pub(super) fn run_with_bytes(
    &mut self,
    kernel: &Pipeline,
    shared: &wgpu::BindGroupLayout,
    buffers: &[&Buffer],
    params: &[u8],
    size: [u32; 3],
  ) {
    let group = if let Some(bg) = self.groups.get(shared, buffers) {
      bg
    } else {
      let bg = Self::bind_group_with_layout(&self.gpu.device, shared, buffers);
      self.groups.insert(shared.clone(), buffers, bg)
    };
    let ptr = std::ptr::from_ref(kernel);
    let set_pipe = self.last_pipeline != Some(ptr);
    if set_pipe {
      self.last_pipeline = Some(ptr);
    }
    Self::dispatch(self.pass.as_mut().unwrap(), kernel, set_pipe, group, params, size);
  }

  fn bind_group_with_layout(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&Buffer],
  ) -> BindGroup {
    fn entry(i: usize, b: &Buffer) -> wgpu::BindGroupEntry<'_> {
      wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }
    }
    if buffers.len() <= 8 {
      let mut stack = [const { MaybeUninit::uninit() }; 8];
      for (slot, (i, b)) in stack.iter_mut().zip(buffers.iter().enumerate()) {
        slot.write(entry(i, b));
      }
      // SAFETY: `buffers.len() <= 8` and the loop initialized `stack[..buffers.len()]`.
      let entries = unsafe {
        std::slice::from_raw_parts(stack.as_ptr().cast::<wgpu::BindGroupEntry<'_>>(), buffers.len())
      };
      let desc = wgpu::BindGroupDescriptor { label: None, layout, entries };
      device.create_bind_group(&desc)
    } else {
      let entries: Vec<_> = buffers.iter().enumerate().map(|(i, b)| entry(i, b)).collect();
      let desc = wgpu::BindGroupDescriptor { label: None, layout, entries: &entries };
      device.create_bind_group(&desc)
    }
  }

  fn dispatch(
    pass: &mut wgpu::ComputePass<'_>,
    kernel: &Pipeline,
    set_pipe: bool,
    group: &BindGroup,
    params: &[u8],
    [x, y, z]: [u32; 3],
  ) {
    if set_pipe {
      pass.set_pipeline(kernel);
    }
    pass.set_bind_group(0, group, &[]);
    pass.set_immediates(0, params);
    pass.dispatch_workgroups(x, y, z);
  }

  /// LayerNorm (eps 1e-5) over `rows` rows of `cols` into `y`; with `rope` (a table, `yr`,
  /// head_dim) also the same with rotary embedding into `yr`. The table holds per position
  /// head_dim / 2 cosines followed by as many sines.
  pub fn layer_norm(
    &mut self,
    x: &Buffer,
    n: &Channels,
    y: &Buffer,
    rows: usize,
    cols: usize,
    rope: Option<(&Buffer, &Buffer, usize)>,
  ) {
    self.layer_norm_eps(x, n, y, (rows, cols), rope, 1e-5);
  }

  /// [`layer_norm`](Self::layer_norm) with an explicit epsilon (for example `1e-6`).
  pub fn layer_norm_eps(
    &mut self,
    x: &Buffer,
    n: &Channels,
    y: &Buffer,
    (rows, cols): (usize, usize),
    rope: Option<(&Buffer, &Buffer, usize)>,
    eps: f32,
  ) {
    let gpu = self.gpu;
    let (table, yr, head_dim) = rope.unwrap_or((x, &gpu.spare, 0));
    let bind = kernels::LayerNormBind {
      norm_x: x,
      norm_g: &n.w,
      norm_b: &n.b,
      norm_y: y,
      rope: table,
      norm_yr: yr,
    };
    let params = kernels::LayerNormParams {
      t: rows as u32,
      ch: cols as u32,
      head_dim: head_dim as u32,
      scale: eps,
    };
    let ops = &gpu.kernels.ops;
    if let Some(k) = &gpu.fast.layer_norm {
      let grid = LayerNormFastKernel::grid(&params);
      return self.dispatch_typed_shared::<kernels::LayerNorm>(
        k,
        &ops.layer_norm.abi.bgl,
        &bind,
        &params,
        grid,
      );
    }
    self.run_pair(&ops.layer_norm, gpu.fast.layer_norm_sg, &bind, &params);
  }

  /// LayerNorm of one row of `cols` from `x` into `y`: the decoder's, with subgroup sums on the
  /// fast tier.
  pub fn layer_norm_row(&mut self, x: &Buffer, n: &Channels, y: &Buffer, cols: usize) {
    if self.gpu.decoder().layer_norm_sg {
      let ops = &self.gpu.kernels.ops;
      let bind = kernels::LayerNormBind {
        norm_x: x,
        norm_g: &n.w,
        norm_b: &n.b,
        norm_y: y,
        rope: x,
        norm_yr: &self.gpu.spare,
      };
      let params = kernels::LayerNormParams { t: 1, ch: cols as u32, head_dim: 0, scale: 1e-5 };
      self.run_pair(&ops.layer_norm, true, &bind, &params);
    } else {
      self.layer_norm(x, n, y, 1, cols, None);
    }
  }

  /// Copies `args.cols` floats per row from `src` (stride `args.src_stride`) into `dst` (stride
  /// `args.dst_stride`, column offset `args.dst_off`) for `args.rows` rows.
  pub(crate) fn copy_cols(&mut self, src: &Buffer, dst: &Buffer, args: CopyColsArgs) {
    let CopyColsArgs { src_stride, dst_stride, dst_off, cols, rows } = args;
    if cols == 0 || rows == 0 {
      return;
    }
    let ops = &self.gpu.kernels.ops;
    self.run_op_slot(
      &ops.copy_cols,
      &kernels::CopyColsBind { cc_src: src, cc_dst: dst },
      &kernels::CopyColsParams {
        rows: rows as u32,
        cols: cols as u32,
        src_stride: src_stride as u32,
        dst_stride: dst_stride as u32,
        dst_off: dst_off as u32,
      },
    );
  }

  /// `c` = row `ids[i]` of the table `l` + `pos[offset..]` + the table's bias, `l.k` values. `ids`
  /// holds token ids as u32 bits, so a step can be recorded before its token is known.
  pub fn embed(
    &mut self,
    l: &Linear,
    pos: &Buffer,
    c: &Buffer,
    (ids, i): (&Buffer, usize),
    offset: usize,
  ) {
    self.embed_rows(l, pos, (c, 0), (ids, i), 1, offset);
  }

  /// `embed` of `rows` tokens `ids[i..]`, each plus the same `pos[offset..]`, into rows `row..` of
  /// `c`.
  pub fn embed_rows(
    &mut self,
    l: &Linear,
    pos: &Buffer,
    (c, row): (&Buffer, usize),
    (ids, i): (&Buffer, usize),
    rows: usize,
    offset: usize,
  ) {
    let params = GemmParams {
      m: i as u32,
      n: (row * l.k) as u32,
      k: l.k as u32,
      mode: 0,
      alpha: 0.0,
      dual: 0,
      offset: offset as u32,
      src_k: l.src_k as u32,
    };
    let bind = EmbedBind {
      a4: pos,
      norm_w4: &l.bias,
      c,
      w2: l.weight.buffer(),
      scales: l.weight.scales().unwrap_or(&l.bias),
      ids,
    };
    let dec = self.gpu.decoder();
    let k = dec
      .gemvs
      .embed
      .get(self.gpu.compile_ctx(), l.weight.kind())
      .unwrap_or_else(|e| panic!("embed failed: {e}"));
    self.dispatch_typed_shared::<Embed>(
      k,
      &dec.gemvs.embed.abi.bgl,
      &bind,
      &params,
      [l.k.div_ceil(256) as u32, rows as u32, 1],
    );
  }

  /// Packs `args.rows` rows of `x` from float `args.src[0]` on, `args.src[1]` floats apart, each K
  /// then V of `args.d` floats, into the F16 cache `y` of `args.cache[0]` positions at positions
  /// `args.cache[1]..`. The cache holds K transposed (pair i of position j at word i·cols + j),
  /// then V by position (word d/2·cols + j·d/2 + i).
  pub fn pack(&mut self, x: &Buffer, y: &Buffer, args: PackArgs) {
    self.pack_at(x, (y, 0), args);
  }

  /// Like [`pack`](Self::pack), writing to `y[kv_off..]` inside a contiguous multi-lane KV cache.
  pub(crate) fn pack_at(&mut self, x: &Buffer, (y, kv_off): (&Buffer, usize), args: PackArgs) {
    let PackArgs { src: [src, stride], rows, d, cache: [cols, col] } = args;
    let dec = &self.gpu.decoder().decode;
    self.run_op_slot(
      &dec.pack,
      &decode::DecodePackBind { pk_x: x, pk_y: y },
      &decode::DecodePackParams {
        rows: rows as u32,
        dim: d as u32,
        cols: cols as u32,
        col: col as u32,
        src: src as u32,
        stride: stride as u32,
        kv_off: kv_off as u32,
      },
    );
  }

  /// Columns for a conv1d with `[kernel, stride, pad]` over `x` `[t][ch]`, rows of `ch · kernel`
  /// padded with zeros to a multiple of 32.
  pub fn im2col(&mut self, x: &Buffer, col: &Buffer, t: usize, ch: usize, conv: [usize; 3]) {
    let [kernel, stride, pad] = conv;
    let ops = &self.gpu.kernels.ops;
    self.run_op_slot(
      &ops.im2col,
      &kernels::Im2colBind { col_x: x, col_y: col },
      &kernels::Im2colParams {
        t: t as u32,
        ch: ch as u32,
        kernel: kernel as u32,
        stride: stride as u32,
        pad: pad as u32,
      },
    );
  }

  /// Conformer conv module between the pointwise convs: GLU, depthwise conv (odd `args.kernel`,
  /// centred) + bias, `args.norm`, SiLU. `h` is `[t][2·ch]`, `y` is `[t][ch]`.
  pub fn conv_glu(
    &mut self,
    h: &Buffer,
    dw: &Channels,
    n: &Channels,
    y: &Buffer,
    args: ConvGluArgs,
  ) {
    let ConvGluArgs { kernel, norm, t, ch } = args;
    let gpu = self.gpu;
    let layer_norm = (norm == ConvNorm::LayerNorm) as u32;
    let bind = kernels::ConvGluBind {
      conv_h: h,
      conv_w: &dw.w,
      conv_b: &dw.b,
      conv_g: &n.w,
      conv_beta: &n.b,
      conv_y: y,
    };
    let params =
      kernels::ConvGluParams { t: t as u32, ch: ch as u32, kernel: kernel as u32, layer_norm };
    let ops = &gpu.kernels.ops;
    if let Some(cg) = &gpu.fast.conv_glu
      && cg.dispatch(self, &bind, &params)
    {
      return;
    }
    self.run_pair(
      &ops.conv_glu,
      norm == ConvNorm::LayerNorm && gpu.fast.conv_glu_ln_sg,
      &bind,
      &params,
    );
  }

  /// Depthwise 3×3 conv, stride 2, padding 1, + bias (weight `[9][ch]`) over the image
  /// `[t][f][ch]` into output rows t0..t0 + rows of `y` `[⌈t/2⌉][⌈f/2⌉][ch]`; `x` holds the
  /// image's rows from 2·t0 − 1 on. With `first` the image is ReLU(`first` + bias), or SiLU with
  /// its `true`, a 3×3 stride-2 conv from the one-channel image `x` `[t][f]` to ch channels that
  /// is never stored, and `y` gets `rows` rows of `[⌈f/4⌉][ch]`, the output rows from 2·t0 − 1 on,
  /// those from ⌈t/4⌉ on zero.
  pub fn depthwise(
    &mut self,
    x: &Buffer,
    first: Option<(&Channels, bool)>,
    dw: &Channels,
    y: &Buffer,
    args: DepthwiseArgs,
  ) {
    let DepthwiseArgs { image, t0, rows } = args;
    let ops = &self.gpu.kernels.ops;
    let [t, f, ch] = image.map(|v| v as u32);
    match first {
      None => self.run_op_slot(
        &ops.depthwise,
        &kernels::DepthwiseBind { x, w: &dw.w, b: &dw.b, y },
        &kernels::DepthwiseParams { t, f, ch, t0: t0 as u32, rows: rows as u32 },
      ),
      Some((c, silu)) => self.run_op_slot(
        &ops.first_depthwise,
        &kernels::FirstDepthwiseBind { x, w: &dw.w, b: &dw.b, y, w0: &c.w, b0: &c.b },
        &kernels::FirstDepthwiseParams {
          t,
          f,
          ch,
          t0: t0 as u32,
          rows: rows as u32,
          silu: silu as u32,
        },
      ),
    }
  }

  /// Rotary embedding in place over `rows` rows `[q | k | v]` of `heads` heads of `hd`, at
  /// positions `pos..`: in q's and k's heads, for 2i < `rot`, the pairs (2i, 2i + 1) rotate, or
  /// with `neox` the pairs (i, i + `rot` / 2). The table holds per position `rot` / 2 cosines, then
  /// as many sines.
  pub fn rope(
    &mut self,
    table: &Buffer,
    qkv: &Buffer,
    rows: usize,
    pos: usize,
    shape: [usize; 3],
    neox: bool,
  ) {
    let [heads, hd, rot] = shape;
    let ops = &self.gpu.kernels.ops;
    self.run_op_slot(
      &ops.rotary,
      &kernels::RotaryBind { rp_table: table, rp_x: qkv },
      &kernels::RotaryParams {
        rows: rows as u32,
        ch: (3 * heads * hd) as u32,
        head_dim: hd as u32,
        rot: rot as u32,
        neox: neox as u32,
        heads: (2 * heads) as u32,
        pos: pos as u32,
      },
    );
  }

  /// GroupNorm with one group, in place over `x` `[t][ch]`: normalized over all its values, then
  /// times `n.w` and plus `n.b` per channel.
  pub fn group_norm(&mut self, x: &Buffer, n: &Channels, t: usize, ch: usize, eps: f32) {
    let ops = &self.gpu.kernels.ops;
    self.run_op_slot(
      &ops.group_norm,
      &kernels::GroupNormBind { gn_x: x, gn_w: &n.w, gn_b: &n.b },
      &kernels::GroupNormParams { t: t as u32, ch: ch as u32, eps },
    );
  }

  /// SwiGLU in place over one row `h` `[x | gate]` of 2·`ch`: `h[..ch]` = SiLU(gate) · x.
  pub fn swiglu(&mut self, h: &Buffer, ch: usize) {
    let ops = &self.gpu.kernels.ops;
    self.run_op_slot(
      &ops.swiglu,
      &kernels::SwigluBind { sw_h: h },
      &kernels::SwigluParams { ch: ch as u32 },
    );
  }

  /// ReLU in place over `x[..n]`.
  pub fn relu(&mut self, x: &Buffer, n: usize) {
    let ops = &self.gpu.kernels.ops;
    self.run_op_slot(
      &ops.relu,
      &kernels::ReluBind { rl_x: x },
      &kernels::ReluParams { n: n as u32 },
    );
  }

  /// The index of the largest of `x[..n]` (the lowest on a tie), as the bits of `out[i]`.
  pub fn argmax(&mut self, x: &Buffer, (out, i): (&Buffer, usize), n: usize) {
    self.argmax_at(x, 0, (out, i), n);
  }

  /// [`argmax`](Self::argmax) of `x[offset..offset + n]`, a batch's lane of logits.
  pub fn argmax_at(&mut self, x: &Buffer, offset: usize, (out, i): (&Buffer, usize), n: usize) {
    let ops = &self.gpu.kernels.ops;
    if n > 4096 {
      let part = &self.gpu.argmax_part;
      self.run_op_slot(
        &ops.argmax_part,
        &kernels::ArgmaxBind { am_x: x, am_out: part },
        &kernels::ArgmaxParams { t: n as u32, out_idx: 0, offset: offset as u32 },
      );
      self.run_op_slot(
        &ops.argmax_merge,
        &kernels::ArgmaxMergeBind { amm_part: part, am_out: out },
        &kernels::ArgmaxMergeParams { out_idx: i as u32 },
      );
    } else {
      self.run_op_slot(
        &ops.argmax,
        &kernels::ArgmaxBind { am_x: x, am_out: out },
        &kernels::ArgmaxParams { t: n as u32, out_idx: i as u32, offset: offset as u32 },
      );
    }
  }

  /// `x` `[t][f][ch]` to `y` `[t][ch · f]` from row `row` on, channel-major.
  pub fn flatten(&mut self, x: &Buffer, (y, row): (&Buffer, usize), t: usize, f: usize, ch: usize) {
    let ops = &self.gpu.kernels.ops;
    self.run_op_slot(
      &ops.flatten,
      &kernels::FlattenBind { fl_x: x, fl_y: y },
      &kernels::FlattenParams { t: t as u32, f: f as u32, ch: ch as u32, t0: row as u32 },
    );
  }

  /// Batched row-wise argmax over `x[row * stride .. row * stride + n]` for `rows` rows, writing
  /// each row's lowest-index maximum as `u32` bits into `out[row]`, in a single dispatch.
  pub(crate) fn argmax_rows(
    &mut self,
    x: &Buffer,
    stride: usize,
    out: &Buffer,
    rows: usize,
    n: usize,
  ) {
    if rows == 0 || n == 0 {
      return;
    }
    let ops = &self.gpu.kernels.ops;
    self.run_op_slot_grid(
      &ops.argmax_rows,
      &kernels::ArgmaxRowsBind { am_x: x, am_out: out },
      &kernels::ArgmaxRowsParams { t: n as u32, stride: stride as u32 },
      [rows, 1, 1],
    );
  }

  /// Diagonal FDDT in place over `x` `[t][ch]`, using `w` `[4][ch]`, `b` `[4][ch]`, and
  /// `mask` `[4][t]` (`[silence, target, non-target, overlap]`).
  #[cfg(any(test, feature = "cli"))]
  pub(crate) fn fddt(
    &mut self,
    x: &Buffer,
    w: &Buffer,
    b: &Buffer,
    mask: &Buffer,
    t: usize,
    ch: usize,
  ) {
    if t == 0 || ch == 0 {
      return;
    }
    let ops_test = self.gpu.kernels.ops_test(&self.gpu.device);
    let params = ops_test::FddtParams { t: t as u32, ch: ch as u32 };
    if ch.is_multiple_of(4) {
      self.run_op_slot(
        &ops_test.fddt4,
        &ops_test::Fddt4Bind { fddt_x4: x, fddt_w4: w, fddt_b4: b, fddt_m: mask },
        &params,
      );
    } else {
      self.run_op_slot(
        &ops_test.fddt,
        &ops_test::FddtBind { fddt_x: x, fddt_w: w, fddt_b: b, fddt_m: mask },
        &params,
      );
    }
  }

  /// Elementwise `dst[i] += src[i]` over `[t][ch]` rows.
  #[cfg(any(test, feature = "cli"))]
  pub(crate) fn add_inplace(&mut self, dst: &Buffer, src: &Buffer, t: usize, ch: usize) {
    if t == 0 || ch == 0 {
      return;
    }
    let ops_test = self.gpu.kernels.ops_test(&self.gpu.device);
    self.run_op_slot(
      &ops_test.add_inplace,
      &ops_test::AddInplaceBind { add_dst: dst, add_src: src },
      &ops_test::FddtParams { t: t as u32, ch: ch as u32 },
    );
  }

  /// Causal 3×3 stride-2 Conv2D (left pad 2, right pad 1) over `[in_t][in_f][ch]` (or
  /// `[in_t][in_f]` when `is_conv0`), writing `[out_t][out_f][ch]`.
  #[cfg(any(test, feature = "cli"))]
  pub(crate) fn causal_conv2d(
    &mut self,
    x: &Buffer,
    dw: &Channels,
    y: &Buffer,
    [in_t, in_f, ch]: [usize; 3],
    is_conv0: bool,
    relu: bool,
  ) {
    let (out_t, out_f) = (in_t / 2 + 1, in_f / 2 + 1);
    if out_t == 0 || out_f == 0 || ch == 0 {
      return;
    }
    let ops_test = self.gpu.kernels.ops_test(&self.gpu.device);
    self.run_op_slot(
      &ops_test.causal_conv2d,
      &ops_test::CausalConv2dBind { cc2_x: x, cc2_w: &dw.w, cc2_b: &dw.b, cc2_y: y },
      &ops_test::CausalConv2dParams {
        t: in_t as u32,
        ch: ch as u32,
        head_dim: in_f as u32,
        kernel: is_conv0 as u32,
        layer_norm: relu as u32,
        stride: out_t as u32,
        pad: out_f as u32,
      },
    );
  }

  /// Scales each row of `x` `[t][ch]` by `mask[t]` into `y`.
  #[cfg(any(test, feature = "cli"))]
  pub(crate) fn scale_rows(&mut self, x: &Buffer, mask: &Buffer, y: &Buffer, t: usize, ch: usize) {
    if t == 0 || ch == 0 {
      return;
    }
    let ops_test = self.gpu.kernels.ops_test(&self.gpu.device);
    self.run_op_slot(
      &ops_test.scale_rows,
      &ops_test::ScaleRowsBind { sr_x: x, sr_m: mask, sr_y: y },
      &ops_test::FddtParams { t: t as u32, ch: ch as u32 },
    );
  }

  /// Streaming causal Conformer conv module (GLU -> causal depthwise 1D conv with prior cache ->
  /// LayerNorm -> SiLU), writing the trailing `kernel - 1` GLU frames into `cache_out`.
  #[cfg(any(test, feature = "cli"))]
  pub(crate) fn causal_conv_glu(
    &mut self,
    h: &Buffer,
    [cache_in, cache_out]: [&Buffer; 2],
    dw: &Buffer,
    norm: &Channels,
    y: &Buffer,
    [t, ch, kernel]: [usize; 3],
  ) {
    if t == 0 || ch == 0 {
      return;
    }
    let params = ops_test::CausalConvGluParams {
      t: t as u32,
      ch: ch as u32,
      scale: 1e-5,
      kernel: kernel as u32,
    };
    let ops_test = self.gpu.kernels.ops_test(&self.gpu.device);
    self.run_op_slot(
      &ops_test.causal_conv_glu_p1,
      &ops_test::CausalConvGluP1Bind {
        ccg_h: h,
        ccg_cache: cache_in,
        ccg_w: dw,
        ccg_y_p1: y,
        ccg_cache_out_p1: cache_out,
      },
      &params,
    );
    self.run_op_slot(
      &ops_test.causal_conv_glu_p2,
      &ops_test::CausalConvGluP2Bind { ccg_y_p2: y, ccg_g_p2: &norm.w, ccg_beta_p2: &norm.b },
      &params,
    );
  }

  /// Streaming Transformer-XL relative-position attention over `[cache | new]` keys/values.
  #[cfg(any(test, feature = "cli"))]
  pub(crate) fn rel_attn_stream(
    &mut self,
    qkv: &Buffer,
    k_cache: &Buffer,
    v_cache: &Buffer,
    pos: &Buffer,
    out: &Buffer,
    [t_q, t_cache, valid_cache, heads, head_dim]: [usize; 5],
  ) {
    if t_q == 0 || heads == 0 || head_dim == 0 {
      return;
    }
    let ch = heads * head_dim;
    let params = ops_test::RelAttnStreamParams {
      t: t_q as u32,
      ch: ch as u32,
      head_dim: head_dim as u32,
      scale: (head_dim as f32).sqrt().recip(),
      stride: t_cache as u32,
      pad: valid_cache as u32,
    };
    if head_dim == 128
      && let Some((abi, k)) = &self.gpu.fast.rel_attn_stream
    {
      let bind = ops_test::RelAttnStreamSgBind {
        ra_qkv: qkv,
        ra_kc: k_cache,
        ra_vc: v_cache,
        ra_pos: pos,
        ra_o: out,
      };
      let grid = ops_test::RelAttnStreamSgKernel::grid(&params);
      self.dispatch_typed_shared::<ops_test::RelAttnStreamSg>(k, &abi.bgl, &bind, &params, grid);
      return;
    }
    let ops_test = self.gpu.kernels.ops_test(&self.gpu.device);
    self.run_op_slot(
      &ops_test.rel_attn_stream,
      &ops_test::RelAttnStreamBind {
        ra_qkv: qkv,
        ra_kc: k_cache,
        ra_vc: v_cache,
        ra_pos: pos,
        ra_o: out,
      },
      &params,
    );
  }

  /// Shifts `k_cache`/`v_cache` `[t_cache][ch]` left by `min(t_q, t_cache)` and appends K/V from
  /// `qkv` `[t_q][4*ch]` into distinct output buffers `k_out`/`v_out`.
  #[cfg(any(test, feature = "cli"))]
  pub(crate) fn shift_kv_cache(
    &mut self,
    qkv: &Buffer,
    k_cache: &Buffer,
    v_cache: &Buffer,
    k_out: &Buffer,
    v_out: &Buffer,
    [t_q, t_cache, ch]: [usize; 3],
  ) {
    if t_cache == 0 || ch == 0 {
      return;
    }
    let ops_test = self.gpu.kernels.ops_test(&self.gpu.device);
    self.run_op_slot(
      &ops_test.shift_kv_cache,
      &ops_test::ShiftKvCacheBind {
        sk_qkv: qkv,
        sk_kc: k_cache,
        sk_vc: v_cache,
        sk_ko: k_out,
        sk_vo: v_out,
      },
      &ops_test::ShiftKvCacheParams { t: t_q as u32, ch: ch as u32, stride: t_cache as u32 },
    );
  }
}
