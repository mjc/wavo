// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::super::{
  ATTEND_KEYS, Buffer, Gpu, Pipeline, Q35_ARGMAX_PARTS, attend_len, module, pipeline, shader,
};
use super::Pass;

/// `qwen35.wgsl`.
pub(in crate::gpu) struct Qwen35 {
  pub(super) conv_silu: Pipeline,
  pub(super) gdn_prep: Pipeline,
  pub(super) gdn_recur: Pipeline,
  pub(super) norm_gated: Pipeline,
  pub(super) attn_prep: Pipeline,
  pub(super) attend_gated: Pipeline,
  pub(super) combine_gated: Pipeline,
  pub(super) copy_u32: Pipeline,
  pub(super) conv_silu_b: Pipeline,
  pub(super) gdn_recur_b: Pipeline,
  pub(super) attn_prep_b: Pipeline,
  pub(super) attend_gated_b: Pipeline,
  pub(super) combine_gated_b: Pipeline,
  pub(super) argmax_b_part: Pipeline,
  pub(super) argmax_b_merge: Pipeline,
  pub(super) inc_pos: Pipeline,
}

impl Qwen35 {
  pub(super) fn compile(gpu: &Gpu) -> Self {
    let m = module(&gpu.device, &shader::qwen35_source(gpu.reduction(32)));
    let k = |entry: &str| pipeline(&gpu.device, &m, entry, &[]);
    Qwen35 {
      conv_silu: k("conv_silu"),
      gdn_prep: k("gdn_prep"),
      gdn_recur: k("gdn_recur"),
      norm_gated: k("norm_gated"),
      attn_prep: k("attn_prep"),
      attend_gated: k("attend_gated"),
      combine_gated: k("combine_gated"),
      copy_u32: k("copy_u32"),
      conv_silu_b: k("conv_silu_b"),
      gdn_recur_b: k("gdn_recur_b"),
      attn_prep_b: k("attn_prep_b"),
      attend_gated_b: k("attend_gated_b"),
      combine_gated_b: k("combine_gated_b"),
      argmax_b_part: k("argmax_b_part"),
      argmax_b_merge: k("argmax_b_merge"),
      inc_pos: k("inc_pos"),
    }
  }

  fn get(gpu: &Gpu) -> &Self {
    gpu.kernels.qwen35.get_or_init(|| Self::compile(gpu))
  }
}

/// Parameters for [`Pass::q35_conv_silu`], [`Pass::q35_conv_silu_at`], and
/// [`Pass::q35_conv_silu_b`].
#[derive(Clone, Copy)]
pub(crate) struct Q35ConvArgs {
  /// Row count (or batch lane count for [`Pass::q35_conv_silu_b`]).
  pub rows: usize,
  pub conv_dim: usize,
  pub conv_k: usize,
  pub in_stride: usize,
}

/// Slice offset and reset flag for [`Pass::q35_conv_silu_at`].
#[derive(Clone, Copy)]
pub(crate) struct Q35ConvAt {
  pub start_row: usize,
  pub state_off: usize,
  pub reset: bool,
}

/// Parameters for [`Pass::q35_gdn_recur_at`] and [`Pass::q35_gdn_recur_b`].
#[derive(Clone, Copy)]
pub(crate) struct Q35GdnArgs {
  /// Row count (or batch lane count for [`Pass::q35_gdn_recur_b`]).
  pub rows: usize,
  /// `[conv_dim, num_k_heads, head_dim, num_v_heads, ba_stride, ba_off]`.
  pub dims: [usize; 6],
}

/// Slice offset and reset flag for [`Pass::q35_gdn_recur_at`].
#[derive(Clone, Copy)]
pub(crate) struct Q35GdnAt {
  pub start_row: usize,
  pub lane: usize,
  pub reset: bool,
}

/// Parameters for [`Pass::q35_attn_prep`], [`Pass::q35_attn_prep_at`], and
/// [`Pass::q35_attn_prep_b`].
#[derive(Clone, Copy)]
pub(crate) struct Q35AttnPrepArgs {
  /// Row count (or batch lane count for [`Pass::q35_attn_prep_b`]).
  pub rows: usize,
  /// `[heads, kv_heads, head_dim, rope_dim, cols, stride]`.
  pub dims: [usize; 6],
  pub eps: f32,
}

/// Position and batch slice for [`Pass::q35_attn_prep_at`].
#[derive(Clone, Copy)]
pub(crate) struct Q35AttnPrepAt {
  pub pos: usize,
  pub start_row: usize,
  pub lane: usize,
}

/// Parameters for [`Pass::q35_attend_gated`], [`Pass::q35_attend_gated_at`], and
/// [`Pass::q35_attend_gated_b`].
#[derive(Clone, Copy)]
pub(crate) struct Q35AttendArgs {
  /// `[n, cols, stride]` (or `[max_n, cols, stride]` for [`Pass::q35_attend_gated_b`]).
  pub cache: [usize; 3],
  /// `[heads, head_dim, group]`.
  pub heads: [usize; 3],
  /// Row count (or batch lane count for [`Pass::q35_attend_gated_b`]).
  pub rows: usize,
}

/// Packed row range start and KV cache lane for [`Pass::q35_attend_gated_at`].
#[derive(Clone, Copy)]
pub(crate) struct Q35LaneSlice {
  pub start_row: usize,
  pub lane: usize,
}

/// Active-lane bitmasks for batched Qwen3.5 recurrent kernels.
#[derive(Clone, Copy)]
pub(crate) struct Q35LaneMask {
  pub active_mask: u32,
  pub lane_map: u32,
}

/// Per-lane position buffer and active-lane bitmasks for batched Qwen3.5 attention kernels.
#[derive(Clone, Copy)]
pub(crate) struct Q35BatchLanes<'a> {
  pub pos_buf: &'a Buffer,
  pub active_mask: u32,
  pub lane_map: u32,
}

/// Parameters for [`Pass::q35_argmax_b`].
#[derive(Clone, Copy)]
pub(crate) struct Q35ArgmaxArgs {
  pub batch: usize,
  pub n: usize,
  pub stride: usize,
  pub out_off: usize,
  pub active_mask: u32,
}

impl Pass<'_> {
  /// Causal depthwise conv1d + SiLU over the first `args.conv_dim` channels of `input`
  /// (`[rows][in_stride]`), updating `state` (`[conv_dim][conv_k - 1]`) and writing `out`
  /// (`[rows][conv_dim]`).
  pub(crate) fn q35_conv_silu(
    &mut self,
    input: &Buffer,
    weight: &Buffer,
    state: &Buffer,
    out: &Buffer,
    args: Q35ConvArgs,
  ) {
    self.q35_conv_silu_at(
      input,
      weight,
      state,
      out,
      args,
      Q35ConvAt { start_row: 0, state_off: 0, reset: false },
    );
  }

  /// Like [`q35_conv_silu`](Self::q35_conv_silu) starting at packed row `at.start_row` and flat
  /// `state[at.state_off..]`, optionally resetting the initial state to zeros in registers.
  pub(crate) fn q35_conv_silu_at(
    &mut self,
    input: &Buffer,
    weight: &Buffer,
    state: &Buffer,
    out: &Buffer,
    args: Q35ConvArgs,
    at: Q35ConvAt,
  ) {
    let params = [
      args.rows as u32,
      args.conv_dim as u32,
      args.conv_k as u32,
      args.in_stride as u32,
      at.start_row as u32,
      at.state_off as u32,
      at.reset as u32,
      0,
    ];
    self.run(
      &Qwen35::get(self.gpu).conv_silu,
      &[input, weight, state, out],
      &params,
      [args.conv_dim.div_ceil(256), 1, 1],
    );
  }

  /// L2-normalizes Q and K heads in `qkv` and computes `g` and `beta` in place in `ba` at column
  /// offset `0`.
  #[cfg(test)]
  pub(crate) fn q35_gdn_prep(
    &mut self,
    qkv: &Buffer,
    ba: &Buffer,
    dt_a: &Buffer,
    rows: usize,
    [conv_dim, num_k_heads, head_k_dim, num_v_heads, ba_stride]: [usize; 5],
    eps: f32,
  ) {
    self.q35_gdn_prep_at(
      qkv,
      ba,
      dt_a,
      rows,
      [conv_dim, num_k_heads, head_k_dim, num_v_heads, ba_stride, 0],
      eps,
    );
  }

  /// Like [`q35_gdn_prep`](Self::q35_gdn_prep) reading/writing `alpha` and `beta` at column
  /// offset `ba_off` inside `ba` (for example stacked at the tail of `qkvz`).
  pub(crate) fn q35_gdn_prep_at(
    &mut self,
    qkv: &Buffer,
    ba: &Buffer,
    dt_a: &Buffer,
    rows: usize,
    [conv_dim, num_k_heads, head_k_dim, num_v_heads, ba_stride, ba_off]: [usize; 6],
    eps: f32,
  ) {
    let params = [
      conv_dim as u32,
      num_k_heads as u32,
      head_k_dim as u32,
      num_v_heads as u32,
      ba_stride as u32,
      eps.to_bits(),
      ba_off as u32,
      0,
    ];
    self.run(
      &Qwen35::get(self.gpu).gdn_prep,
      &[qkv, ba, dt_a],
      &params,
      [2 * num_k_heads + 1, rows, 1],
    );
  }

  /// Gated DeltaNet recurrence over `rows` tokens, updating `state` (`[H_v][S_v][S_k]`) and
  /// writing `out` (`[rows][H_v * S_v]`).
  #[cfg(test)]
  pub(crate) fn q35_gdn_recur(
    &mut self,
    qkv: &Buffer,
    ba: &Buffer,
    state: &Buffer,
    out: &Buffer,
    rows: usize,
    [conv_dim, num_k_heads, head_dim, num_v_heads, ba_stride]: [usize; 5],
  ) {
    self.q35_gdn_recur_at(
      qkv,
      ba,
      state,
      out,
      Q35GdnArgs { rows, dims: [conv_dim, num_k_heads, head_dim, num_v_heads, ba_stride, 0] },
      Q35GdnAt { start_row: 0, lane: 0, reset: false },
    );
  }

  /// Like [`q35_gdn_recur`](Self::q35_gdn_recur) over packed rows
  /// `at.start_row..at.start_row + args.rows` into flat batch `state` slot `at.lane`, reading
  /// `g`/`beta` at `ba_off` and optionally resetting initial state to zeros.
  pub(crate) fn q35_gdn_recur_at(
    &mut self,
    qkv: &Buffer,
    ba: &Buffer,
    state: &Buffer,
    out: &Buffer,
    args: Q35GdnArgs,
    at: Q35GdnAt,
  ) {
    let [conv_dim, num_k_heads, head_dim, num_v_heads, ba_stride, ba_off] = args.dims;
    let scale = (1.0 / (head_dim as f32).sqrt()).to_bits();
    let params = [
      (args.rows as u32 & 0x7fffffff) | if at.reset { 1 << 31 } else { 0 },
      conv_dim as u32,
      num_k_heads as u32,
      head_dim as u32,
      (num_v_heads as u32) | ((at.lane as u32) << 16),
      (ba_stride as u32) | ((ba_off as u32) << 16),
      scale,
      at.start_row as u32,
    ];
    self.run(
      &Qwen35::get(self.gpu).gdn_recur,
      &[qkv, ba, state, out],
      &params,
      [head_dim, num_v_heads, 1],
    );
  }

  /// Per-head gated RMSNorm in place on `x` (`[rows][num_v_heads * head_v_dim]`) using `z` from
  /// `qkvz` at offset `conv_dim` and `weight` (`[head_v_dim]`).
  pub(crate) fn q35_norm_gated(
    &mut self,
    x: &Buffer,
    qkvz: &Buffer,
    weight: &Buffer,
    rows: usize,
    [num_v_heads, head_v_dim, qkvz_stride, conv_dim]: [usize; 4],
    eps: f32,
  ) {
    let params = [
      num_v_heads as u32,
      head_v_dim as u32,
      qkvz_stride as u32,
      conv_dim as u32,
      eps.to_bits(),
      0,
      0,
      0,
    ];
    self.run(
      &Qwen35::get(self.gpu).norm_gated,
      &[x, qkvz, weight],
      &params,
      [num_v_heads, rows, 1],
    );
  }

  /// Full-attention Q/K RMSNorm + partial NeoX RoPE + F16 KV cache pack over `args.rows` rows.
  pub(crate) fn q35_attn_prep(
    &mut self,
    qkv: &Buffer,
    head_norms: &Buffer,
    rope: &Buffer,
    cache: &Buffer,
    pos: usize,
    args: Q35AttnPrepArgs,
  ) {
    self.q35_attn_prep_at(
      qkv,
      head_norms,
      rope,
      cache,
      Q35AttnPrepAt { pos, start_row: 0, lane: 0 },
      args,
    );
  }

  /// Like [`q35_attn_prep`](Self::q35_attn_prep) over packed rows
  /// `at.start_row..at.start_row + args.rows` writing into flat batch KV `cache` slot `at.lane`.
  pub(crate) fn q35_attn_prep_at(
    &mut self,
    qkv: &Buffer,
    head_norms: &Buffer,
    rope: &Buffer,
    cache: &Buffer,
    at: Q35AttnPrepAt,
    args: Q35AttnPrepArgs,
  ) {
    let [heads, kv_heads, hd, rope_dim, cols, stride] = args.dims;
    let params = [
      (heads as u32) | ((kv_heads as u32) << 16),
      at.start_row as u32,
      (hd as u32) | ((rope_dim as u32) << 16),
      at.lane as u32,
      args.eps.to_bits(),
      cols as u32,
      at.pos as u32,
      stride as u32,
    ];
    self.run(
      &Qwen35::get(self.gpu).attn_prep,
      &[qkv, head_norms, rope, cache],
      &params,
      [heads + 2 * kv_heads, args.rows, 1],
    );
  }

  /// Causal GQA attention for `hd <= 256` with fused `* sigmoid(gate)` into `o`.
  pub(crate) fn q35_attend_gated(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    (part, len): (&Buffer, usize),
    o: &Buffer,
    args: Q35AttendArgs,
  ) {
    self.q35_attend_gated_at(q, kv, (part, len), o, args, Q35LaneSlice { start_row: 0, lane: 0 });
  }

  /// Like [`q35_attend_gated`](Self::q35_attend_gated) over packed rows
  /// `at.start_row..at.start_row + args.rows` reading flat batch KV `kv` slot `at.lane`.
  pub(crate) fn q35_attend_gated_at(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    (part, len): (&Buffer, usize),
    o: &Buffer,
    args: Q35AttendArgs,
    at: Q35LaneSlice,
  ) {
    let [n, cols, stride] = args.cache;
    let [heads, hd, group] = args.heads;
    let rows = args.rows;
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
        (at.start_row + first) as u32,
        stride as u32,
        at.lane as u32,
      ];
      let k = Qwen35::get(self.gpu);
      self.run(&k.attend_gated, &[q, kv, part, o], &params, [keys.div_ceil(ATTEND_KEYS), heads, r]);
      if keys > ATTEND_KEYS {
        self.run(&k.combine_gated, &[part, q, o], &params, [heads, r, 1]);
      }
    }
  }

  /// Copies `count` 32-bit elements from `src[src_off..]` to `dst[dst_off..]`.
  pub(crate) fn q35_copy_u32(
    &mut self,
    src: &Buffer,
    src_off: usize,
    dst: &Buffer,
    dst_off: usize,
    count: usize,
  ) {
    if count == 0 {
      return;
    }
    let params = [count as u32, src_off as u32, dst_off as u32, 0, 0, 0, 0, 0];
    let groups = count.div_ceil(256);
    self.run(
      &Qwen35::get(self.gpu).copy_u32,
      &[src, dst],
      &params,
      [groups.min(65535), groups.div_ceil(65535), 1],
    );
  }

  /// Batched single-row causal depthwise conv1d + SiLU over `args.rows` lanes, mapping compact
  /// row `lane` to the `lane`-th set bit of `mask.lane_map`.
  pub(crate) fn q35_conv_silu_b(
    &mut self,
    input: &Buffer,
    weight: &Buffer,
    state: &Buffer,
    out: &Buffer,
    args: Q35ConvArgs,
    mask: Q35LaneMask,
  ) {
    let params = [
      args.conv_dim as u32,
      args.conv_k as u32,
      args.in_stride as u32,
      mask.active_mask,
      mask.lane_map,
      0,
      0,
      0,
    ];
    self.run(
      &Qwen35::get(self.gpu).conv_silu_b,
      &[input, weight, state, out],
      &params,
      [args.conv_dim.div_ceil(256), args.rows, 1],
    );
  }

  /// Batched single-row Gated DeltaNet recurrence over `args.rows` lanes, reading `g`/`beta` at
  /// `ba_off`, mapping compact row `lane` to the `lane`-th set bit of `mask.lane_map`.
  pub(crate) fn q35_gdn_recur_b(
    &mut self,
    qkv: &Buffer,
    ba: &Buffer,
    state: &Buffer,
    out: &Buffer,
    args: Q35GdnArgs,
    mask: Q35LaneMask,
  ) {
    let [conv_dim, num_k_heads, head_dim, num_v_heads, ba_stride, ba_off] = args.dims;
    let scale = (1.0 / (head_dim as f32).sqrt()).to_bits();
    let params = [
      conv_dim as u32,
      num_k_heads as u32,
      head_dim as u32,
      num_v_heads as u32,
      (ba_stride as u32) | ((ba_off as u32) << 16),
      scale,
      mask.active_mask,
      mask.lane_map,
    ];
    self.run(
      &Qwen35::get(self.gpu).gdn_recur_b,
      &[qkv, ba, state, out],
      &params,
      [head_dim, num_v_heads, args.rows],
    );
  }

  /// Batched single-row full-attention Q/K RMSNorm + partial NeoX RoPE + F16 KV pack, mapping
  /// compact row `lane` to the `lane`-th set bit of `lanes.lane_map`.
  pub(crate) fn q35_attn_prep_b(
    &mut self,
    qkv: &Buffer,
    head_norms: &Buffer,
    rope: &Buffer,
    cache: &Buffer,
    lanes: Q35BatchLanes<'_>,
    args: Q35AttnPrepArgs,
  ) {
    let [heads, kv_heads, hd, rope_dim, cols, stride] = args.dims;
    let params = [
      (heads as u32) | ((kv_heads as u32) << 16),
      lanes.lane_map,
      (hd as u32) | ((rope_dim as u32) << 16),
      0,
      args.eps.to_bits(),
      cols as u32,
      stride as u32,
      lanes.active_mask,
    ];
    self.run(
      &Qwen35::get(self.gpu).attn_prep_b,
      &[qkv, head_norms, rope, cache, lanes.pos_buf],
      &params,
      [heads + 2 * kv_heads, args.rows, 1],
    );
  }

  /// Batched causal GQA attention for `hd <= 256` with fused `* sigmoid(gate)` into `o`, mapping
  /// compact row `lane` to the `lane`-th set bit of `lanes.lane_map`.
  pub(crate) fn q35_attend_gated_b(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    part: &Buffer,
    o: &Buffer,
    lanes: Q35BatchLanes<'_>,
    args: Q35AttendArgs,
  ) {
    let [max_n, cols, stride] = args.cache;
    let [heads, hd, group] = args.heads;
    let scale = (1.0 / (hd as f32).sqrt()).to_bits();
    let params = [
      max_n as u32,
      hd as u32,
      scale,
      cols as u32,
      group as u32,
      stride as u32,
      lanes.active_mask,
      lanes.lane_map,
    ];
    let k = Qwen35::get(self.gpu);
    self.run(
      &k.attend_gated_b,
      &[q, kv, part, o, lanes.pos_buf],
      &params,
      [max_n.div_ceil(ATTEND_KEYS), heads, args.rows],
    );
    if max_n > ATTEND_KEYS {
      assert!(max_n <= ATTEND_KEYS * 256, "q35 combine_gated_b supports at most 256 parts");
      self.run(&k.combine_gated_b, &[part, q, o], &params, [heads, args.rows, 1]);
    }
  }

  /// Per-lane argmax over `x[lane * args.stride .. lane * args.stride + args.n]` into
  /// `out[args.out_off + lane]`.
  pub(crate) fn q35_argmax_b(
    &mut self,
    x: &Buffer,
    scratch: &Buffer,
    out: &Buffer,
    args: Q35ArgmaxArgs,
  ) {
    let parts = Q35_ARGMAX_PARTS;
    let k = Qwen35::get(self.gpu);
    let p_part = [args.n as u32, args.stride as u32, args.active_mask, parts as u32, 0, 0, 0, 0];
    self.run(&k.argmax_b_part, &[x, scratch], &p_part, [parts, args.batch, 1]);
    let p_merge = [args.out_off as u32, args.active_mask, parts as u32, 0, 0, 0, 0, 0];
    self.run(&k.argmax_b_merge, &[scratch, out], &p_merge, [args.batch, 1, 1]);
  }

  /// Increments `pos_buf[lane]` by 1 for every active lane (`active_mask` bit `lane`).
  pub(crate) fn q35_inc_pos(&mut self, pos_buf: &Buffer, batch: usize, active_mask: u32) {
    let params = [batch as u32, active_mask, 0, 0, 0, 0, 0, 0];
    self.run(&Qwen35::get(self.gpu).inc_pos, &[pos_buf], &params, [1, 1, 1]);
  }
}
