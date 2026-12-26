// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::super::{ATTEND_KEYS, Buffer, attend_len, kernels};
use super::Pass;
use crate::gpu::kernels::{Shape, attention, decode};

/// What multi-head attention reads besides `qk`.
pub(crate) enum AttentionInput<'a> {
  /// A separate value projection `v` `[t][heads · head_dim]`; `qk` is `[t][q | k]`.
  Split(&'a Buffer),
  /// `qk` `[t][q | k | v]`: its third part is the value.
  Packed,
  /// Relative positions `pos` `[pos_rows(t)][heads · head_dim]`; `qk` is
  /// `[t][q + u | k | v | q + v]`.
  Relative(&'a Buffer),
}

/// Cache and head shape shared by [`Pass::attend`], [`Pass::attend_rows`],
/// [`Pass::attend_rows_at`], and `Pass::attend_lane`.
#[derive(Clone, Copy)]
pub(crate) struct AttendArgs {
  /// `[n, cols]`: active keys and cache capacity in positions.
  pub cache: [usize; 2],
  /// `[heads, head_dim, group]`: query heads, head dimension, and query heads per K/V head.
  pub heads: [usize; 3],
}

/// Sequence length and head shape for [`Pass::attention`].
#[derive(Clone, Copy)]
pub(crate) struct AttentionArgs {
  pub t: usize,
  pub heads: usize,
  pub head_dim: usize,
}

impl Pass<'_> {
  /// Attention of one query per head, `q` `[heads · head_dim]`, over keys 0..n of an F16 cache of
  /// `cols` positions (see `pack`) into `o`, through `part` (`attend_len` floats). With `group`
  /// query heads per K/V head (grouped-query attention), the cache holds heads / group heads and
  /// query head h reads head h / group; 1 for one each.
  pub fn attend(&mut self, q: &Buffer, kv: &Buffer, part: &Buffer, o: &Buffer, args: AttendArgs) {
    let [n, _] = args.cache;
    let [heads, hd, _] = args.heads;
    self.attend_rows(q, kv, (part, attend_len(n, heads, hd)), o, [1, 0], args);
  }

  /// `attend` of `rows` rows of queries, `stride` floats apart, each over the keys up to its own
  /// position: the last over keys 0..n, the one before over 0..n − 1 and so on (causal). `o` gets
  /// `[rows][heads · head_dim]`; n ≥ rows. The rows go in groups whose scratch fits `part`, of
  /// `len` ≥ `attend_len(n, ..)` floats: all at once in `rows · attend_len(n, ..)`.
  pub fn attend_rows(
    &mut self,
    q: &Buffer,
    kv: &Buffer,
    (part, len): (&Buffer, usize),
    o: &Buffer,
    rows: [usize; 2],
    args: AttendArgs,
  ) {
    self.attend_rows_at(q, (kv, 0), (part, len), o, rows, args);
  }

  /// Like [`attend_rows`](Self::attend_rows), reading from `kv[kv_off..]` inside a contiguous
  /// multi-lane KV cache.
  pub(crate) fn attend_rows_at(
    &mut self,
    q: &Buffer,
    (kv, kv_off): (&Buffer, usize),
    (part, len): (&Buffer, usize),
    o: &Buffer,
    [rows, stride]: [usize; 2],
    args: AttendArgs,
  ) {
    let [n, cols] = args.cache;
    let [heads, hd, group] = args.heads;
    let scale_f32 = 1.0 / (hd as f32).sqrt();
    let k = self.gpu.decoder();
    if rows >= 16
      && let Some(shape) = Shape::new(heads, group, hd)
      && let Some(fc) = &k.flash_causal
      && self.run_op(
        fc,
        &kernels::FlashCausalBind { q, kv, o },
        &kernels::FlashCausalParams {
          rows: rows as u32,
          pos: (n - rows) as u32,
          cols: cols as u32,
          stride: stride as u32,
          shape,
          scale: scale_f32,
          kv_off: kv_off as u32,
        },
      )
    {
      return;
    }
    let dec = &k.decode;
    let per = (len / attend_len(n, heads, hd)).max(1);
    for first in (0..rows).step_by(per) {
      let r = per.min(rows - first);
      // The group's last row reads the keys up to its own position.
      let keys = n + first + r - rows;
      let params = decode::DecodeAttendParams {
        n: keys as u32,
        dim: hd as u32,
        scale: scale_f32,
        cols: cols as u32,
        group: group as u32,
        src: first as u32,
        stride: stride as u32,
        kv_off: kv_off as u32,
      };
      self.run_pair_grid(
        &dec.attend,
        dec.sg,
        &decode::DecodeAttendBind { at_q: q, at_kv: kv, at_part: part, at_o: o },
        &params,
        [keys.div_ceil(ATTEND_KEYS), heads, r],
      );
      // With one part per head `attend` writes o.
      if keys > ATTEND_KEYS {
        self.run_pair_grid(
          &dec.combine,
          dec.sg,
          &decode::DecodeCombineBind { cb_part: part, cb_o: o },
          &params,
          [heads, r, 1],
        );
      }
    }
  }

  /// Attention of one query row `row` of `q` (`stride` floats per row) over keys `0..n` of the
  /// F16 cache `kv[kv_off..]` of `cols` positions, into row `row` of `o`, through `part`
  /// (`attend_len(n, heads, hd)` floats): [`attend_rows`](Self::attend_rows) for one lane of a
  /// batch, whose query and output row are explicit.
  #[cfg(test)]
  pub fn attend_lane(
    &mut self,
    (q, row): (&Buffer, usize),
    (kv, kv_off): (&Buffer, usize),
    part: &Buffer,
    o: &Buffer,
    stride: usize,
    args: AttendArgs,
  ) {
    let [n, cols] = args.cache;
    let [heads, hd, group] = args.heads;
    let dec = &self.gpu.decoder().decode;
    let params = decode::DecodeAttendParams {
      n: n as u32,
      dim: hd as u32,
      scale: 1.0 / (hd as f32).sqrt(),
      cols: cols as u32,
      group: group as u32,
      src: row as u32,
      stride: stride as u32,
      kv_off: kv_off as u32,
    };
    self.run_pair_grid(
      &dec.attend,
      dec.sg,
      &decode::DecodeAttendBind { at_q: q, at_kv: kv, at_part: part, at_o: o },
      &params,
      [n.div_ceil(ATTEND_KEYS), heads, 1],
    );
    if n > ATTEND_KEYS {
      self.run_pair_grid(
        &dec.combine,
        dec.sg,
        &decode::DecodeCombineBind { cb_part: part, cb_o: o },
        &params,
        [heads, 1, 1],
      );
    }
  }

  /// Multi-head attention over `qk` into `o`, the input saying where the value and positions
  /// come from: [`AttentionInput::Split`] reads `v` `[t][heads · head_dim]` beside `qk`
  /// `[t][q | k]`, [`AttentionInput::Packed`] reads all three from `qk` `[t][q | k | v]`, and
  /// [`AttentionInput::Relative`] reads positions `[pos_rows(t)][heads · head_dim]` (row r is
  /// position t + 15 − r) over `qk` `[t][q + u | k | v | q + v]`: score (i, j) is then
  /// `((q + u)_i·k_j + (q + v)_i·pos[j − i + t + 15]) / √head_dim`. `s` holds `scores_len` floats.
  /// Apple's fast path reads rows of `qk` and `v` up to `t` rounded up to 64, which must be
  /// finite, and with heads of 4·(2k + 1) dims 4 floats past the last row of `v`.
  pub(crate) fn attention(
    &mut self,
    qk: &Buffer,
    input: AttentionInput<'_>,
    s: &Buffer,
    o: &Buffer,
    args: AttentionArgs,
  ) {
    let AttentionArgs { t, heads, head_dim } = args;
    let ch = (heads * head_dim) as u32;
    // attention.wgsl's params: stride, v_stride, v_offset and relative after t, ch, head_dim and
    // the scale.
    let (v, pos, [stride, v_stride, v_offset, relative]) = match input {
      AttentionInput::Split(v) => (v, qk, [2 * ch, ch, 0, 0]),
      AttentionInput::Packed => (qk, qk, [3 * ch, 3 * ch, 2 * ch, 0]),
      AttentionInput::Relative(pos) => (qk, pos, [4 * ch, 4 * ch, 2 * ch, 1]),
    };
    let is_rel = relative == 1;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let flash_params = attention::FlashParams {
      t: t as u32,
      ch,
      head_dim: head_dim as u32,
      scale,
      stride,
      v_stride,
      v_offset,
    };
    let facts = self.gpu.op_facts();
    if is_rel {
      if let Some(rel) = &self.gpu.fast.relative
        && rel.dispatch(self, qk, v, pos, o, &flash_params)
      {
        return;
      }
    } else if let Some(att) = &self.gpu.fast.attention
      && att.dispatch(self, qk, v, o, &flash_params)
    {
      return;
    }
    let k = &self.gpu.kernels;
    if is_rel {
      if let Some(op) = &k.relative
        && self.run_lazy_op(
          op,
          &facts,
          &attention::RelativeVec4Bind { rl_qk: qk, rl_pos: pos, rl_o: o },
          &flash_params,
        )
      {
        return;
      }
    } else if self.run_lazy_op(
      &k.flash,
      &facts,
      &attention::FlashVec4Bind { fl_qk: qk, fl_v: v, fl_o: o },
      &flash_params,
    ) {
      return;
    }
    let needed = heads.checked_mul(t).and_then(|x| x.checked_mul(t)).expect("scores size overflow");
    let needed_bytes = (needed as u64).checked_mul(4).expect("scores byte size overflow");
    let fallback;
    let s = if s.size() >= needed_bytes {
      s
    } else {
      // Lazy flash failed after `scores_len` returned `1`: grow a private quadratic scratch
      // buffer rather than writing past the caller's 1-float buffer.
      fallback = self.gpu.scores_fallback(needed);
      &fallback
    };
    self.run_op_slot(
      &k.scores,
      &attention::ScoresBind { sc_qk: qk, sc_pos: pos, sc_s: s },
      &attention::ScoresParams {
        t: t as u32,
        ch,
        head_dim: head_dim as u32,
        scale,
        stride,
        relative,
      },
    );
    self.run_op_slot(
      &k.softmax,
      &kernels::SoftmaxBind { s },
      &kernels::SoftmaxParams { t: t as u32, heads: heads as u32 },
    );
    self.run_op_slot(
      &k.values,
      &attention::ValuesBind { va_s: s, va_v: v, va_o: o },
      &attention::ValuesParams { t: t as u32, ch, head_dim: head_dim as u32, v_stride, v_offset },
    );
  }

  /// [`AttentionInput`] for a separate value projection `v`.
  pub(crate) fn attention_split(v: &Buffer) -> AttentionInput<'_> {
    AttentionInput::Split(v)
  }

  /// [`AttentionInput`] for a `qk` that packs the value.
  pub(crate) fn attention_packed() -> AttentionInput<'static> {
    AttentionInput::Packed
  }

  /// [`AttentionInput`] for relative positions `pos`.
  pub(crate) fn attention_relative(pos: &Buffer) -> AttentionInput<'_> {
    AttentionInput::Relative(pos)
  }

  /// Self-attention of `chunks` independent sequences of `t` frames stacked in `qk`
  /// `[chunks*t][3*ch]` into `o` `[chunks*t][ch]`. Requires `gpu.supports_batched_attention`.
  pub fn attention_batched(
    &mut self,
    qk: &Buffer,
    o: &Buffer,
    t: usize,
    chunks: usize,
    heads: usize,
    head_dim: usize,
  ) {
    let ch = (heads * head_dim) as u32;
    let params = attention::FlashParams {
      t: t as u32,
      ch,
      head_dim: head_dim as u32,
      scale: 1.0 / (head_dim as f32).sqrt(),
      stride: 3 * ch,
      v_stride: 3 * ch,
      v_offset: 2 * ch,
    };
    let att = self.gpu.fast.attention.as_ref().expect("attention_batched requires Subgroup flash");
    att.dispatch_batched(self, qk, o, &params, chunks as u32);
  }
}
