// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Internal selective retry scheduler, stage registry, budgets, cancellation, unloading, and
//! metadata-only trace logging built around `super::uncertain`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use super::uncertain::{
  RetryInterval, ScoredTurn, TimedUnit, UncertaintyConfig, UncertaintyReasons,
  detect_from_transcript, detect_passages,
};
use crate::{Transcript, Turn};

const KNOWN_REASONS: UncertaintyReasons = UncertaintyReasons::OVERLAP
  .union(UncertaintyReasons::WEAK_TIMING)
  .union(UncertaintyReasons::SPEECH_GAP)
  .union(UncertaintyReasons::LOW_CONFIDENCE);

/// How extra retry stages are scheduled around the first pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum RetryMode {
  /// Run extra stages only on flagged uncertain or overlapping spans.
  #[default]
  Selective,
  /// Run registered stages across the full `[0, audio_ms)` recording in bounded windows.
  Full,
}

/// Closed set of selected-channel labels safe to emit in retry logs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum ChannelLabel {
  #[default]
  Mix,
  Center,
  AutoCenter,
  Prepared,
}

impl ChannelLabel {
  pub(crate) const fn as_str(self) -> &'static str {
    match self {
      Self::Mix => "mix",
      Self::Center => "center",
      Self::AutoCenter => "auto-center",
      Self::Prepared => "prepared",
    }
  }
}

impl fmt::Display for ChannelLabel {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str(self.as_str())
  }
}

/// Closed set of retry stage types that a runtime may explicitly support and register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum StageKind {
  Separator,
  TargetSpeaker,
  Aligner,
}

impl StageKind {
  pub(crate) const fn as_str(self) -> &'static str {
    match self {
      Self::Separator => "separator",
      Self::TargetSpeaker => "target_speaker",
      Self::Aligner => "aligner",
    }
  }
}

impl fmt::Display for StageKind {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str(self.as_str())
  }
}

/// Declared contract for a single registered retry stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StageSpec {
  pub(crate) kind: StageKind,
  /// Uncertainty reasons that trigger this stage under `RetryMode::Selective`.
  pub(crate) supported_reasons: UncertaintyReasons,
  /// Upper wall-clock bound (ms) expected for one bounded window call.
  pub(crate) max_time_ms: u64,
  /// Peak VRAM bytes required while this stage is resident.
  pub(crate) max_vram_bytes: u64,
  /// Deterministic ordering key (lower runs first; ties break by `StageKind`).
  pub(crate) fallback_order: u16,
}

/// Registration or invocation validation errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RegistryError {
  UnsupportedStage(StageKind),
  DuplicateStage(StageKind),
  InvalidTimeBudget(StageKind),
  InvalidReasons(StageKind),
}

impl fmt::Display for RegistryError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::UnsupportedStage(kind) => write!(f, "unsupported retry stage: {kind}"),
      Self::DuplicateStage(kind) => write!(f, "duplicate retry stage: {kind}"),
      Self::InvalidTimeBudget(kind) => write!(f, "retry stage {kind} must have max_time_ms > 0"),
      Self::InvalidReasons(kind) => {
        write!(f, "retry stage {kind} must declare valid uncertainty reasons")
      }
    }
  }
}

/// Registry accepting only explicitly supported retry stages with validated descriptors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StageRegistry {
  supported: BTreeSet<StageKind>,
  specs: Vec<StageSpec>,
}

impl StageRegistry {
  pub(crate) fn new(supported: impl IntoIterator<Item = StageKind>) -> Self {
    Self { supported: supported.into_iter().collect(), specs: Vec::new() }
  }

  pub(crate) fn register(&mut self, spec: StageSpec) -> Result<&mut Self, RegistryError> {
    if !self.supported.contains(&spec.kind) {
      return Err(RegistryError::UnsupportedStage(spec.kind));
    }
    if self.specs.iter().any(|existing| existing.kind == spec.kind) {
      return Err(RegistryError::DuplicateStage(spec.kind));
    }
    if spec.max_time_ms == 0 {
      return Err(RegistryError::InvalidTimeBudget(spec.kind));
    }
    if spec.supported_reasons.is_empty()
      || (spec.supported_reasons.bits() & !KNOWN_REASONS.bits()) != 0
    {
      return Err(RegistryError::InvalidReasons(spec.kind));
    }
    self.specs.push(spec);
    self.specs.sort_by_key(|s| (s.fallback_order, s.kind));
    Ok(self)
  }

  pub(crate) fn ordered(&self) -> &[StageSpec] {
    &self.specs
  }
}

/// Execution budgets enforced across a scheduler run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RetryBudget {
  pub(crate) max_total_time_ms: u64,
  pub(crate) max_vram_bytes: u64,
  pub(crate) max_calls: usize,
}

impl Default for RetryBudget {
  fn default() -> Self {
    Self { max_total_time_ms: 30_000, max_vram_bytes: 2 * 1024 * 1024 * 1024, max_calls: 64 }
  }
}

/// Quality policy governing selective retries and explicit full-recording passes.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct QualityPolicy {
  pub(crate) mode: RetryMode,
  pub(crate) channel: ChannelLabel,
  pub(crate) uncertainty: UncertaintyConfig,
  pub(crate) budget: RetryBudget,
  /// When `true`, unload each stage once it finishes its spans (in addition to abort/budget
  /// unloads).
  pub(crate) unload_after: bool,
}

impl Default for QualityPolicy {
  fn default() -> Self {
    Self {
      mode: RetryMode::Selective,
      channel: ChannelLabel::Mix,
      uncertainty: UncertaintyConfig::default(),
      budget: RetryBudget::default(),
      unload_after: true,
    }
  }
}

/// First-pass output snapshot passed immutably to retry stages so failure cannot corrupt it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PassOutput {
  pub(crate) transcript: Transcript,
  pub(crate) turns: Vec<Turn>,
}

/// Metadata-only request describing one bounded span for a stage invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StageRequest {
  pub(crate) stage: StageKind,
  pub(crate) channel: ChannelLabel,
  pub(crate) start_ms: u32,
  pub(crate) end_ms: u32,
  pub(crate) reasons: UncertaintyReasons,
  pub(crate) speakers: Vec<u32>,
  pub(crate) mode: RetryMode,
}

/// Closed set of non-sensitive stage failure tags safe to emit in retry logs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StageErrorKind {
  Inference,
  Timeout,
  InvalidInput,
  OutOfMemory,
  Internal,
}

impl StageErrorKind {
  pub(crate) const fn as_str(self) -> &'static str {
    match self {
      Self::Inference => "inference",
      Self::Timeout => "timeout",
      Self::InvalidInput => "invalid_input",
      Self::OutOfMemory => "out_of_memory",
      Self::Internal => "internal",
    }
  }
}

impl fmt::Display for StageErrorKind {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str(self.as_str())
  }
}

/// Result returned by a single retry stage invocation.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum StageOutcome {
  Applied(PassOutput),
  Unchanged,
  Unavailable,
  Failed(StageErrorKind),
}

/// Retry stage contract with idempotent unloading.
pub(crate) trait RetryStage {
  fn kind(&self) -> StageKind;
  fn run(&mut self, request: &StageRequest, current: &PassOutput) -> StageOutcome;
  fn unload(&mut self);
}

/// Deterministic reason a stage call was skipped, reverted to the first pass, or unloaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FallbackReason {
  WeightsUnavailable,
  StageError(StageErrorKind),
  VramBudgetExceeded,
  TimeBudgetExceeded,
  CallBudgetExceeded,
  Cancelled,
  DuplicateSpan,
  ReasonNotSupported,
}

impl fmt::Display for FallbackReason {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::WeightsUnavailable => f.write_str("weights_unavailable"),
      Self::StageError(kind) => write!(f, "stage_error:{kind}"),
      Self::VramBudgetExceeded => f.write_str("vram_budget_exceeded"),
      Self::TimeBudgetExceeded => f.write_str("time_budget_exceeded"),
      Self::CallBudgetExceeded => f.write_str("call_budget_exceeded"),
      Self::Cancelled => f.write_str("cancelled"),
      Self::DuplicateSpan => f.write_str("duplicate_span"),
      Self::ReasonNotSupported => f.write_str("reason_not_supported"),
    }
  }
}

/// Outcome recorded for a single retry event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RetryOutcome {
  Applied,
  Unchanged,
  Skipped,
  RetainedFirstPass,
  Unloaded,
}

impl RetryOutcome {
  pub(crate) const fn as_str(self) -> &'static str {
    match self {
      Self::Applied => "applied",
      Self::Unchanged => "unchanged",
      Self::Skipped => "skipped",
      Self::RetainedFirstPass => "retained_first_pass",
      Self::Unloaded => "unloaded",
    }
  }
}

impl fmt::Display for RetryOutcome {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str(self.as_str())
  }
}

/// Structured trace entry containing only stage, channel, span, outcome, and fallback reason.
/// By construction this type never holds audio samples or dialogue text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RetryEvent {
  pub(crate) stage: StageKind,
  pub(crate) channel: ChannelLabel,
  pub(crate) start_ms: u32,
  pub(crate) end_ms: u32,
  pub(crate) outcome: RetryOutcome,
  pub(crate) fallback: Option<FallbackReason>,
}

impl fmt::Display for RetryEvent {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(
      f,
      "retry stage={} channel={} span={}..{}ms outcome={}",
      self.stage, self.channel, self.start_ms, self.end_ms, self.outcome
    )?;
    if let Some(reason) = self.fallback {
      write!(f, " fallback={reason}")?;
    }
    Ok(())
  }
}

/// Disjoint uncovered and already-covered sub-spans returned by [`SpanLedger::partition`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct SpanPartition {
  pub(crate) uncovered: Vec<(u32, u32)>,
  pub(crate) duplicate: Vec<(u32, u32)>,
}

/// Per-stage disjoint interval ledger preventing repeated processing of any covered sub-span.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct SpanLedger {
  covered: BTreeMap<StageKind, Vec<(u32, u32)>>,
}

impl SpanLedger {
  /// Splits `[start_ms, end_ms)` into uncovered and already-covered sub-spans for `stage`.
  pub(crate) fn partition(&self, stage: StageKind, start_ms: u32, end_ms: u32) -> SpanPartition {
    if end_ms <= start_ms {
      return SpanPartition::default();
    }
    let Some(existing) = self.covered.get(&stage) else {
      return SpanPartition { uncovered: vec![(start_ms, end_ms)], duplicate: Vec::new() };
    };
    let mut uncovered = Vec::new();
    let mut duplicate = Vec::new();
    let mut cursor = start_ms;
    let mut idx = existing.partition_point(|&(_, end)| end <= start_ms);
    while idx < existing.len() && existing[idx].0 < end_ms {
      let (cs, ce) = existing[idx];
      if cs > cursor {
        uncovered.push((cursor, cs));
      }
      let dup_start = cursor.max(cs);
      let dup_end = end_ms.min(ce);
      if dup_end > dup_start {
        duplicate.push((dup_start, dup_end));
      }
      cursor = cursor.max(ce);
      if cursor >= end_ms {
        break;
      }
      idx += 1;
    }
    if cursor < end_ms {
      uncovered.push((cursor, end_ms));
    }
    SpanPartition { uncovered, duplicate }
  }

  /// Marks `[start_ms, end_ms)` as processed for `stage`, merging overlapping or touching spans.
  pub(crate) fn record(&mut self, stage: StageKind, start_ms: u32, end_ms: u32) {
    if end_ms <= start_ms {
      return;
    }
    let spans = self.covered.entry(stage).or_default();
    let insert_at = spans.partition_point(|&(s, _)| s < start_ms);
    spans.insert(insert_at, (start_ms, end_ms));
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(spans.len());
    for &(s, e) in spans.iter() {
      match merged.last_mut() {
        Some(last) if s <= last.1 => last.1 = last.1.max(e),
        _ => merged.push((s, e)),
      }
    }
    *spans = merged;
  }
}

/// Output, trace events, and execution counts produced by a scheduler run.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RetryReport {
  pub(crate) output: PassOutput,
  pub(crate) events: Vec<RetryEvent>,
  pub(crate) calls: usize,
  pub(crate) elapsed_ms: u64,
  pub(crate) aborted: Option<FallbackReason>,
}

impl RetryReport {
  pub(crate) fn format_log(&self) -> String {
    self.events.iter().map(ToString::to_string).collect::<Vec<_>>().join("\n")
  }
}

/// Runtime hooks and mutable state supplied for a single scheduler invocation.
pub(crate) struct RunEnv<'a> {
  pub(crate) stages: &'a mut [&'a mut dyn RetryStage],
  pub(crate) ledger: &'a mut SpanLedger,
  pub(crate) is_cancelled: &'a dyn Fn() -> bool,
  pub(crate) now_ms: &'a dyn Fn() -> u64,
}

/// Scheduler enforcing selective/full coverage, budgets, cancellation, unloading, and dedup.
#[derive(Debug, Clone)]
pub(crate) struct RetryScheduler {
  policy: QualityPolicy,
  registry: StageRegistry,
}

impl RetryScheduler {
  pub(crate) fn new(policy: QualityPolicy, registry: StageRegistry) -> Self {
    Self { policy, registry }
  }

  pub(crate) fn run_from_transcript(
    &self,
    first_pass: PassOutput,
    audio_ms: u32,
    env: &mut RunEnv<'_>,
  ) -> Result<RetryReport, RegistryError> {
    let flagged = detect_from_transcript(
      &first_pass.transcript,
      &first_pass.turns,
      audio_ms,
      &self.policy.uncertainty,
    );
    self.run(first_pass, audio_ms, &flagged, env)
  }

  pub(crate) fn run_from_passages(
    &self,
    first_pass: PassOutput,
    units: &[TimedUnit],
    scored_turns: &[ScoredTurn],
    audio_ms: u32,
    env: &mut RunEnv<'_>,
  ) -> Result<RetryReport, RegistryError> {
    let flagged = detect_passages(units, scored_turns, audio_ms, &self.policy.uncertainty);
    self.run(first_pass, audio_ms, &flagged, env)
  }

  pub(crate) fn run(
    &self,
    first_pass: PassOutput,
    audio_ms: u32,
    flagged: &[RetryInterval],
    env: &mut RunEnv<'_>,
  ) -> Result<RetryReport, RegistryError> {
    let stage_slots = map_unique_stages(env.stages)?;
    let plan = self.build_plan(audio_ms, flagged);
    let start_clock = (env.now_ms)();
    let mut state = RunState {
      output: first_pass,
      events: Vec::new(),
      calls: 0,
      aborted: None,
      loaded: Vec::new(),
      loaded_vram: 0,
      unavailable: BTreeSet::new(),
    };

    if plan.is_empty() {
      return Ok(state.finish((env.now_ms)().saturating_sub(start_clock)));
    }

    for spec in self.registry.ordered() {
      if (env.is_cancelled)() {
        state.abort(FallbackReason::Cancelled, env.stages, &stage_slots, self.policy.channel);
        if state.events.iter().all(|e| e.fallback != Some(FallbackReason::Cancelled)) {
          let first = &plan[0];
          state.push_event(
            spec.kind,
            self.policy.channel,
            first.start_ms,
            first.end_ms,
            RetryOutcome::RetainedFirstPass,
            Some(FallbackReason::Cancelled),
          );
        }
        break;
      }

      self.run_stage(spec, &plan, env, &stage_slots, start_clock, &mut state);
      if state.aborted.is_some() {
        break;
      }

      if self.policy.unload_after {
        state.unload_one(spec.kind, env.stages, &stage_slots, self.policy.channel, None);
      }
    }

    Ok(state.finish((env.now_ms)().saturating_sub(start_clock)))
  }

  fn build_plan(&self, audio_ms: u32, flagged: &[RetryInterval]) -> Vec<RetryInterval> {
    if audio_ms == 0 {
      return Vec::new();
    }
    let max_interval_ms = self.policy.uncertainty.max_interval_ms.max(1);
    match self.policy.mode {
      RetryMode::Selective => {
        let mut out = Vec::new();
        for interval in flagged {
          let start = interval.start_ms.min(audio_ms);
          let end = interval.end_ms.min(audio_ms);
          if end <= start || interval.reasons.is_empty() {
            continue;
          }
          for (cs, ce) in split_bounded(start, end, max_interval_ms) {
            out.push(RetryInterval {
              start_ms: cs,
              end_ms: ce,
              reasons: interval.reasons,
              speakers: interval.speakers.clone(),
            });
          }
        }
        out
      }
      RetryMode::Full => full_coverage_intervals(audio_ms, max_interval_ms, flagged),
    }
  }

  fn run_stage(
    &self,
    spec: &StageSpec,
    plan: &[RetryInterval],
    env: &mut RunEnv<'_>,
    stage_slots: &BTreeMap<StageKind, usize>,
    start_clock: u64,
    state: &mut RunState,
  ) {
    let channel = self.policy.channel;
    for interval in plan {
      let matches_reason = match self.policy.mode {
        RetryMode::Full => true,
        RetryMode::Selective => (interval.reasons.bits() & spec.supported_reasons.bits()) != 0,
      };
      if !matches_reason {
        state.push_event(
          spec.kind,
          channel,
          interval.start_ms,
          interval.end_ms,
          RetryOutcome::Skipped,
          Some(FallbackReason::ReasonNotSupported),
        );
        continue;
      }

      let part = env.ledger.partition(spec.kind, interval.start_ms, interval.end_ms);
      for (ds, de) in part.duplicate {
        state.push_event(
          spec.kind,
          channel,
          ds,
          de,
          RetryOutcome::Skipped,
          Some(FallbackReason::DuplicateSpan),
        );
      }

      for (us, ue) in part.uncovered {
        if (env.is_cancelled)() {
          state.push_event(
            spec.kind,
            channel,
            us,
            ue,
            RetryOutcome::RetainedFirstPass,
            Some(FallbackReason::Cancelled),
          );
          state.abort(FallbackReason::Cancelled, env.stages, stage_slots, channel);
          return;
        }

        if state.unavailable.contains(&spec.kind) {
          env.ledger.record(spec.kind, us, ue);
          state.push_event(
            spec.kind,
            channel,
            us,
            ue,
            RetryOutcome::RetainedFirstPass,
            Some(FallbackReason::WeightsUnavailable),
          );
          continue;
        }

        if state.calls >= self.policy.budget.max_calls {
          state.push_event(
            spec.kind,
            channel,
            us,
            ue,
            RetryOutcome::RetainedFirstPass,
            Some(FallbackReason::CallBudgetExceeded),
          );
          state.abort(FallbackReason::CallBudgetExceeded, env.stages, stage_slots, channel);
          return;
        }

        let elapsed = (env.now_ms)().saturating_sub(start_clock);
        if elapsed >= self.policy.budget.max_total_time_ms {
          state.push_event(
            spec.kind,
            channel,
            us,
            ue,
            RetryOutcome::RetainedFirstPass,
            Some(FallbackReason::TimeBudgetExceeded),
          );
          state.abort(FallbackReason::TimeBudgetExceeded, env.stages, stage_slots, channel);
          return;
        }
        let remaining = self.policy.budget.max_total_time_ms - elapsed;
        if spec.max_time_ms > remaining {
          state.push_event(
            spec.kind,
            channel,
            us,
            ue,
            RetryOutcome::RetainedFirstPass,
            Some(FallbackReason::TimeBudgetExceeded),
          );
          state.unload_one(
            spec.kind,
            env.stages,
            stage_slots,
            channel,
            Some(FallbackReason::TimeBudgetExceeded),
          );
          return;
        }

        let Some(&slot) = stage_slots.get(&spec.kind) else {
          state.unavailable.insert(spec.kind);
          env.ledger.record(spec.kind, us, ue);
          state.push_event(
            spec.kind,
            channel,
            us,
            ue,
            RetryOutcome::RetainedFirstPass,
            Some(FallbackReason::WeightsUnavailable),
          );
          continue;
        };

        if !state.is_loaded(spec.kind) {
          let projected = state.loaded_vram.saturating_add(spec.max_vram_bytes);
          if projected > self.policy.budget.max_vram_bytes {
            state.unload_all(
              env.stages,
              stage_slots,
              channel,
              Some(FallbackReason::VramBudgetExceeded),
            );
            state.push_event(
              spec.kind,
              channel,
              us,
              ue,
              RetryOutcome::RetainedFirstPass,
              Some(FallbackReason::VramBudgetExceeded),
            );
            return;
          }
          state.mark_loaded(spec.kind, spec.max_vram_bytes);
        }

        let request = StageRequest {
          stage: spec.kind,
          channel,
          start_ms: us,
          end_ms: ue,
          reasons: interval.reasons,
          speakers: interval.speakers.clone(),
          mode: self.policy.mode,
        };
        let call_start = (env.now_ms)();
        state.calls += 1;
        let outcome = env.stages[slot].run(&request, &state.output);
        let call_end = (env.now_ms)();
        let call_elapsed = call_end.saturating_sub(call_start);
        let total_elapsed = call_end.saturating_sub(start_clock);

        if (env.is_cancelled)() {
          state.push_event(
            spec.kind,
            channel,
            us,
            ue,
            RetryOutcome::RetainedFirstPass,
            Some(FallbackReason::Cancelled),
          );
          state.abort(FallbackReason::Cancelled, env.stages, stage_slots, channel);
          return;
        }
        if total_elapsed > self.policy.budget.max_total_time_ms {
          state.push_event(
            spec.kind,
            channel,
            us,
            ue,
            RetryOutcome::RetainedFirstPass,
            Some(FallbackReason::TimeBudgetExceeded),
          );
          state.abort(FallbackReason::TimeBudgetExceeded, env.stages, stage_slots, channel);
          return;
        }
        if call_elapsed > spec.max_time_ms {
          state.push_event(
            spec.kind,
            channel,
            us,
            ue,
            RetryOutcome::RetainedFirstPass,
            Some(FallbackReason::TimeBudgetExceeded),
          );
          state.unload_one(
            spec.kind,
            env.stages,
            stage_slots,
            channel,
            Some(FallbackReason::TimeBudgetExceeded),
          );
          return;
        }

        env.ledger.record(spec.kind, us, ue);
        match outcome {
          StageOutcome::Applied(updated) => {
            state.output = updated;
            state.push_event(spec.kind, channel, us, ue, RetryOutcome::Applied, None);
          }
          StageOutcome::Unchanged => {
            state.push_event(spec.kind, channel, us, ue, RetryOutcome::Unchanged, None);
          }
          StageOutcome::Unavailable => {
            state.unavailable.insert(spec.kind);
            state.push_event(
              spec.kind,
              channel,
              us,
              ue,
              RetryOutcome::RetainedFirstPass,
              Some(FallbackReason::WeightsUnavailable),
            );
            state.unload_one(
              spec.kind,
              env.stages,
              stage_slots,
              channel,
              Some(FallbackReason::WeightsUnavailable),
            );
            return;
          }
          StageOutcome::Failed(err) => {
            state.push_event(
              spec.kind,
              channel,
              us,
              ue,
              RetryOutcome::RetainedFirstPass,
              Some(FallbackReason::StageError(err)),
            );
          }
        }
      }
    }
  }
}

struct RunState {
  output: PassOutput,
  events: Vec<RetryEvent>,
  calls: usize,
  aborted: Option<FallbackReason>,
  loaded: Vec<(StageKind, u64)>,
  loaded_vram: u64,
  unavailable: BTreeSet<StageKind>,
}

impl RunState {
  fn is_loaded(&self, kind: StageKind) -> bool {
    self.loaded.iter().any(|&(k, _)| k == kind)
  }

  fn mark_loaded(&mut self, kind: StageKind, vram_bytes: u64) {
    self.loaded.push((kind, vram_bytes));
    self.loaded_vram = self.loaded_vram.saturating_add(vram_bytes);
  }

  fn push_event(
    &mut self,
    stage: StageKind,
    channel: ChannelLabel,
    start_ms: u32,
    end_ms: u32,
    outcome: RetryOutcome,
    fallback: Option<FallbackReason>,
  ) {
    self.events.push(RetryEvent { stage, channel, start_ms, end_ms, outcome, fallback });
  }

  fn unload_one(
    &mut self,
    kind: StageKind,
    stages: &mut [&mut dyn RetryStage],
    stage_slots: &BTreeMap<StageKind, usize>,
    channel: ChannelLabel,
    fallback: Option<FallbackReason>,
  ) {
    let Some(pos) = self.loaded.iter().position(|&(k, _)| k == kind) else {
      return;
    };
    let (_, vram) = self.loaded.remove(pos);
    self.loaded_vram = self.loaded_vram.saturating_sub(vram);
    if let Some(&slot) = stage_slots.get(&kind) {
      stages[slot].unload();
    }
    self.push_event(kind, channel, 0, 0, RetryOutcome::Unloaded, fallback);
  }

  fn unload_all(
    &mut self,
    stages: &mut [&mut dyn RetryStage],
    stage_slots: &BTreeMap<StageKind, usize>,
    channel: ChannelLabel,
    fallback: Option<FallbackReason>,
  ) {
    let pending = std::mem::take(&mut self.loaded);
    self.loaded_vram = 0;
    for (kind, _) in pending {
      if let Some(&slot) = stage_slots.get(&kind) {
        stages[slot].unload();
      }
      self.push_event(kind, channel, 0, 0, RetryOutcome::Unloaded, fallback);
    }
  }

  fn abort(
    &mut self,
    reason: FallbackReason,
    stages: &mut [&mut dyn RetryStage],
    stage_slots: &BTreeMap<StageKind, usize>,
    channel: ChannelLabel,
  ) {
    self.aborted = Some(reason);
    self.unload_all(stages, stage_slots, channel, Some(reason));
  }

  fn finish(self, elapsed_ms: u64) -> RetryReport {
    RetryReport {
      output: self.output,
      events: self.events,
      calls: self.calls,
      elapsed_ms,
      aborted: self.aborted,
    }
  }
}

fn map_unique_stages(
  stages: &[&mut dyn RetryStage],
) -> Result<BTreeMap<StageKind, usize>, RegistryError> {
  let mut slots = BTreeMap::new();
  for (idx, stage) in stages.iter().enumerate() {
    let kind = stage.kind();
    if slots.insert(kind, idx).is_some() {
      return Err(RegistryError::DuplicateStage(kind));
    }
  }
  Ok(slots)
}

fn split_bounded(start_ms: u32, end_ms: u32, max_interval_ms: u32) -> Vec<(u32, u32)> {
  if end_ms <= start_ms {
    return Vec::new();
  }
  let total = end_ms - start_ms;
  let max_len = max_interval_ms.max(1);
  let chunks = u64::from(total).div_ceil(u64::from(max_len));
  let base = u64::from(total) / chunks;
  let rem = u64::from(total) % chunks;
  let mut out = Vec::with_capacity(chunks as usize);
  let mut pos = start_ms;
  for idx in 0..chunks {
    let step = (base + u64::from(idx < rem)) as u32;
    let end = pos.saturating_add(step);
    out.push((pos, end));
    pos = end;
  }
  out
}

fn full_coverage_intervals(
  audio_ms: u32,
  max_interval_ms: u32,
  flagged: &[RetryInterval],
) -> Vec<RetryInterval> {
  split_bounded(0, audio_ms, max_interval_ms)
    .into_iter()
    .map(|(start_ms, end_ms)| {
      let mut reasons = UncertaintyReasons::NONE;
      let mut speakers = Vec::new();
      for item in flagged {
        if item.start_ms < end_ms && item.end_ms > start_ms {
          reasons |= item.reasons;
          speakers.extend_from_slice(&item.speakers);
        }
      }
      speakers.sort_unstable();
      speakers.dedup();
      RetryInterval { start_ms, end_ms, reasons, speakers }
    })
    .collect()
}

#[cfg(test)]
mod tests {
  use std::cell::Cell;
  use std::rc::Rc;

  use super::*;
  use crate::Token;

  struct FakeStage {
    kind: StageKind,
    clock: Rc<Cell<u64>>,
    cancel: Option<Rc<Cell<bool>>>,
    cancel_after_call: Option<usize>,
    calls: Vec<StageRequest>,
    unload_count: usize,
    script: Vec<(StageOutcome, u64)>,
    default_cost_ms: u64,
    default_outcome: StageOutcome,
  }

  impl FakeStage {
    fn new(kind: StageKind, clock: Rc<Cell<u64>>) -> Self {
      Self {
        kind,
        clock,
        cancel: None,
        cancel_after_call: None,
        calls: Vec::new(),
        unload_count: 0,
        script: Vec::new(),
        default_cost_ms: 10,
        default_outcome: StageOutcome::Unchanged,
      }
    }

    fn with_script(mut self, script: Vec<(StageOutcome, u64)>) -> Self {
      self.script = script;
      self
    }

    fn with_default(mut self, outcome: StageOutcome, cost_ms: u64) -> Self {
      self.default_outcome = outcome;
      self.default_cost_ms = cost_ms;
      self
    }

    fn cancel_on_call(mut self, cancel: Rc<Cell<bool>>, call_num: usize) -> Self {
      self.cancel = Some(cancel);
      self.cancel_after_call = Some(call_num);
      self
    }
  }

  impl RetryStage for FakeStage {
    fn kind(&self) -> StageKind {
      self.kind
    }

    fn run(&mut self, request: &StageRequest, _current: &PassOutput) -> StageOutcome {
      self.calls.push(request.clone());
      let call_idx = self.calls.len();
      let (outcome, cost_ms) = if call_idx <= self.script.len() {
        self.script[call_idx - 1].clone()
      } else {
        (self.default_outcome.clone(), self.default_cost_ms)
      };
      self.clock.set(self.clock.get().saturating_add(cost_ms));
      if let (Some(cancel), Some(trigger)) = (&self.cancel, self.cancel_after_call)
        && call_idx == trigger
      {
        cancel.set(true);
      }
      outcome
    }

    fn unload(&mut self) {
      self.unload_count += 1;
    }
  }

  fn sample_output(text: &str) -> PassOutput {
    let tokens = text
      .split_whitespace()
      .enumerate()
      .map(|(idx, word)| Token {
        id: idx as u32,
        piece: format!("▁{word}"),
        start_ms: idx as u32 * 500,
      })
      .collect();
    PassOutput {
      transcript: Transcript { text: text.into(), tokens, ..Default::default() },
      turns: vec![Turn { speaker: 0, start_ms: 0, end_ms: 1_200 }],
    }
  }

  fn spec(
    kind: StageKind,
    reasons: UncertaintyReasons,
    time_ms: u64,
    vram: u64,
    order: u16,
  ) -> StageSpec {
    StageSpec {
      kind,
      supported_reasons: reasons,
      max_time_ms: time_ms,
      max_vram_bytes: vram,
      fallback_order: order,
    }
  }

  fn unit(start_ms: u32, end_ms: u32, text: &str, confidence: Option<f32>) -> TimedUnit {
    TimedUnit { start_ms, end_ms, text_len: text.chars().count(), confidence }
  }

  fn scored(speaker: u32, start_ms: u32, end_ms: u32, confidence: Option<f32>) -> ScoredTurn {
    ScoredTurn { turn: Turn { speaker, start_ms, end_ms }, confidence }
  }

  #[test]
  fn registry_accepts_only_supported_validated_stages_in_deterministic_order() {
    let mut reg = StageRegistry::new([StageKind::Separator, StageKind::TargetSpeaker]);
    assert_eq!(
      reg.register(spec(StageKind::Aligner, UncertaintyReasons::WEAK_TIMING, 100, 0, 0)),
      Err(RegistryError::UnsupportedStage(StageKind::Aligner))
    );
    assert_eq!(
      reg.register(spec(StageKind::Separator, UncertaintyReasons::OVERLAP, 0, 100, 0)),
      Err(RegistryError::InvalidTimeBudget(StageKind::Separator))
    );
    assert_eq!(
      reg.register(spec(StageKind::Separator, UncertaintyReasons::NONE, 100, 100, 0)),
      Err(RegistryError::InvalidReasons(StageKind::Separator))
    );

    reg.register(spec(StageKind::TargetSpeaker, UncertaintyReasons::OVERLAP, 200, 512, 1)).unwrap();
    reg.register(spec(StageKind::Separator, UncertaintyReasons::OVERLAP, 150, 256, 1)).unwrap();
    assert_eq!(
      reg.register(spec(StageKind::Separator, UncertaintyReasons::OVERLAP, 150, 256, 0)),
      Err(RegistryError::DuplicateStage(StageKind::Separator))
    );
    // Equal fallback_order ties break deterministically by StageKind declaration order.
    let order: Vec<StageKind> = reg.ordered().iter().map(|s| s.kind).collect();
    assert_eq!(order, [StageKind::Separator, StageKind::TargetSpeaker]);
  }

  #[test]
  fn selective_mode_runs_zero_extra_inference_for_confident_clean_speech() {
    let clock = Rc::new(Cell::new(0));
    let mut reg = StageRegistry::new([StageKind::Separator, StageKind::TargetSpeaker]);
    reg.register(spec(StageKind::Separator, UncertaintyReasons::OVERLAP, 200, 256, 0)).unwrap();
    reg.register(spec(StageKind::TargetSpeaker, UncertaintyReasons::OVERLAP, 200, 256, 1)).unwrap();

    let policy = QualityPolicy { channel: ChannelLabel::AutoCenter, ..Default::default() };
    assert_eq!(policy.mode, RetryMode::Selective);
    let scheduler = RetryScheduler::new(policy, reg);

    let first_pass = sample_output("Hello world");
    let units = [unit(50, 350, "Hello", Some(0.96)), unit(1_050, 1_350, "world", Some(0.98))];
    let turns = [scored(0, 0, 900, Some(0.95)), scored(1, 1_000, 1_900, Some(0.94))];
    let mut sep = FakeStage::new(StageKind::Separator, Rc::clone(&clock));
    let mut ts = FakeStage::new(StageKind::TargetSpeaker, Rc::clone(&clock));
    let mut ledger = SpanLedger::default();

    let report = {
      let mut refs: Vec<&mut dyn RetryStage> = vec![&mut sep, &mut ts];
      let mut env = RunEnv {
        stages: &mut refs,
        ledger: &mut ledger,
        is_cancelled: &|| false,
        now_ms: &|| clock.get(),
      };
      scheduler.run_from_passages(first_pass.clone(), &units, &turns, 2_000, &mut env).unwrap()
    };

    assert_eq!(report.calls, 0);
    assert_eq!(report.output, first_pass);
    assert!(report.events.is_empty());
    assert_eq!(report.aborted, None);
    assert!(sep.calls.is_empty());
    assert!(ts.calls.is_empty());
    assert_eq!(sep.unload_count, 0);
    assert_eq!(ts.unload_count, 0);
  }

  #[test]
  fn single_flagged_window_is_bounded_and_unloaded_on_completion() {
    let clock = Rc::new(Cell::new(0));
    let mut reg = StageRegistry::new([StageKind::Separator, StageKind::Aligner]);
    reg.register(spec(StageKind::Separator, UncertaintyReasons::OVERLAP, 100, 200, 0)).unwrap();
    reg.register(spec(StageKind::Aligner, UncertaintyReasons::WEAK_TIMING, 100, 100, 1)).unwrap();

    let policy = QualityPolicy {
      mode: RetryMode::Selective,
      channel: ChannelLabel::Center,
      uncertainty: UncertaintyConfig { max_interval_ms: 1_000, ..Default::default() },
      budget: RetryBudget { max_total_time_ms: 1_000, max_vram_bytes: 500, max_calls: 4 },
      unload_after: true,
    };
    let scheduler = RetryScheduler::new(policy, reg);

    let first_pass = sample_output("Wait stop");
    let flagged = [RetryInterval {
      start_ms: 1_000,
      end_ms: 3_500,
      reasons: UncertaintyReasons::OVERLAP,
      speakers: vec![0, 1],
    }];
    let improved = sample_output("Wait please stop");
    let mut sep = FakeStage::new(StageKind::Separator, Rc::clone(&clock))
      .with_script(vec![(StageOutcome::Applied(improved.clone()), 20)]);
    let mut aligner = FakeStage::new(StageKind::Aligner, Rc::clone(&clock));
    let mut ledger = SpanLedger::default();

    let report = {
      let mut refs: Vec<&mut dyn RetryStage> = vec![&mut sep, &mut aligner];
      let mut env = RunEnv {
        stages: &mut refs,
        ledger: &mut ledger,
        is_cancelled: &|| false,
        now_ms: &|| clock.get(),
      };
      scheduler.run(first_pass, 5_000, &flagged, &mut env).unwrap()
    };

    assert_eq!(report.calls, 3);
    assert_eq!(report.output, improved);
    assert_eq!(sep.calls.len(), 3);
    assert!(sep.calls.iter().all(|c| c.end_ms - c.start_ms <= 1_000));
    assert_eq!(sep.calls[0].start_ms, 1_000);
    assert_eq!(sep.calls[2].end_ms, 3_500);
    assert_eq!(sep.unload_count, 1);
    // Aligner does not support OVERLAP so it is neither loaded nor called.
    assert!(aligner.calls.is_empty());
    assert_eq!(aligner.unload_count, 0);
    assert!(report.events.iter().any(|e| {
      e.stage == StageKind::Aligner
        && e.outcome == RetryOutcome::Skipped
        && e.fallback == Some(FallbackReason::ReasonNotSupported)
    }));
  }

  #[test]
  fn explicit_full_pass_covers_entire_recording_without_gaps_or_overlaps() {
    let clock = Rc::new(Cell::new(0));
    let mut reg = StageRegistry::new([StageKind::Separator]);
    reg.register(spec(StageKind::Separator, UncertaintyReasons::OVERLAP, 100, 128, 0)).unwrap();

    let policy = QualityPolicy {
      mode: RetryMode::Full,
      channel: ChannelLabel::Prepared,
      uncertainty: UncertaintyConfig { max_interval_ms: 10_000, ..Default::default() },
      budget: RetryBudget { max_total_time_ms: 1_000, max_vram_bytes: 512, max_calls: 10 },
      unload_after: true,
    };
    let scheduler = RetryScheduler::new(policy, reg);

    let first_pass = sample_output("Clean dialogue");
    let flagged = [RetryInterval {
      start_ms: 9_000,
      end_ms: 12_000,
      reasons: UncertaintyReasons::OVERLAP,
      speakers: vec![2, 5],
    }];
    let mut sep = FakeStage::new(StageKind::Separator, Rc::clone(&clock));
    let mut ledger = SpanLedger::default();

    let report = {
      let mut refs: Vec<&mut dyn RetryStage> = vec![&mut sep];
      let mut env = RunEnv {
        stages: &mut refs,
        ledger: &mut ledger,
        is_cancelled: &|| false,
        now_ms: &|| clock.get(),
      };
      scheduler.run(first_pass.clone(), 25_000, &flagged, &mut env).unwrap()
    };

    assert_eq!(report.output, first_pass);
    assert_eq!(sep.calls.len(), 3);
    assert_eq!(sep.calls[0].start_ms, 0);
    assert_eq!(sep.calls[0].end_ms, 8_334);
    assert_eq!(sep.calls[1].start_ms, 8_334);
    assert_eq!(sep.calls[1].end_ms, 16_667);
    assert_eq!(sep.calls[2].start_ms, 16_667);
    assert_eq!(sep.calls[2].end_ms, 25_000);
    assert_eq!(sep.calls[0].reasons, UncertaintyReasons::NONE);
    assert_eq!(sep.calls[1].reasons, UncertaintyReasons::OVERLAP);
    assert_eq!(sep.calls[1].speakers, [2, 5]);
    assert!(sep.calls.iter().all(|c| c.mode == RetryMode::Full));
    assert_eq!(sep.unload_count, 1);

    let mut cursor = 0;
    for c in &sep.calls {
      assert_eq!(c.start_ms, cursor);
      assert!(c.end_ms - c.start_ms <= 10_000);
      cursor = c.end_ms;
    }
    assert_eq!(cursor, 25_000);
  }

  #[test]
  fn dedup_ledger_skips_exact_contained_and_partial_overlapping_spans() {
    let clock = Rc::new(Cell::new(0));
    let mut reg = StageRegistry::new([StageKind::Separator]);
    reg.register(spec(StageKind::Separator, UncertaintyReasons::OVERLAP, 100, 128, 0)).unwrap();

    let policy = QualityPolicy {
      uncertainty: UncertaintyConfig { max_interval_ms: 10_000, ..Default::default() },
      ..Default::default()
    };
    let scheduler = RetryScheduler::new(policy, reg);

    let first_pass = sample_output("Overlap");
    let flagged = [
      RetryInterval {
        start_ms: 1_000,
        end_ms: 3_000,
        reasons: UncertaintyReasons::OVERLAP,
        speakers: vec![0, 1],
      },
      RetryInterval {
        start_ms: 1_000,
        end_ms: 3_000,
        reasons: UncertaintyReasons::OVERLAP,
        speakers: vec![0, 1],
      },
      RetryInterval {
        start_ms: 1_500,
        end_ms: 2_500,
        reasons: UncertaintyReasons::OVERLAP,
        speakers: vec![0, 1],
      },
      RetryInterval {
        start_ms: 2_000,
        end_ms: 4_000,
        reasons: UncertaintyReasons::OVERLAP,
        speakers: vec![0, 1],
      },
    ];
    let mut sep = FakeStage::new(StageKind::Separator, Rc::clone(&clock));
    let mut ledger = SpanLedger::default();

    let report = {
      let mut refs: Vec<&mut dyn RetryStage> = vec![&mut sep];
      let mut env = RunEnv {
        stages: &mut refs,
        ledger: &mut ledger,
        is_cancelled: &|| false,
        now_ms: &|| clock.get(),
      };
      scheduler.run(first_pass, 5_000, &flagged, &mut env).unwrap()
    };

    let executed: Vec<(u32, u32)> = sep.calls.iter().map(|c| (c.start_ms, c.end_ms)).collect();
    assert_eq!(executed, [(1_000, 3_000), (3_000, 4_000)]);
    let dup_events: Vec<(u32, u32)> = report
      .events
      .iter()
      .filter(|e| e.fallback == Some(FallbackReason::DuplicateSpan))
      .map(|e| (e.start_ms, e.end_ms))
      .collect();
    assert_eq!(dup_events, [(1_000, 3_000), (1_500, 2_500), (2_000, 3_000)]);

    // Re-running the scheduler with the same ledger performs zero additional calls.
    let second = {
      let mut refs: Vec<&mut dyn RetryStage> = vec![&mut sep];
      let mut env = RunEnv {
        stages: &mut refs,
        ledger: &mut ledger,
        is_cancelled: &|| false,
        now_ms: &|| clock.get(),
      };
      scheduler.run(sample_output("Overlap"), 5_000, &flagged, &mut env).unwrap()
    };
    assert_eq!(second.calls, 0);
    assert_eq!(sep.calls.len(), 2);
  }

  #[test]
  fn unavailable_weights_and_stage_errors_retain_unmodified_first_pass() {
    let clock = Rc::new(Cell::new(0));
    let mut reg = StageRegistry::new([StageKind::Separator, StageKind::TargetSpeaker]);
    reg.register(spec(StageKind::Separator, UncertaintyReasons::OVERLAP, 100, 100, 0)).unwrap();
    reg.register(spec(StageKind::TargetSpeaker, UncertaintyReasons::OVERLAP, 100, 100, 1)).unwrap();
    let scheduler = RetryScheduler::new(QualityPolicy::default(), reg);

    let first_pass = sample_output("Original secret line");
    let flagged = [
      RetryInterval {
        start_ms: 0,
        end_ms: 1_000,
        reasons: UncertaintyReasons::OVERLAP,
        speakers: vec![0, 1],
      },
      RetryInterval {
        start_ms: 1_500,
        end_ms: 2_500,
        reasons: UncertaintyReasons::OVERLAP,
        speakers: vec![0, 1],
      },
    ];
    let mut sep = FakeStage::new(StageKind::Separator, Rc::clone(&clock))
      .with_default(StageOutcome::Unavailable, 5);
    let mut ts = FakeStage::new(StageKind::TargetSpeaker, Rc::clone(&clock))
      .with_default(StageOutcome::Failed(StageErrorKind::Inference), 5);
    let mut ledger = SpanLedger::default();

    let report = {
      let mut refs: Vec<&mut dyn RetryStage> = vec![&mut sep, &mut ts];
      let mut env = RunEnv {
        stages: &mut refs,
        ledger: &mut ledger,
        is_cancelled: &|| false,
        now_ms: &|| clock.get(),
      };
      scheduler.run(first_pass.clone(), 3_000, &flagged, &mut env).unwrap()
    };

    assert_eq!(report.output, first_pass);
    // Unavailable aborts further calls on Separator and unloads it immediately.
    assert_eq!(sep.calls.len(), 1);
    assert_eq!(sep.unload_count, 1);
    // Deterministic fallback still attempts TargetSpeaker on both flagged spans and unloads it.
    assert_eq!(ts.calls.len(), 2);
    assert_eq!(ts.unload_count, 1);
    assert!(report.events.iter().any(|e| {
      e.stage == StageKind::Separator && e.fallback == Some(FallbackReason::WeightsUnavailable)
    }));
    assert!(report.events.iter().any(|e| {
      e.stage == StageKind::TargetSpeaker
        && e.fallback == Some(FallbackReason::StageError(StageErrorKind::Inference))
    }));
  }

  #[test]
  fn vram_and_time_budgets_retain_first_pass_and_unload_stages() {
    // Case 1: Cumulative VRAM exceeded when unload_after=false triggers unload and retains output.
    let clock = Rc::new(Cell::new(0));
    let mut reg =
      StageRegistry::new([StageKind::Separator, StageKind::TargetSpeaker, StageKind::Aligner]);
    reg.register(spec(StageKind::Separator, UncertaintyReasons::OVERLAP, 100, 300, 0)).unwrap();
    reg.register(spec(StageKind::TargetSpeaker, UncertaintyReasons::OVERLAP, 100, 300, 1)).unwrap();
    reg.register(spec(StageKind::Aligner, UncertaintyReasons::OVERLAP, 100, 100, 2)).unwrap();

    let policy = QualityPolicy {
      budget: RetryBudget { max_total_time_ms: 1_000, max_vram_bytes: 500, max_calls: 10 },
      unload_after: false,
      ..Default::default()
    };
    let scheduler = RetryScheduler::new(policy, reg);
    let first_pass = sample_output("First pass stays");
    let flagged = [RetryInterval {
      start_ms: 0,
      end_ms: 1_000,
      reasons: UncertaintyReasons::OVERLAP,
      speakers: vec![0, 1],
    }];
    let mut sep = FakeStage::new(StageKind::Separator, Rc::clone(&clock));
    let mut ts = FakeStage::new(StageKind::TargetSpeaker, Rc::clone(&clock));
    let mut aligner = FakeStage::new(StageKind::Aligner, Rc::clone(&clock))
      .with_default(StageOutcome::Applied(sample_output("Overrun candidate")), 250);
    let mut ledger = SpanLedger::default();

    let report = {
      let mut refs: Vec<&mut dyn RetryStage> = vec![&mut sep, &mut ts, &mut aligner];
      let mut env = RunEnv {
        stages: &mut refs,
        ledger: &mut ledger,
        is_cancelled: &|| false,
        now_ms: &|| clock.get(),
      };
      scheduler.run(first_pass.clone(), 2_000, &flagged, &mut env).unwrap()
    };

    // Separator runs (300 <= 500); TargetSpeaker would hit 600 > 500 so Separator unloads and
    // TargetSpeaker never runs; Aligner (100 <= 500) then runs but exceeds its own 100 ms budget,
    // so its patch is discarded and Aligner unloads.
    assert_eq!(sep.calls.len(), 1);
    assert_eq!(sep.unload_count, 1);
    assert!(ts.calls.is_empty());
    assert_eq!(ts.unload_count, 0);
    assert_eq!(aligner.calls.len(), 1);
    assert_eq!(aligner.unload_count, 1);
    assert_eq!(report.output, first_pass);
    assert!(report.events.iter().any(|e| {
      e.stage == StageKind::TargetSpeaker && e.fallback == Some(FallbackReason::VramBudgetExceeded)
    }));
    assert!(report.events.iter().any(|e| {
      e.stage == StageKind::Aligner && e.fallback == Some(FallbackReason::TimeBudgetExceeded)
    }));

    // Case 2: Total wall-time budget exceeded mid-run aborts remaining calls and unloads.
    let clock2 = Rc::new(Cell::new(0));
    let mut reg2 = StageRegistry::new([StageKind::Separator]);
    reg2.register(spec(StageKind::Separator, UncertaintyReasons::OVERLAP, 100, 100, 0)).unwrap();
    let policy2 = QualityPolicy {
      budget: RetryBudget { max_total_time_ms: 120, max_vram_bytes: 500, max_calls: 10 },
      unload_after: false,
      ..Default::default()
    };
    let scheduler2 = RetryScheduler::new(policy2, reg2);
    let two_spans = [
      RetryInterval {
        start_ms: 0,
        end_ms: 500,
        reasons: UncertaintyReasons::OVERLAP,
        speakers: vec![0, 1],
      },
      RetryInterval {
        start_ms: 1_000,
        end_ms: 1_500,
        reasons: UncertaintyReasons::OVERLAP,
        speakers: vec![0, 1],
      },
    ];
    let mut sep2 = FakeStage::new(StageKind::Separator, Rc::clone(&clock2))
      .with_default(StageOutcome::Applied(sample_output("Too late")), 130);
    let mut ledger2 = SpanLedger::default();
    let report2 = {
      let mut refs: Vec<&mut dyn RetryStage> = vec![&mut sep2];
      let mut env = RunEnv {
        stages: &mut refs,
        ledger: &mut ledger2,
        is_cancelled: &|| false,
        now_ms: &|| clock2.get(),
      };
      scheduler2.run(first_pass.clone(), 2_000, &two_spans, &mut env).unwrap()
    };

    assert_eq!(sep2.calls.len(), 1);
    assert_eq!(sep2.unload_count, 1);
    assert_eq!(report2.output, first_pass);
    assert_eq!(report2.aborted, Some(FallbackReason::TimeBudgetExceeded));

    // Case 3: Call budget stops bounded execution and unloads.
    let clock3 = Rc::new(Cell::new(0));
    let mut reg3 = StageRegistry::new([StageKind::Separator]);
    reg3.register(spec(StageKind::Separator, UncertaintyReasons::OVERLAP, 50, 100, 0)).unwrap();
    let policy3 = QualityPolicy {
      budget: RetryBudget { max_total_time_ms: 1_000, max_vram_bytes: 500, max_calls: 1 },
      unload_after: false,
      ..Default::default()
    };
    let scheduler3 = RetryScheduler::new(policy3, reg3);
    let mut sep3 = FakeStage::new(StageKind::Separator, Rc::clone(&clock3));
    let mut ledger3 = SpanLedger::default();
    let report3 = {
      let mut refs: Vec<&mut dyn RetryStage> = vec![&mut sep3];
      let mut env = RunEnv {
        stages: &mut refs,
        ledger: &mut ledger3,
        is_cancelled: &|| false,
        now_ms: &|| clock3.get(),
      };
      scheduler3.run(first_pass.clone(), 2_000, &two_spans, &mut env).unwrap()
    };
    assert_eq!(sep3.calls.len(), 1);
    assert_eq!(sep3.unload_count, 1);
    assert_eq!(report3.aborted, Some(FallbackReason::CallBudgetExceeded));

    // Case 4: Stage declared max_time_ms larger than remaining total budget is never invoked.
    let clock4 = Rc::new(Cell::new(0));
    let mut reg4 = StageRegistry::new([StageKind::Separator, StageKind::Aligner]);
    reg4.register(spec(StageKind::Separator, UncertaintyReasons::OVERLAP, 300, 100, 0)).unwrap();
    reg4.register(spec(StageKind::Aligner, UncertaintyReasons::OVERLAP, 100, 100, 1)).unwrap();
    let policy4 = QualityPolicy {
      budget: RetryBudget { max_total_time_ms: 200, max_vram_bytes: 500, max_calls: 5 },
      ..Default::default()
    };
    let scheduler4 = RetryScheduler::new(policy4, reg4);
    let mut sep4 = FakeStage::new(StageKind::Separator, Rc::clone(&clock4));
    let mut aligner4 = FakeStage::new(StageKind::Aligner, Rc::clone(&clock4));
    let mut ledger4 = SpanLedger::default();
    let report4 = {
      let mut refs: Vec<&mut dyn RetryStage> = vec![&mut sep4, &mut aligner4];
      let mut env = RunEnv {
        stages: &mut refs,
        ledger: &mut ledger4,
        is_cancelled: &|| false,
        now_ms: &|| clock4.get(),
      };
      scheduler4.run(first_pass, 2_000, &flagged, &mut env).unwrap()
    };
    assert!(sep4.calls.is_empty());
    assert_eq!(aligner4.calls.len(), 1);
    assert_eq!(aligner4.unload_count, 1);
    assert!(report4.events.iter().any(|e| {
      e.stage == StageKind::Separator && e.fallback == Some(FallbackReason::TimeBudgetExceeded)
    }));
  }

  #[test]
  fn mid_run_cancellation_discards_partial_update_and_unloads() {
    let clock = Rc::new(Cell::new(0));
    let cancelled = Rc::new(Cell::new(false));
    let mut reg = StageRegistry::new([StageKind::Separator, StageKind::TargetSpeaker]);
    reg.register(spec(StageKind::Separator, UncertaintyReasons::OVERLAP, 100, 128, 0)).unwrap();
    reg.register(spec(StageKind::TargetSpeaker, UncertaintyReasons::OVERLAP, 100, 128, 1)).unwrap();

    let policy = QualityPolicy { unload_after: false, ..Default::default() };
    let scheduler = RetryScheduler::new(policy, reg);
    let first_pass = sample_output("Keep this intact");
    let flagged = [
      RetryInterval {
        start_ms: 0,
        end_ms: 1_000,
        reasons: UncertaintyReasons::OVERLAP,
        speakers: vec![0, 1],
      },
      RetryInterval {
        start_ms: 1_500,
        end_ms: 2_500,
        reasons: UncertaintyReasons::OVERLAP,
        speakers: vec![0, 1],
      },
    ];
    let mut sep = FakeStage::new(StageKind::Separator, Rc::clone(&clock))
      .with_default(StageOutcome::Applied(sample_output("Cancelled output")), 20)
      .cancel_on_call(Rc::clone(&cancelled), 1);
    let mut ts = FakeStage::new(StageKind::TargetSpeaker, Rc::clone(&clock));
    let mut ledger = SpanLedger::default();

    let report = {
      let mut refs: Vec<&mut dyn RetryStage> = vec![&mut sep, &mut ts];
      let mut env = RunEnv {
        stages: &mut refs,
        ledger: &mut ledger,
        is_cancelled: &|| cancelled.get(),
        now_ms: &|| clock.get(),
      };
      scheduler.run(first_pass.clone(), 3_000, &flagged, &mut env).unwrap()
    };

    assert_eq!(sep.calls.len(), 1);
    assert_eq!(sep.unload_count, 1);
    assert!(ts.calls.is_empty());
    assert_eq!(ts.unload_count, 0);
    assert_eq!(report.output, first_pass);
    assert_eq!(report.aborted, Some(FallbackReason::Cancelled));
    // A discarded mid-call cancellation is not recorded as covered in the ledger.
    let part = ledger.partition(StageKind::Separator, 0, 1_000);
    assert_eq!(part.uncovered, [(0, 1_000)]);
    assert!(part.duplicate.is_empty());
    assert!(report.events.iter().any(|e| {
      e.stage == StageKind::Separator
        && e.outcome == RetryOutcome::Unloaded
        && e.fallback == Some(FallbackReason::Cancelled)
    }));

    // Pre-cancelled run invokes and loads nothing while retaining unmodified first-pass output.
    let pre = {
      let mut refs: Vec<&mut dyn RetryStage> = vec![&mut sep, &mut ts];
      let mut env = RunEnv {
        stages: &mut refs,
        ledger: &mut ledger,
        is_cancelled: &|| true,
        now_ms: &|| clock.get(),
      };
      scheduler.run(first_pass.clone(), 3_000, &flagged, &mut env).unwrap()
    };
    assert_eq!(pre.calls, 0);
    assert_eq!(pre.output, first_pass);
    assert_eq!(pre.aborted, Some(FallbackReason::Cancelled));
    assert_eq!(sep.unload_count, 1);
    assert_eq!(ts.unload_count, 0);
  }

  #[test]
  fn empty_audio_missing_stage_impl_and_duplicate_stage_instances_are_handled() {
    let clock = Rc::new(Cell::new(0));
    let mut reg = StageRegistry::new([StageKind::Separator, StageKind::TargetSpeaker]);
    reg.register(spec(StageKind::Separator, UncertaintyReasons::OVERLAP, 100, 100, 0)).unwrap();
    reg.register(spec(StageKind::TargetSpeaker, UncertaintyReasons::OVERLAP, 100, 100, 1)).unwrap();

    let full = RetryScheduler::new(
      QualityPolicy { mode: RetryMode::Full, ..Default::default() },
      reg.clone(),
    );
    let mut ledger = SpanLedger::default();
    let mut sep_a = FakeStage::new(StageKind::Separator, Rc::clone(&clock));
    let mut sep_b = FakeStage::new(StageKind::Separator, Rc::clone(&clock));

    // Zero-length audio in Full mode performs zero calls.
    let empty_report = {
      let mut refs: Vec<&mut dyn RetryStage> = vec![&mut sep_a];
      let mut env = RunEnv {
        stages: &mut refs,
        ledger: &mut ledger,
        is_cancelled: &|| false,
        now_ms: &|| clock.get(),
      };
      full.run(sample_output(""), 0, &[], &mut env).unwrap()
    };
    assert_eq!(empty_report.calls, 0);
    assert!(empty_report.events.is_empty());

    // Duplicate stage instances fail fast before execution.
    let dup_err = {
      let mut refs: Vec<&mut dyn RetryStage> = vec![&mut sep_a, &mut sep_b];
      let mut env = RunEnv {
        stages: &mut refs,
        ledger: &mut ledger,
        is_cancelled: &|| false,
        now_ms: &|| clock.get(),
      };
      full.run(sample_output("hi"), 1_000, &[], &mut env)
    };
    assert_eq!(dup_err, Err(RegistryError::DuplicateStage(StageKind::Separator)));

    // Missing registered stage implementation falls back deterministically without panicking.
    let missing_report = {
      let mut refs: Vec<&mut dyn RetryStage> = vec![&mut sep_a];
      let mut env = RunEnv {
        stages: &mut refs,
        ledger: &mut ledger,
        is_cancelled: &|| false,
        now_ms: &|| clock.get(),
      };
      full.run(sample_output("hi"), 1_000, &[], &mut env).unwrap()
    };
    assert_eq!(missing_report.calls, 1);
    assert!(missing_report.events.iter().any(|e| {
      e.stage == StageKind::TargetSpeaker && e.fallback == Some(FallbackReason::WeightsUnavailable)
    }));
  }

  #[test]
  fn trace_logs_contain_metadata_only_and_never_audio_or_dialogue_text() {
    let clock = Rc::new(Cell::new(0));
    let mut reg = StageRegistry::new([StageKind::Separator]);
    reg.register(spec(StageKind::Separator, UncertaintyReasons::WEAK_TIMING, 100, 128, 0)).unwrap();
    let policy = QualityPolicy { channel: ChannelLabel::AutoCenter, ..Default::default() };
    let scheduler = RetryScheduler::new(policy, reg);

    let secret = "CONFIDENTIAL_DIALOGUE_CANARY_98273";
    let first_pass = PassOutput {
      transcript: Transcript {
        text: secret.into(),
        tokens: vec![
          Token { id: 0, piece: format!("▁{secret}"), start_ms: 0 },
          Token { id: 1, piece: "▁second".into(), start_ms: 0 },
        ],
        ..Default::default()
      },
      turns: vec![Turn { speaker: 0, start_ms: 0, end_ms: 1_000 }],
    };
    let mut sep = FakeStage::new(StageKind::Separator, Rc::clone(&clock))
      .with_default(StageOutcome::Failed(StageErrorKind::OutOfMemory), 10);
    let mut ledger = SpanLedger::default();

    let report = {
      let mut refs: Vec<&mut dyn RetryStage> = vec![&mut sep];
      let mut env = RunEnv {
        stages: &mut refs,
        ledger: &mut ledger,
        is_cancelled: &|| false,
        now_ms: &|| clock.get(),
      };
      scheduler.run_from_transcript(first_pass, 1_000, &mut env).unwrap()
    };
    let log = report.format_log();

    assert!(log.contains("stage=separator"));
    assert!(log.contains("channel=auto-center"));
    // Words sharing start_ms=0 span WORD_MS (1000 ms) in `words.rs`, clamped to audio_ms=1000.
    assert!(log.contains("span=0..1000ms"), "{log}");
    assert!(log.contains("fallback=stage_error:out_of_memory"));
    assert!(!log.contains(secret));
    assert!(!log.contains("second"));
    assert!(!log.contains("pcm"));
    assert!(!log.contains("0.0"));

    // All closed stage error tags format deterministically as short non-sensitive tokens.
    let tags: Vec<String> = [
      StageErrorKind::Inference,
      StageErrorKind::Timeout,
      StageErrorKind::InvalidInput,
      StageErrorKind::OutOfMemory,
      StageErrorKind::Internal,
    ]
    .into_iter()
    .map(|kind| FallbackReason::StageError(kind).to_string())
    .collect();
    assert_eq!(
      tags,
      [
        "stage_error:inference",
        "stage_error:timeout",
        "stage_error:invalid_input",
        "stage_error:out_of_memory",
        "stage_error:internal",
      ]
    );
  }
}
