// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Multi-channel selection: downmix, labeled `FRONT_CENTER`, or auto-center with fallback to mix.

use std::f32::consts::TAU;
use std::ops::Range;

use anyhow::{Result, bail};
use symphonia::core::audio::{ChannelLabel, Channels, Position};

#[cfg(test)]
use super::RATE;

const SILENCE_FLOOR: f32 = 1e-4;
const ENTER_SPEECH_FLOOR: f32 = 0.015;
const EXIT_SPEECH_FLOOR: f32 = 0.008;
const ENTER_SPEECH_RATIO: f32 = 0.30;
const EXIT_SPEECH_RATIO: f32 = 0.20;
const ENTER_REL_RATIO: f32 = 0.70;
const EXIT_REL_RATIO: f32 = 0.45;
const CENTER_QUIET_FLOOR: f32 = 0.008;
const HANGOVER_WINDOWS: usize = 1;
const WHOLE_FALLBACK_FRACTION: f32 = 0.60;
const SHORT_REPLY_MAX_MS: usize = 800;

/// How multi-channel audio is reduced to mono before resampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChannelMode {
  /// Average all channels (existing default behavior).
  #[default]
  Mix,
  /// Select the labeled `FRONT_CENTER` channel when present and non-silent, else fall back to
  /// `Mix`.
  Center,
  /// Compare labeled `FRONT_CENTER` against `Mix` in level-matched speech-band windows and fall
  /// back to `Mix` for flagged windows or the whole track when dialogue is missing from center.
  AutoCenter,
}

impl ChannelMode {
  /// Stable snake/kebab string label for JSON metadata and logs.
  pub fn as_str(self) -> &'static str {
    match self {
      Self::Mix => "mix",
      Self::Center => "center",
      Self::AutoCenter => "auto-center",
    }
  }
}

/// Which channel source produced the returned mono PCM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectedSource {
  /// Single-channel input passed through untouched.
  MonoPassthrough,
  /// Full-track downmix across all channels.
  Mix,
  /// Labeled `FRONT_CENTER` channel.
  FrontCenter,
  /// Mostly `FRONT_CENTER`, with flagged windows switched to level-matched `Mix`.
  HybridCenterMix,
}

impl SelectedSource {
  /// Stable string label for JSON metadata.
  pub fn as_str(self) -> &'static str {
    match self {
      Self::MonoPassthrough => "mono_passthrough",
      Self::Mix => "mix",
      Self::FrontCenter => "center",
      Self::HybridCenterMix => "hybrid_center_mix",
    }
  }
}

/// Why a center-based selection fell back to `Mix` (fully or per window).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackReason {
  /// The layout has no labeled `FRONT_CENTER` channel (e.g. stereo or quad).
  NoFrontCenter,
  /// The layout is empty, discrete, ambisonic, ambiguous, or changed mid-stream.
  UnknownLayout,
  /// The labeled `FRONT_CENTER` channel is silent while the mix has speech-band energy.
  SilentCenter,
  /// Off-axis speech-band energy appears in non-center channels without matching center energy.
  OffAxisDialogue,
  /// A brief reply in non-center channels appears missing from `FRONT_CENTER`.
  ShortReplyMissing,
}

impl FallbackReason {
  /// Stable snake_case string label for JSON metadata.
  pub fn as_str(self) -> &'static str {
    match self {
      Self::NoFrontCenter => "no_front_center",
      Self::UnknownLayout => "unknown_layout",
      Self::SilentCenter => "silent_center",
      Self::OffAxisDialogue => "off_axis_dialogue",
      Self::ShortReplyMissing => "short_reply_missing",
    }
  }
}

/// Structured channel-selection metadata (contains no audio samples or transcript text).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChannelSelection {
  pub mode: ChannelMode,
  pub selected_source: SelectedSource,
  pub fallback_reason: Option<FallbackReason>,
  /// Summary of the decoded channel layout (e.g. `[FL,FR,FC,LFE1,SL,SR]` or `discrete(6)`).
  #[cfg(test)]
  pub layout: String,
  #[cfg(test)]
  pub channel_count: usize,
  /// Source sample rate in Hz before resampling to 16 kHz.
  pub sample_rate: usize,
  /// Number of analysis windows switched from `FRONT_CENTER` to `Mix`.
  pub fallback_windows: usize,
  /// Number of contiguous fallback spans (deduplicated boundaries).
  pub fallback_spans: usize,
  /// Whether the whole recording fell back to `Mix`.
  pub whole_track_fallback: bool,
}

impl ChannelSelection {
  /// A short log note when `AutoCenter` recovered anything from `Mix`, with its retry counts;
  /// `None` when nothing fell back or the mode wasn't `AutoCenter`. Internal: it changes no
  /// response body.
  pub fn fallback_note(&self) -> Option<String> {
    if self.mode != ChannelMode::AutoCenter {
      return None;
    }
    let reason = self.fallback_reason?;
    Some(format!(
      "auto-center fallback ({reason}): {} window(s) in {} span(s), whole track: {}",
      self.fallback_windows, self.fallback_spans, self.whole_track_fallback
    ))
  }
}

impl std::fmt::Display for FallbackReason {
  fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
    f.write_str(match self {
      FallbackReason::NoFrontCenter => "no front center",
      FallbackReason::UnknownLayout => "unknown layout",
      FallbackReason::SilentCenter => "silent center",
      FallbackReason::OffAxisDialogue => "off-axis dialogue",
      FallbackReason::ShortReplyMissing => "short reply missing",
    })
  }
}

/// Valid combinations of source, fallback reason, window/span counts, and whole-track flag.
enum Selection {
  Mono,
  Mix,
  Center,
  WholeMix { reason: FallbackReason, windows: usize, spans: usize },
  Hybrid { reason: FallbackReason, windows: usize, spans: usize },
}

impl Selection {
  fn into_metadata(
    self,
    mode: ChannelMode,
    #[cfg(test)] layout: String,
    #[cfg(test)] channel_count: usize,
    sample_rate: usize,
  ) -> ChannelSelection {
    let (selected_source, fallback_reason, fallback_windows, fallback_spans, whole_track_fallback) =
      match self {
        Self::Mono => (SelectedSource::MonoPassthrough, None, 0, 0, false),
        Self::Mix => (SelectedSource::Mix, None, 0, 0, false),
        Self::Center => (SelectedSource::FrontCenter, None, 0, 0, false),
        Self::WholeMix { reason, windows, spans } => {
          (SelectedSource::Mix, Some(reason), windows, spans, true)
        }
        Self::Hybrid { reason, windows, spans } => {
          (SelectedSource::HybridCenterMix, Some(reason), windows, spans, false)
        }
      };
    ChannelSelection {
      mode,
      selected_source,
      fallback_reason,
      #[cfg(test)]
      layout,
      #[cfg(test)]
      channel_count,
      sample_rate,
      fallback_windows,
      fallback_spans,
      whole_track_fallback,
    }
  }
}

/// Selected mono PCM and structured selection metadata (tests also retain comparison `Mix` PCM).
#[derive(Debug, Clone)]
pub struct SelectedAudio {
  pub pcm: Vec<f32>,
  #[cfg(test)]
  pub mix_pcm: Option<Vec<f32>>,
  pub selection: ChannelSelection,
}

enum CenterLookup {
  Index(usize),
  NoFrontCenter,
  UnknownLayout,
}

/// Wraps caller-prepared 16 kHz mono samples without modifying any sample value.
#[cfg(test)]
pub fn passthrough_mono_16k(pcm: Vec<f32>) -> SelectedAudio {
  SelectedAudio {
    pcm,
    mix_pcm: None,
    selection: Selection::Mono.into_metadata(
      ChannelMode::Mix,
      layout_summary(&Channels::Positioned(Position::FRONT_CENTER)),
      1,
      RATE,
    ),
  }
}

/// Validates `channels` and returns the labeled `FRONT_CENTER` index without guessing by position.
fn locate_front_center(channels: &Channels) -> CenterLookup {
  match channels {
    Channels::Positioned(pos) => {
      if pos.is_empty() {
        return CenterLookup::UnknownLayout;
      }
      if !pos.contains(Position::FRONT_CENTER) {
        return CenterLookup::NoFrontCenter;
      }
      let idx = (pos.bits() & (Position::FRONT_CENTER.bits() - 1)).count_ones() as usize;
      CenterLookup::Index(idx)
    }
    Channels::Custom(labels) => {
      if labels.is_empty() {
        return CenterLookup::UnknownLayout;
      }
      let mut all_positioned = true;
      let mut center_idx = None;
      for (i, label) in labels.iter().enumerate() {
        match label {
          ChannelLabel::Positioned(pos) if pos.bits().count_ones() != 1 => {
            return CenterLookup::UnknownLayout;
          }
          ChannelLabel::Positioned(pos) if *pos == Position::FRONT_CENTER => {
            if center_idx.is_some() {
              return CenterLookup::UnknownLayout;
            }
            center_idx = Some(i);
          }
          ChannelLabel::Positioned(_) => {}
          _ => all_positioned = false,
        }
      }
      match center_idx {
        Some(idx) => CenterLookup::Index(idx),
        None if all_positioned => CenterLookup::NoFrontCenter,
        None => CenterLookup::UnknownLayout,
      }
    }
    Channels::Discrete(_) | Channels::Ambisonic(_) | Channels::None => CenterLookup::UnknownLayout,
    _ => CenterLookup::UnknownLayout,
  }
}

#[cfg(test)]
fn layout_summary(channels: &Channels) -> String {
  match channels {
    Channels::Positioned(pos) => pos.to_string(),
    Channels::Discrete(n) => format!("discrete({n})"),
    Channels::Ambisonic(order) => format!("ambisonic({order})"),
    Channels::Custom(_) => channels.to_string(),
    Channels::None => "none".into(),
    _ => "unknown".into(),
  }
}

fn sanitize(sample: f32) -> f32 {
  if sample.is_finite() { sample.clamp(-1.0, 1.0) } else { 0.0 }
}

fn sanitize_in_place(samples: &mut [f32]) {
  for s in samples {
    *s = sanitize(*s);
  }
}

/// Builds a [`ChannelSelection`] while compiling `layout` and `channel_count` only in tests.
fn make_selection(
  sel: Selection,
  mode: ChannelMode,
  channels: &Channels,
  #[cfg_attr(not(test), allow(unused_variables))] channel_count: usize,
  sample_rate: usize,
) -> ChannelSelection {
  #[cfg(test)]
  let out = sel.into_metadata(mode, layout_summary(channels), channel_count, sample_rate);
  #[cfg(not(test))]
  let out = {
    let _ = channels;
    sel.into_metadata(mode, sample_rate)
  };
  out
}

/// Streaming packet-by-packet accumulator for multi-channel audio: extracts only `center` (when
/// `mode` needs it and the layout has a unique labeled `FRONT_CENTER`) and `mix`, discarding each
/// decoded interleaved packet buffer immediately.
pub(super) struct MultiAccum {
  mode: ChannelMode,
  sample_rate: usize,
  layout: Option<Channels>,
  channel_count: usize,
  layout_changed: bool,
  center_idx: Option<usize>,
  center: Option<Vec<f32>>,
  mix: Vec<f32>,
  frames: usize,
}

impl MultiAccum {
  pub(super) fn new(mode: ChannelMode, sample_rate: usize) -> Self {
    Self {
      mode,
      sample_rate,
      layout: None,
      channel_count: 0,
      layout_changed: false,
      center_idx: None,
      center: None,
      mix: Vec::new(),
      frames: 0,
    }
  }

  pub(super) fn frames(&self) -> usize {
    self.frames
  }

  #[cfg(test)]
  pub(super) fn has_center_buf(&self) -> bool {
    self.center.is_some()
  }

  pub(super) fn push_packet(&mut self, frame: &[f32], packet_channels: &Channels) -> Result<()> {
    let count = packet_channels.count();
    if count == 0 {
      return Ok(());
    }
    if !frame.len().is_multiple_of(count) {
      bail!("interleaved buffer length {} is not divisible by {count}", frame.len());
    }
    match &mut self.layout {
      None => {
        self.channel_count = count;
        if count > 1
          && self.mode != ChannelMode::Mix
          && let CenterLookup::Index(idx) = locate_front_center(packet_channels)
          && idx < count
        {
          self.center_idx = Some(idx);
          self.center = Some(Vec::new());
        }
        self.layout = Some(packet_channels.clone());
      }
      Some(_) if self.channel_count != count => {
        bail!("audio channel count changed mid-stream from {} to {count}", self.channel_count);
      }
      Some(existing) if *existing != *packet_channels => {
        // Channel labels changed mid-stream; stop trusting positional labels and drop `center`.
        *existing = Channels::None;
        self.layout_changed = true;
        self.center_idx = None;
        self.center = None;
      }
      Some(_) => {}
    }

    let packet_frames = frame.len() / count;
    if packet_frames == 0 {
      return Ok(());
    }
    self.frames = self.frames.saturating_add(packet_frames);
    if count == 1 {
      // Single-channel input passes through bit-for-bit untouched unless labels change later.
      self.mix.extend_from_slice(frame);
      return Ok(());
    }
    self.mix.reserve(packet_frames);
    let denom = count as f32;
    if let (Some(idx), Some(center)) = (self.center_idx, self.center.as_mut()) {
      center.reserve(packet_frames);
      for f in frame.chunks_exact(count) {
        let mut sum = 0.0f32;
        let mut c = 0.0f32;
        for (i, &s) in f.iter().enumerate() {
          let s = sanitize(s);
          if i == idx {
            c = s;
          }
          sum += s;
        }
        center.push(c);
        self.mix.push((sum / denom).clamp(-1.0, 1.0));
      }
    } else {
      for f in frame.chunks_exact(count) {
        let sum: f32 = f.iter().copied().map(sanitize).sum();
        self.mix.push((sum / denom).clamp(-1.0, 1.0));
      }
    }
    Ok(())
  }

  pub(super) fn finish(mut self) -> Result<SelectedAudio> {
    if self.sample_rate == 0 {
      bail!("sample rate must be positive");
    }
    let mode = self.mode;
    let sample_rate = self.sample_rate;
    let channel_count = self.channel_count;
    let Some(layout_ref) = self.layout else {
      let sel = if mode != ChannelMode::Mix {
        Selection::WholeMix { reason: FallbackReason::UnknownLayout, windows: 0, spans: 0 }
      } else {
        Selection::Mix
      };
      return Ok(SelectedAudio {
        pcm: Vec::new(),
        #[cfg(test)]
        mix_pcm: None,
        selection: make_selection(sel, mode, &Channels::None, 0, sample_rate),
      });
    };
    let finish = |pcm, sel: Selection| {
      Ok(SelectedAudio {
        pcm,
        #[cfg(test)]
        mix_pcm: None,
        selection: make_selection(sel, mode, &layout_ref, channel_count, sample_rate),
      })
    };
    if self.frames == 0 {
      let sel =
        if channel_count == 1 && !self.layout_changed { Selection::Mono } else { Selection::Mix };
      return finish(Vec::new(), sel);
    }
    if channel_count == 1 && !self.layout_changed {
      return finish(self.mix, Selection::Mono);
    }
    if self.layout_changed {
      if channel_count == 1 {
        sanitize_in_place(&mut self.mix);
      }
      let sel = if mode == ChannelMode::Mix {
        Selection::Mix
      } else {
        Selection::WholeMix { reason: FallbackReason::UnknownLayout, windows: 0, spans: 0 }
      };
      return finish(self.mix, sel);
    }
    if mode == ChannelMode::Mix {
      return finish(self.mix, Selection::Mix);
    }
    if let Some(center) = self.center {
      if mode == ChannelMode::AutoCenter {
        return auto_center_owned(center, self.mix, &layout_ref, sample_rate);
      }
      if rms(&center) < SILENCE_FLOOR && rms(&self.mix) >= SILENCE_FLOOR {
        return finish(
          self.mix,
          Selection::WholeMix { reason: FallbackReason::SilentCenter, windows: 0, spans: 0 },
        );
      }
      return finish(center, Selection::Center);
    }
    let reason = match locate_front_center(&layout_ref) {
      CenterLookup::NoFrontCenter => FallbackReason::NoFrontCenter,
      _ => FallbackReason::UnknownLayout,
    };
    finish(self.mix, Selection::WholeMix { reason, windows: 0, spans: 0 })
  }
}

#[cfg(test)]
fn mix_interleaved(interleaved: &[f32], channels: usize) -> Vec<f32> {
  if channels == 0 {
    return Vec::new();
  }
  if channels == 1 {
    return interleaved.to_vec();
  }
  interleaved
    .chunks_exact(channels)
    .map(|f| (f.iter().copied().map(sanitize).sum::<f32>() / channels as f32).clamp(-1.0, 1.0))
    .collect()
}

#[cfg(test)]
fn extract_channel(interleaved: &[f32], channels: usize, idx: usize) -> Vec<f32> {
  interleaved.chunks_exact(channels).map(|f| f.get(idx).copied().map_or(0.0, sanitize)).collect()
}

pub(super) fn rms(samples: &[f32]) -> f32 {
  if samples.is_empty() {
    return 0.0;
  }
  let energy: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
  (energy / samples.len() as f64).sqrt() as f32
}

/// Selects a mono track from `interleaved` samples according to `mode` and the labeled `channels`.
/// Single-channel input passes through bit-for-bit untouched.
#[cfg(test)]
pub fn select_channels(
  interleaved: &[f32],
  channels: &Channels,
  sample_rate: usize,
  mode: ChannelMode,
) -> Result<SelectedAudio> {
  let keep_mix = mode == ChannelMode::AutoCenter;
  if sample_rate == 0 {
    bail!("sample rate must be positive");
  }
  let channel_count = channels.count();
  let finish = |pcm, mix_pcm, sel: Selection| {
    Ok(SelectedAudio {
      pcm,
      mix_pcm,
      selection: make_selection(sel, mode, channels, channel_count, sample_rate),
    })
  };
  if channel_count == 0 || interleaved.is_empty() {
    let sel = if channel_count == 1 {
      Selection::Mono
    } else if channel_count == 0 && mode != ChannelMode::Mix {
      Selection::WholeMix { reason: FallbackReason::UnknownLayout, windows: 0, spans: 0 }
    } else {
      Selection::Mix
    };
    return finish(Vec::new(), keep_mix.then(Vec::new), sel);
  }
  if !interleaved.len().is_multiple_of(channel_count) {
    bail!("interleaved buffer length {} is not divisible by {channel_count}", interleaved.len());
  }

  if channel_count == 1 {
    return finish(interleaved.to_vec(), keep_mix.then(|| interleaved.to_vec()), Selection::Mono);
  }

  let mix = mix_interleaved(interleaved, channel_count);
  if mode == ChannelMode::Mix {
    return finish(mix, None, Selection::Mix);
  }

  let center_idx = match locate_front_center(channels) {
    CenterLookup::Index(idx) if idx < channel_count => idx,
    CenterLookup::NoFrontCenter => {
      let mix_pcm = keep_mix.then(|| mix.clone());
      return finish(
        mix,
        mix_pcm,
        Selection::WholeMix { reason: FallbackReason::NoFrontCenter, windows: 0, spans: 0 },
      );
    }
    _ => {
      let mix_pcm = keep_mix.then(|| mix.clone());
      return finish(
        mix,
        mix_pcm,
        Selection::WholeMix { reason: FallbackReason::UnknownLayout, windows: 0, spans: 0 },
      );
    }
  };

  let center = extract_channel(interleaved, channel_count, center_idx);
  if mode == ChannelMode::AutoCenter {
    let saved_mix = mix.clone();
    let mut selected = auto_center_owned(center, mix, channels, sample_rate)?;
    selected.mix_pcm = Some(saved_mix);
    return Ok(selected);
  }

  if rms(&center) < SILENCE_FLOOR && rms(&mix) >= SILENCE_FLOOR {
    return finish(
      mix,
      None,
      Selection::WholeMix { reason: FallbackReason::SilentCenter, windows: 0, spans: 0 },
    );
  }

  finish(center, None, Selection::Center)
}

/// Cascaded 2-pole high-pass (300 Hz) and 2-pole low-pass (3400 Hz) speech-band filter.
struct SpeechBand {
  alpha_hp: f32,
  alpha_lp: f32,
  hp1_x: f32,
  hp1_y: f32,
  hp2_x: f32,
  hp2_y: f32,
  lp1_y: f32,
  lp2_y: f32,
}

impl SpeechBand {
  fn new(sample_rate: usize) -> Self {
    let dt = 1.0 / sample_rate as f32;
    let rc_hp = 1.0 / (TAU * 300.0);
    let rc_lp = 1.0 / (TAU * 3400.0);
    Self {
      alpha_hp: rc_hp / (rc_hp + dt),
      alpha_lp: dt / (rc_lp + dt),
      hp1_x: 0.0,
      hp1_y: 0.0,
      hp2_x: 0.0,
      hp2_y: 0.0,
      lp1_y: 0.0,
      lp2_y: 0.0,
    }
  }

  fn step(&mut self, x: f32) -> f32 {
    let y1 = self.alpha_hp * (self.hp1_y + x - self.hp1_x);
    self.hp1_x = x;
    self.hp1_y = y1;
    let y2 = self.alpha_hp * (self.hp2_y + y1 - self.hp2_x);
    self.hp2_x = y1;
    self.hp2_y = y2;
    self.lp1_y += self.alpha_lp * (y2 - self.lp1_y);
    self.lp2_y += self.alpha_lp * (self.lp1_y - self.lp2_y);
    self.lp2_y
  }
}

struct WindowStats {
  range: Range<usize>,
  center_sb: f32,
  mix_sb: f32,
  mix_ratio: f32,
  residual_sb: f32,
  residual_perp_sb: f32,
  residual_ratio: f32,
}

/// Compares labeled `FRONT_CENTER` against `Mix` across level-matched 100 ms speech-band windows
/// with hysteresis, falling back to `Mix` for the whole track or flagged spans while preserving
/// exact sample timing and deduplicating contiguous span boundaries.
#[cfg(test)]
pub fn select_auto_center(
  center: &[f32],
  mix: &[f32],
  channels: &Channels,
  sample_rate: usize,
) -> Result<SelectedAudio> {
  if sample_rate == 0 {
    bail!("sample rate must be positive");
  }
  if center.len() != mix.len() {
    bail!("center length {} does not match mix length {}", center.len(), mix.len());
  }
  let mut saved_mix = mix.to_vec();
  if channels.count() != 1 {
    sanitize_in_place(&mut saved_mix);
  }
  let mut selected = auto_center_owned(center.to_vec(), mix.to_vec(), channels, sample_rate)?;
  selected.mix_pcm = Some(saved_mix);
  Ok(selected)
}

pub(super) fn auto_center_owned(
  mut center: Vec<f32>,
  mut mix: Vec<f32>,
  channels: &Channels,
  sample_rate: usize,
) -> Result<SelectedAudio> {
  if sample_rate == 0 {
    bail!("sample rate must be positive");
  }
  if center.len() != mix.len() {
    bail!("center length {} does not match mix length {}", center.len(), mix.len());
  }

  let channel_count = channels.count();
  let finish = |pcm, sel: Selection| SelectedAudio {
    pcm,
    #[cfg(test)]
    mix_pcm: None,
    selection: make_selection(sel, ChannelMode::AutoCenter, channels, channel_count, sample_rate),
  };

  if channel_count == 1 {
    return Ok(finish(center, Selection::Mono));
  }
  match locate_front_center(channels) {
    CenterLookup::Index(idx) if idx < channel_count => {}
    CenterLookup::NoFrontCenter => {
      sanitize_in_place(&mut mix);
      return Ok(finish(
        mix,
        Selection::WholeMix { reason: FallbackReason::NoFrontCenter, windows: 0, spans: 0 },
      ));
    }
    _ => {
      sanitize_in_place(&mut mix);
      return Ok(finish(
        mix,
        Selection::WholeMix { reason: FallbackReason::UnknownLayout, windows: 0, spans: 0 },
      ));
    }
  }
  if center.is_empty() {
    return Ok(finish(Vec::new(), Selection::Center));
  }

  let win = (sample_rate / 10).max(1);
  let scale = channel_count as f32;
  let mut cen_bp = SpeechBand::new(sample_rate);
  let mut mix_bp = SpeechBand::new(sample_rate);
  let mut res_bp = SpeechBand::new(sample_rate);
  let mut windows = Vec::with_capacity(center.len().div_ceil(win));
  let mut center_full_e = 0.0f64;

  for start in (0..center.len()).step_by(win) {
    let end = (start + win).min(center.len());
    let len = (end - start) as f64;
    let (mut c_sb, mut m_sb, mut m_full, mut r_sb, mut r_full, mut cr_dot) =
      (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0);
    for i in start..end {
      let c = sanitize(center[i]);
      let m = sanitize(mix[i]);
      center[i] = c;
      mix[i] = m;
      let r = m * scale - c;
      let cs = cen_bp.step(c) as f64;
      let ms = mix_bp.step(m) as f64;
      let rs = res_bp.step(r) as f64;
      center_full_e += (c as f64) * (c as f64);
      c_sb += cs * cs;
      m_sb += ms * ms;
      m_full += (m as f64) * (m as f64);
      r_sb += rs * rs;
      r_full += (r as f64) * (r as f64);
      cr_dot += cs * rs;
    }
    let m_full_rms = (m_full / len).sqrt() as f32;
    let m_sb_rms = (m_sb / len).sqrt() as f32;
    let r_full_rms = (r_full / len).sqrt() as f32;
    let r_sb_rms = (r_sb / len).sqrt() as f32;
    // Project out non-negative correlated center bleed/reverb so shared center energy in the
    // non-center sum does not trigger false off-axis fallbacks.
    let bleed_gain = if c_sb > 1e-12 { (cr_dot / c_sb).max(0.0) } else { 0.0 };
    let r_perp_e = (r_sb - 2.0 * bleed_gain * cr_dot + bleed_gain * bleed_gain * c_sb).max(0.0);
    windows.push(WindowStats {
      range: start..end,
      center_sb: (c_sb / len).sqrt() as f32,
      mix_sb: m_sb_rms,
      mix_ratio: if m_full_rms > SILENCE_FLOOR { m_sb_rms / m_full_rms } else { 0.0 },
      residual_sb: r_sb_rms,
      residual_perp_sb: (r_perp_e / len).sqrt() as f32,
      residual_ratio: if r_full_rms > SILENCE_FLOOR { r_sb_rms / r_full_rms } else { 0.0 },
    });
  }

  let center_full_rms = (center_full_e / center.len() as f64).sqrt() as f32;
  let mix_has_speech = windows
    .iter()
    .any(|w| w.mix_sb * scale > ENTER_SPEECH_FLOOR && w.mix_ratio >= ENTER_SPEECH_RATIO);
  if center_full_rms < SILENCE_FLOOR {
    if mix_has_speech {
      return Ok(finish(
        mix,
        Selection::WholeMix {
          reason: FallbackReason::SilentCenter,
          windows: windows.len(),
          spans: 1,
        },
      ));
    }
    return Ok(finish(center, Selection::Center));
  }

  // Hysteresis scan across 100 ms windows. Normalize the orthogonal residual by sqrt(N - 1) so
  // summing N - 1 non-center channels compares on a per-channel RMS basis against center.
  let res_norm = (scale - 1.0).max(1.0).sqrt();
  let mut flagged = vec![false; windows.len()];
  let mut in_fallback = false;
  let mut quiet_streak = 0usize;
  for (i, w) in windows.iter().enumerate() {
    let r_rel = w.residual_perp_sb / res_norm;
    let enter = w.residual_perp_sb > ENTER_SPEECH_FLOOR
      && w.residual_ratio >= ENTER_SPEECH_RATIO
      && (w.center_sb < CENTER_QUIET_FLOOR || r_rel >= ENTER_REL_RATIO * w.center_sb);
    let stay = w.residual_perp_sb > EXIT_SPEECH_FLOOR
      && w.residual_ratio >= EXIT_SPEECH_RATIO
      && (w.center_sb < CENTER_QUIET_FLOOR || r_rel >= EXIT_REL_RATIO * w.center_sb);
    if !in_fallback {
      if enter {
        flagged[i] = true;
        in_fallback = true;
        quiet_streak = 0;
      }
    } else if stay {
      flagged[i] = true;
      quiet_streak = 0;
    } else if quiet_streak < HANGOVER_WINDOWS {
      flagged[i] = true;
      quiet_streak += 1;
    } else {
      in_fallback = false;
    }
  }

  // Merge contiguous flagged windows into deduplicated sample spans.
  let mut spans: Vec<Range<usize>> = Vec::new();
  let mut fallback_windows = 0usize;
  for (w, &is_flagged) in windows.iter().zip(&flagged) {
    if !is_flagged {
      continue;
    }
    fallback_windows += 1;
    match spans.last_mut() {
      Some(last) if last.end >= w.range.start => last.end = w.range.end,
      _ => spans.push(w.range.clone()),
    }
  }

  if spans.is_empty() {
    return Ok(finish(center, Selection::Center));
  }

  let active_windows = windows
    .iter()
    .filter(|w| w.center_sb > EXIT_SPEECH_FLOOR || w.residual_sb > EXIT_SPEECH_FLOOR)
    .count()
    .max(1);
  if fallback_windows as f32 / active_windows as f32 >= WHOLE_FALLBACK_FRACTION {
    return Ok(finish(
      mix,
      Selection::WholeMix {
        reason: FallbackReason::OffAxisDialogue,
        windows: fallback_windows,
        spans: spans.len(),
      },
    ));
  }

  // Estimate level-matching gain from center-dominant windows so spliced mix spans match center.
  let (mut cen_sum, mut mix_sum) = (0.0f64, 0.0f64);
  for (w, &is_flagged) in windows.iter().zip(&flagged) {
    if !is_flagged && w.center_sb > ENTER_SPEECH_FLOOR && w.mix_sb > SILENCE_FLOOR {
      cen_sum += w.center_sb as f64;
      mix_sum += w.mix_sb as f64;
    }
  }
  let gain = if mix_sum > 0.0 { ((cen_sum / mix_sum) as f32).clamp(1.0, scale) } else { 1.0 };

  for span in &spans {
    for i in span.clone() {
      center[i] = (mix[i] * gain).clamp(-1.0, 1.0);
    }
  }

  let max_span_ms =
    spans.iter().map(|r| r.len().saturating_mul(1000) / sample_rate).max().unwrap_or(0);
  let reason = if max_span_ms <= SHORT_REPLY_MAX_MS {
    FallbackReason::ShortReplyMissing
  } else {
    FallbackReason::OffAxisDialogue
  };

  Ok(finish(center, Selection::Hybrid { reason, windows: fallback_windows, spans: spans.len() }))
}
