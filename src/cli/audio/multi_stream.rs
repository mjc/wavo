// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Streaming decoder for multichannel 16 kHz PCM16 LE WAV uploads, with a private auto-cleaned
//! candidate spool so `channel=center` and `channel=auto-center` never hold the whole track in RAM.

use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::ops::{ControlFlow, Range};
#[cfg(not(unix))]
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use symphonia::core::audio::{Channels, Position};

use super::channels::{
  AutoCenterAnalyzer, AutoCenterPlan, ChannelMode, ChannelSelection, FallbackReason, center_lookup,
  fallback_reason_for_missing_center, is_silent_center, selection_center, selection_hybrid,
  selection_mix, selection_whole_mix, silence_floor,
};
use super::{RATE, StreamProbe, WavData, walk_riff_wave};

/// `KSDATAFORMAT_SUBTYPE_PCM` GUID from `ksmedia.h`.
const KSDATAFORMAT_SUBTYPE_PCM: [u8; 16] =
  [0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71];

/// Sample chunk size for spool replay and direct downmix (~64 KiB of `f32`).
const CHUNK_FRAMES: usize = 16 * 1024;
/// Raw socket read buffer size.
const READ_BUF_BYTES: usize = 64 * 1024;
/// File buffering for sequential candidate spool writes and reads.
const SPOOL_BUF_BYTES: usize = 64 * 1024;

static SPOOL_SEQ: AtomicU64 = AtomicU64::new(0);

/// Error wrapper distinguishing local spool I/O failures (HTTP 500) from bad/truncated input (400).
#[derive(Debug)]
pub struct SpoolError(pub io::Error);

impl fmt::Display for SpoolError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "channel spool: {}", self.0)
  }
}

impl std::error::Error for SpoolError {
  fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
    Some(&self.0)
  }
}

/// Validated header of a multichannel 16 kHz PCM16 LE RIFF/WAVE stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WavPcm16Multi {
  pub channels: Channels,
  pub channel_count: usize,
  pub block_align: usize,
  /// Byte length of the `data` chunk, or `None` when the header carries `0xFFFF_FFFF` (read to
  /// EOF).
  pub data_bytes: Option<u64>,
}

fn parse_multi_fmt(fmt: &[u8]) -> Option<(Channels, usize, usize)> {
  if fmt.len() < 16 {
    return None;
  }
  let format = u16::from_le_bytes([fmt[0], fmt[1]]);
  let channels = u16::from_le_bytes([fmt[2], fmt[3]]);
  let rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
  let block_align = u16::from_le_bytes([fmt[12], fmt[13]]);
  let bits = u16::from_le_bytes([fmt[14], fmt[15]]);

  if !(2..=18).contains(&channels) || rate as usize != RATE || bits != 16 {
    return None;
  }
  let expected_align = channels.checked_mul(2)?;
  if block_align != expected_align {
    return None;
  }

  let layout = match format {
    // WAVE_FORMAT_PCM
    0x0001 => match fmt.len() {
      16 => Position::from_wave_channel_count(u32::from(channels))?,
      18 if u16::from_le_bytes([fmt[16], fmt[17]]) == 0 => {
        Position::from_wave_channel_count(u32::from(channels))?
      }
      _ => return None,
    },
    // WAVE_FORMAT_EXTENSIBLE
    0xFFFE => {
      if fmt.len() < 40 {
        return None;
      }
      let cb_size = u16::from_le_bytes([fmt[16], fmt[17]]);
      let valid_bits = u16::from_le_bytes([fmt[18], fmt[19]]);
      let mask = u32::from_le_bytes([fmt[20], fmt[21], fmt[22], fmt[23]]);
      let sub_format = &fmt[24..40];
      if cb_size != 22 || valid_bits != 16 || sub_format != KSDATAFORMAT_SUBTYPE_PCM {
        return None;
      }
      if mask == 0 || mask.count_ones() != u32::from(channels) {
        return None;
      }
      Position::from_wave_channel_mask(mask)?
    }
    _ => return None,
  };

  Some((Channels::Positioned(layout), usize::from(channels), usize::from(block_align)))
}

/// Probes a non-seekable byte stream for a multichannel 16 kHz PCM16 LE RIFF/WAVE header,
/// recording every read byte into `seen` (bounded by [`super::MAX_WAV_HEADER`]) so callers can
/// replay declined streams cleanly into Symphonia.
pub fn probe_wav_pcm16_multi(source: &mut dyn Read, seen: &mut Vec<u8>) -> Option<WavPcm16Multi> {
  let ((channels, channel_count, block_align), data) =
    walk_riff_wave(&mut StreamProbe { source, seen }, parse_multi_fmt)?;
  let data_bytes = match data {
    WavData::Bytes(n) => Some(u64::from(n)),
    WavData::ToEof => None,
  };
  Some(WavPcm16Multi { channels, channel_count, block_align, data_bytes })
}

/// On non-Unix targets where open files cannot be unlinked immediately, removes the spool path on
/// drop. On Unix the file is already unlinked at open time.
#[cfg(not(unix))]
struct SpoolGuard(Option<PathBuf>);

#[cfg(not(unix))]
impl Drop for SpoolGuard {
  fn drop(&mut self) {
    if let Some(path) = self.0.take() {
      let _ = std::fs::remove_file(path);
    }
  }
}

#[cfg(unix)]
struct SpoolGuard;

/// Private temporary file for candidate mono streams. On Unix it is opened `0600` with
/// `create_new` and immediately unlinked so the kernel reclaims it even on abort/panic.
pub struct TempSpool {
  writer: BufWriter<File>,
  guard: SpoolGuard,
}

impl TempSpool {
  pub fn create(label: &str) -> Result<Self> {
    let dir = std::env::temp_dir();
    let pid = std::process::id();
    let mut attempt = 0u32;
    loop {
      let seq = SPOOL_SEQ.fetch_add(1, Ordering::Relaxed);
      let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
      let path = dir.join(format!("wavo-spool-{pid}-{label}-{nanos}-{seq}.tmp"));
      let mut opts = OpenOptions::new();
      opts.read(true).write(true).create_new(true);
      #[cfg(unix)]
      {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
      }
      match opts.open(&path) {
        Ok(file) => {
          #[cfg(unix)]
          let guard = {
            if let Err(e) = std::fs::remove_file(&path) {
              let _ = std::fs::remove_file(&path);
              return Err(SpoolError(e).into());
            }
            SpoolGuard
          };
          #[cfg(not(unix))]
          let guard = SpoolGuard(Some(path));
          return Ok(Self { writer: BufWriter::with_capacity(SPOOL_BUF_BYTES, file), guard });
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists && attempt < 16 => {
          attempt += 1;
          continue;
        }
        Err(e) => return Err(SpoolError(e).into()),
      }
    }
  }

  pub fn write_all(&mut self, bytes: &[u8]) -> Result<()> {
    self.writer.write_all(bytes).map_err(|e| SpoolError(e).into())
  }

  /// Flushes pending writes and reads exactly `dst.len()` bytes starting at `offset`.
  pub fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<()> {
    self.writer.flush().map_err(SpoolError)?;
    let file = self.writer.get_ref();
    #[cfg(unix)]
    {
      use std::os::unix::fs::FileExt;
      file.read_exact_at(dst, offset).map_err(|e| SpoolError(e).into())
    }
    #[cfg(not(unix))]
    {
      let mut f = file;
      let saved = f.stream_position().map_err(SpoolError)?;
      f.seek(SeekFrom::Start(offset)).map_err(SpoolError)?;
      let res = f.read_exact(dst);
      let _ = f.seek(SeekFrom::Start(saved));
      res.map_err(|e| SpoolError(e).into())
    }
  }

  /// Flushes and truncates the spool back to zero bytes for the next wave.
  pub fn reset(&mut self) -> Result<()> {
    self.writer.flush().map_err(SpoolError)?;
    let file = self.writer.get_mut();
    file.set_len(0).map_err(SpoolError)?;
    file.seek(SeekFrom::Start(0)).map_err(SpoolError)?;
    Ok(())
  }

  pub fn rewind(self) -> Result<impl Read> {
    self.into_reader()
  }

  fn into_reader(self) -> Result<SpoolReader> {
    let mut file = self.writer.into_inner().map_err(|e| SpoolError(e.into_error()))?;
    file.seek(SeekFrom::Start(0)).map_err(SpoolError)?;
    Ok(SpoolReader { reader: BufReader::with_capacity(SPOOL_BUF_BYTES, file), _guard: self.guard })
  }
}

struct SpoolReader {
  reader: BufReader<File>,
  _guard: SpoolGuard,
}

impl Read for SpoolReader {
  fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
    self.reader.read(buf)
  }
}

fn read_samples<const B: usize>(
  r: &mut SpoolReader,
  raw: &mut [u8],
  out: &mut Vec<f32>,
  decode: impl Fn([u8; B]) -> f32,
) -> Result<usize> {
  let mut filled = 0usize;
  while filled < raw.len() {
    match r.reader.read(&mut raw[filled..]) {
      Ok(0) => break,
      Ok(n) => filled += n,
      Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
      Err(e) => return Err(SpoolError(e).into()),
    }
  }
  if !filled.is_multiple_of(B) {
    return Err(SpoolError(io::Error::from(io::ErrorKind::UnexpectedEof)).into());
  }
  out.clear();
  let (chunks, _) = raw[..filled].as_chunks::<B>();
  out.extend(chunks.iter().copied().map(decode));
  Ok(chunks.len())
}

fn decode_i16_sample(p: [u8; 2]) -> f32 {
  f32::from(i16::from_le_bytes(p)) / 32768.0
}

fn replay_spool<const B: usize>(
  mut r: SpoolReader,
  decode: impl Fn([u8; B]) -> f32 + Copy,
  out: &mut impl FnMut(&[f32]) -> ControlFlow<()>,
) -> Result<ControlFlow<()>> {
  let mut raw = vec![0u8; CHUNK_FRAMES * B];
  let mut samples = Vec::with_capacity(CHUNK_FRAMES);
  loop {
    let n = read_samples(&mut r, &mut raw, &mut samples, decode)?;
    if n == 0 {
      return Ok(ControlFlow::Continue(()));
    }
    if out(&samples[..n]).is_break() {
      return Ok(ControlFlow::Break(()));
    }
  }
}

fn replay_hybrid(
  mut center_r: SpoolReader,
  mut mix_r: SpoolReader,
  spans: &[Range<usize>],
  gain: f32,
  out: &mut impl FnMut(&[f32]) -> ControlFlow<()>,
) -> Result<()> {
  let mut c_raw = vec![0u8; CHUNK_FRAMES * 2];
  let mut m_raw = vec![0u8; CHUNK_FRAMES * 4];
  let mut center = Vec::with_capacity(CHUNK_FRAMES);
  let mut mix = Vec::with_capacity(CHUNK_FRAMES);
  let mut span_idx = 0usize;
  let mut offset = 0usize;
  loop {
    let nc = read_samples(&mut center_r, &mut c_raw, &mut center, decode_i16_sample)?;
    let nm = read_samples(&mut mix_r, &mut m_raw, &mut mix, f32::from_le_bytes)?;
    if nc != nm {
      return Err(SpoolError(io::Error::from(io::ErrorKind::UnexpectedEof)).into());
    }
    if nc == 0 {
      return Ok(());
    }
    let chunk_end = offset.checked_add(nc).context("audio sample count overflow")?;
    while span_idx < spans.len() && spans[span_idx].end <= offset {
      span_idx += 1;
    }
    let mut j = span_idx;
    while j < spans.len() && spans[j].start < chunk_end {
      let lo = spans[j].start.max(offset) - offset;
      let hi = spans[j].end.min(chunk_end) - offset;
      for i in lo..hi {
        center[i] = (mix[i] * gain).clamp(-1.0, 1.0);
      }
      j += 1;
    }
    offset = chunk_end;
    if out(&center[..nc]).is_break() {
      return Ok(());
    }
  }
}

/// Decodes interleaved PCM16 LE frames from arbitrary byte chunks while keeping frame alignment
/// across short reads and rejecting truncated or partial final frames on both finite and
/// unknown-length (`0xFFFF_FFFF`) WAV streams.
struct Pcm16FrameReader<'a> {
  source: &'a mut dyn Read,
  block_align: usize,
  remaining: Option<u64>,
  buf: Vec<u8>,
  carry: Vec<u8>,
  total_frames: usize,
}

impl<'a> Pcm16FrameReader<'a> {
  fn new(source: &'a mut dyn Read, block_align: usize, data_bytes: Option<u64>) -> Self {
    Self {
      source,
      block_align,
      remaining: data_bytes,
      buf: vec![0u8; READ_BUF_BYTES],
      carry: Vec::with_capacity(block_align),
      total_frames: 0,
    }
  }

  fn check_eof_carry(&self) -> Result<()> {
    if !self.carry.is_empty() {
      bail!(
        "truncated PCM16 frame at end of audio ({} of {} bytes)",
        self.carry.len(),
        self.block_align
      );
    }
    Ok(())
  }

  /// Reads the next chunk of complete interleaved frames and calls `on_frame` for each frame.
  /// Returns `Ok(false)` at clean EOF.
  fn next_chunk(&mut self, mut on_frame: impl FnMut(&[u8])) -> Result<bool> {
    loop {
      let want = match self.remaining {
        Some(0) => {
          self.check_eof_carry()?;
          return Ok(false);
        }
        Some(len) => self.buf.len().min(usize::try_from(len).unwrap_or(usize::MAX)),
        None => self.buf.len(),
      };
      let n = match self.source.read(&mut self.buf[..want]) {
        Ok(0) if self.remaining.is_none() => {
          self.check_eof_carry()?;
          return Ok(false);
        }
        Ok(0) => return Err(io::Error::from(io::ErrorKind::UnexpectedEof).into()),
        Ok(n) => n,
        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
        Err(e) => return Err(e.into()),
      };
      if let Some(len) = &mut self.remaining {
        *len -= n as u64;
      }
      let mut slice = &self.buf[..n];
      let mut frames_in_chunk = 0usize;
      if !self.carry.is_empty() {
        let need = self.block_align - self.carry.len();
        let take = need.min(slice.len());
        self.carry.extend_from_slice(&slice[..take]);
        slice = &slice[take..];
        if self.carry.len() < self.block_align {
          continue;
        }
        on_frame(&self.carry);
        self.carry.clear();
        frames_in_chunk += 1;
      }
      let (full, rem) = slice.split_at(slice.len() - (slice.len() % self.block_align));
      for frame in full.chunks_exact(self.block_align) {
        on_frame(frame);
        frames_in_chunk += 1;
      }
      if !rem.is_empty() {
        self.carry.extend_from_slice(rem);
      }
      if frames_in_chunk > 0 {
        self.total_frames =
          self.total_frames.checked_add(frames_in_chunk).context("audio sample count overflow")?;
        return Ok(true);
      }
    }
  }
}

#[inline]
fn decode_frame_mix(frame: &[u8], denom: f32) -> f32 {
  let (pairs, _) = frame.as_chunks::<2>();
  let sum: f32 = pairs.iter().copied().map(decode_i16_sample).sum();
  (sum / denom).clamp(-1.0, 1.0)
}

#[inline]
fn decode_frame_center_and_mix(frame: &[u8], center_idx: usize, denom: f32) -> (i16, f32, f32) {
  let (pairs, _) = frame.as_chunks::<2>();
  let mut sum = 0.0f32;
  let mut c_i16 = 0i16;
  let mut c_f32 = 0.0f32;
  for (i, &p) in pairs.iter().enumerate() {
    let raw = i16::from_le_bytes(p);
    let s = f32::from(raw) / 32768.0;
    if i == center_idx {
      c_i16 = raw;
      c_f32 = s;
    }
    sum += s;
  }
  (c_i16, c_f32, (sum / denom).clamp(-1.0, 1.0))
}

/// Streams a validated multichannel 16 kHz PCM16 LE WAV into `out` according to `mode`, preserving
/// exact `MultiAccum` / `auto_center_owned` channel semantics and whole-track fallback without
/// holding the whole track in RAM.
///
/// `on_decision` is called with the final [`ChannelSelection`] before the first sample reaches
/// `out`. Spool I/O failures are wrapped in [`SpoolError`].
pub fn stream_wav_pcm16_multi(
  source: &mut dyn Read,
  header: &WavPcm16Multi,
  body_bytes: Option<u64>,
  mode: ChannelMode,
  on_decision: impl FnOnce(&ChannelSelection),
  out: &mut impl FnMut(&[f32]) -> ControlFlow<()>,
) -> Result<ChannelSelection> {
  let denom = header.channel_count as f32;
  let center_idx = (mode != ChannelMode::Mix).then(|| center_lookup(&header.channels)).flatten();
  let mut reader = Pcm16FrameReader::new(source, header.block_align, header.data_bytes);

  // Layouts without a unique labeled FRONT_CENTER (or explicit Mix) never need a spool.
  let Some(center_idx) = center_idx else {
    let sel = if mode == ChannelMode::Mix {
      selection_mix(mode, &header.channels, RATE)
    } else {
      let reason = fallback_reason_for_missing_center(&header.channels);
      selection_whole_mix(mode, &header.channels, RATE, reason, 0, 0)
    };
    on_decision(&sel);
    let mut mix = Vec::with_capacity(CHUNK_FRAMES);
    loop {
      mix.clear();
      let more = reader.next_chunk(|frame| mix.push(decode_frame_mix(frame, denom)))?;
      if !more {
        break;
      }
      if out(&mix).is_break() {
        return Ok(sel);
      }
    }
    if reader.total_frames == 0 {
      return Ok(selection_mix(mode, &header.channels, RATE));
    }
    return Ok(sel);
  };

  let mut center_spool = TempSpool::create("center")?;
  let mut mix_spool = TempSpool::create("mix")?;
  let mut analyzer =
    (mode == ChannelMode::AutoCenter).then(|| AutoCenterAnalyzer::new(header.channel_count, RATE));
  let mut center_bytes = Vec::with_capacity(CHUNK_FRAMES * 2);
  let mut mix_bytes = Vec::with_capacity(CHUNK_FRAMES * 4);
  let mut center_f32 = Vec::with_capacity(CHUNK_FRAMES);
  let mut mix_f32 = Vec::with_capacity(CHUNK_FRAMES);
  let mut center_sum_sq = 0.0f64;
  let mut mix_sum_sq = 0.0f64;
  // Content-Length bounds even FFmpeg's unknown-size data chunk. Once the center
  // stays audible with every remaining frame silent, feed inference immediately.
  // Keep a 1% margin around the floating-point silence threshold.
  let commit_threshold = (mode == ChannelMode::Center)
    .then_some(header.data_bytes.or(body_bytes))
    .flatten()
    .map(|b| 1.01 * (f64::from(silence_floor())).powi(2) * (b / header.block_align as u64) as f64);

  let mut committed_center = false;
  loop {
    center_bytes.clear();
    mix_bytes.clear();
    center_f32.clear();
    mix_f32.clear();
    let more = reader.next_chunk(|frame| {
      let (c_i16, c, m) = decode_frame_center_and_mix(frame, center_idx, denom);
      center_bytes.extend_from_slice(&c_i16.to_le_bytes());
      mix_bytes.extend_from_slice(&m.to_le_bytes());
      if analyzer.is_some() {
        center_f32.push(c);
        mix_f32.push(m);
      } else {
        center_sum_sq += f64::from(c) * f64::from(c);
        mix_sum_sq += f64::from(m) * f64::from(m);
      }
    })?;
    if !more {
      break;
    }
    if let Some(a) = analyzer.as_mut() {
      a.push(&center_f32, &mix_f32)?;
    }
    center_spool.write_all(&center_bytes)?;
    mix_spool.write_all(&mix_bytes)?;
    if commit_threshold.is_some_and(|t| t > 0.0 && center_sum_sq >= t) {
      committed_center = true;
      break;
    }
  }

  if committed_center {
    drop(mix_spool);
    let sel = selection_center(mode, &header.channels, RATE);
    on_decision(&sel);
    if replay_spool(center_spool.into_reader()?, decode_i16_sample, out)?.is_break() {
      return Ok(sel);
    }
    loop {
      center_f32.clear();
      let more = reader.next_chunk(|frame| {
        let offset = center_idx * 2;
        center_f32.push(decode_i16_sample([frame[offset], frame[offset + 1]]));
      })?;
      if !more || out(&center_f32).is_break() {
        break;
      }
    }
    return Ok(sel);
  }

  if reader.total_frames == 0 {
    drop((center_spool, mix_spool));
    let sel = selection_mix(mode, &header.channels, RATE);
    on_decision(&sel);
    return Ok(sel);
  }

  let Some(analyzer) = analyzer else {
    if is_silent_center(center_sum_sq, mix_sum_sq, reader.total_frames) {
      drop(center_spool);
      let sel =
        selection_whole_mix(mode, &header.channels, RATE, FallbackReason::SilentCenter, 0, 0);
      on_decision(&sel);
      let _ = replay_spool(mix_spool.into_reader()?, f32::from_le_bytes, out)?;
      return Ok(sel);
    }
    drop(mix_spool);
    let sel = selection_center(mode, &header.channels, RATE);
    on_decision(&sel);
    let _ = replay_spool(center_spool.into_reader()?, decode_i16_sample, out)?;
    return Ok(sel);
  };

  match analyzer.finish() {
    AutoCenterPlan::Empty | AutoCenterPlan::Center => {
      drop(mix_spool);
      let sel = selection_center(mode, &header.channels, RATE);
      on_decision(&sel);
      let _ = replay_spool(center_spool.into_reader()?, decode_i16_sample, out)?;
      Ok(sel)
    }
    AutoCenterPlan::WholeMix { reason, windows, spans } => {
      drop(center_spool);
      let sel = selection_whole_mix(mode, &header.channels, RATE, reason, windows, spans);
      on_decision(&sel);
      let _ = replay_spool(mix_spool.into_reader()?, f32::from_le_bytes, out)?;
      Ok(sel)
    }
    AutoCenterPlan::Hybrid { reason, windows, spans, gain } => {
      let sel = selection_hybrid(mode, &header.channels, RATE, reason, windows, spans.len());
      on_decision(&sel);
      replay_hybrid(center_spool.into_reader()?, mix_spool.into_reader()?, &spans, gain, out)?;
      Ok(sel)
    }
  }
}
