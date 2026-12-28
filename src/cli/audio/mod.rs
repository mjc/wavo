// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Audio files to the 16 kHz mono samples the models take.

mod channels;
mod multi_stream;

use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::ops::ControlFlow;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use channels::MultiAccum;
pub use channels::{ChannelMode, ChannelSelection, FallbackReason, SelectedAudio};
#[cfg(test)]
pub use channels::{SelectedSource, passthrough_mono_16k, select_auto_center, select_channels};
pub use multi_stream::{SpoolError, TempSpool, probe_wav_pcm16_multi, stream_wav_pcm16_multi};
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, FixedSync, Indexing, Resampler};
use symphonia::core::codecs::audio::{AudioCodecParameters, AudioDecoderOptions};
use symphonia::core::errors::Error;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::meta::MetadataOptions;

const RATE: usize = 16000;

/// A format or codec wavo doesn't decode, such as Opus or WebM.
#[derive(Debug)]
pub struct Unsupported;

impl std::fmt::Display for Unsupported {
  fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
    f.write_str("not a wav, mp3, m4a, flac or ogg file")
  }
}

impl std::error::Error for Unsupported {}

/// Decodes wav, mp3, m4a/aac, flac or ogg/vorbis, averages the channels and resamples to 16 kHz.
/// A 16 kHz mono file passes through untouched, so its samples are exactly the WAV's.
pub fn read(path: &str) -> Result<Vec<f32>> {
  let file = File::open(path).with_context(|| format!("reading {path}"))?;
  let ext = Path::new(path).extension().and_then(|e| e.to_str());
  pcm(Box::new(file), ext, None).map_err(|e| match e.is::<Unsupported>() {
    true => anyhow!("{path}: {e}"),
    false => e.context(format!("reading {path}")),
  })
}

/// [`read`] for the bytes of a file whose name ends in `ext`, a hint at the format, of up to
/// `max_secs` seconds (fewer above 48 kHz): a small compressed file can decode to more samples
/// than fit in memory.
/// Fails with [`Unsupported`] for a format it doesn't decode.
#[cfg(test)]
fn decode_bytes(bytes: Vec<u8>, ext: Option<&str>, max_secs: usize) -> Result<Vec<f32>> {
  pcm(Box::new(Cursor::new(bytes)), ext, Some(max_secs))
}

/// [`read`] using an explicit [`ChannelMode`], returning selected mono PCM and metadata.
pub fn read_with_mode(path: &str, mode: ChannelMode) -> Result<SelectedAudio> {
  read_at_rate_with_mode(path, mode, RATE)
}

/// [`read_with_mode`] targeting an explicit output sample rate `target_rate` Hz.
pub fn read_at_rate_with_mode(
  path: &str,
  mode: ChannelMode,
  target_rate: usize,
) -> Result<SelectedAudio> {
  let file = File::open(path).with_context(|| format!("reading {path}"))?;
  let ext = Path::new(path).extension().and_then(|e| e.to_str());
  pcm_at_rate_with_mode(Box::new(file), ext, None, mode, target_rate).map_err(|e| match e
    .is::<Unsupported>()
  {
    true => anyhow!("{path}: {e}"),
    false => e.context(format!("reading {path}")),
  })
}

/// Decodes `bytes` to `target_rate` Hz mono using `mode`, without retaining a separate comparison
/// `Mix` track: the server uses the selected PCM alone, and its [`ChannelSelection`] for the log.
pub fn decode_bytes_channel_at_rate(
  bytes: Vec<u8>,
  ext: Option<&str>,
  max_secs: usize,
  mode: ChannelMode,
  target_rate: usize,
) -> Result<SelectedAudio> {
  pcm_at_rate_with_mode(Box::new(Cursor::new(bytes)), ext, Some(max_secs), mode, target_rate)
}

fn pcm(source: Box<dyn MediaSource>, ext: Option<&str>, max: Option<usize>) -> Result<Vec<f32>> {
  let mut pcm = Vec::new();
  let mut exact = true;
  decode_into(source, ext, max, &mut |step| {
    match step {
      Step::Reserve { frames, exact: known } => {
        pcm.reserve(frames);
        exact = known;
      }
      Step::Samples(samples) => pcm.extend_from_slice(samples),
    }
    ControlFlow::Continue(())
  })
  .map_err(|e| match e.downcast_ref() {
    Some(Error::Unsupported(_)) => Unsupported.into(),
    _ => e,
  })?;
  // The header's frame count was unknown: give back what the guess reserved.
  if !exact {
    pcm.shrink_to_fit();
  }
  Ok(pcm)
}

fn pcm_at_rate_with_mode(
  source: Box<dyn MediaSource>,
  ext: Option<&str>,
  max: Option<usize>,
  mode: ChannelMode,
  target_rate: usize,
) -> Result<SelectedAudio> {
  if target_rate == 0 {
    bail!("target sample rate must be > 0");
  }
  let mut selected = decode_multi(source, ext, max, mode).map_err(|e| match e.downcast_ref() {
    Some(Error::Unsupported(_)) => Unsupported.into(),
    _ => e,
  })?;
  let src_rate = selected.selection.sample_rate;
  if src_rate != target_rate {
    selected.pcm = resample_mono(&selected.pcm, src_rate, target_rate)?;
  }
  Ok(selected)
}

/// Resamples mono PCM from `from_rate` Hz to `to_rate` Hz using rubato's FFT resampler.
pub fn resample_mono(pcm: &[f32], from_rate: usize, to_rate: usize) -> Result<Vec<f32>> {
  if from_rate == 0 || to_rate == 0 {
    bail!("resample rates must be > 0 (got {from_rate} -> {to_rate})");
  }
  if pcm.is_empty() || from_rate == to_rate {
    return Ok(pcm.to_vec());
  }

  let mut resampler = Fft::<f32>::new(from_rate, to_rate, 1024, 1, FixedSync::Input)?;
  let input = InterleavedSlice::new(pcm, 1, pcm.len())?;
  Ok(resampler.process_all(&input, pcm.len(), None)?.take_data())
}

#[cfg(test)]
fn resample_to_16k(pcm: Vec<f32>, rate: usize) -> Result<Vec<f32>> {
  if pcm.is_empty() || rate == RATE {
    return Ok(pcm);
  }
  resample_mono(&pcm, rate, RATE)
}

/// What [`decode_into`] reports: the expected length before the samples, then the samples.
enum Step<'a> {
  /// The output should hold `frames` 16 kHz frames; `exact` when the file's header says so.
  Reserve {
    frames: usize,
    exact: bool,
  },
  Samples(&'a [f32]),
}

/// Decodes `source` to `target_rate` Hz mono, passing the samples to `out` as they decode: a
/// packet is downmixed, resampled and handed on, so no full native-rate buffer is held.
fn decode_into_at_rate(
  source: Box<dyn MediaSource + '_>,
  ext: Option<&str>,
  max_secs: Option<usize>,
  target_rate: usize,
  out: &mut impl FnMut(Step) -> ControlFlow<()>,
) -> Result<()> {
  if target_rate == 0 {
    bail!("target sample rate must be > 0");
  }
  let mut source = source;
  // A plain 16 kHz mono PCM16 WAV decodes sample-for-sample without Symphonia's packet copies.
  if target_rate == RATE {
    if source.is_seekable() {
      if wav_pcm16(source.as_mut(), max_secs, out)? {
        return Ok(());
      }
      return decode_symphonia_into(source, ext, max_secs, target_rate, out);
    }
    // A streaming source (such as an HTTP upload) can't seek back: record the probed header bytes
    // up to a small cap and replay them into Symphonia if the stream isn't plain 16 kHz mono PCM16.
    let mut seen = Vec::new();
    if let Some(data) = wav_data_stream(source.as_mut(), &mut seen) {
      return wav_pcm16_data(source.as_mut(), data, max_secs, out);
    }
    let replay = ReplaySource { prefix: Cursor::new(seen), rest: source };
    return decode_symphonia_into(Box::new(replay), ext, max_secs, target_rate, out);
  }
  decode_symphonia_into(source, ext, max_secs, target_rate, out)
}

fn decode_into(
  source: Box<dyn MediaSource + '_>,
  ext: Option<&str>,
  max_secs: Option<usize>,
  out: &mut impl FnMut(Step) -> ControlFlow<()>,
) -> Result<()> {
  decode_into_at_rate(source, ext, max_secs, RATE, out)
}

/// [`decode_into_at_rate`] through Symphonia, for every source the WAV fast path declines.
fn decode_symphonia_into(
  source: Box<dyn MediaSource + '_>,
  ext: Option<&str>,
  max_secs: Option<usize>,
  target_rate: usize,
  out: &mut impl FnMut(Step) -> ControlFlow<()>,
) -> Result<()> {
  let mut hint = Hint::new();
  if let Some(ext) = ext {
    hint.with_extension(ext);
  }
  let source = MediaSourceStream::new(source, Default::default());
  let options = (FormatOptions::default(), MetadataOptions::default());
  let mut format = symphonia::default::get_probe().probe(&hint, source, options.0, options.1)?;
  let track = format.default_track(TrackType::Audio).context("no audio track")?;
  let params = track.codec_params.as_ref().and_then(|p| p.audio()).context("not audio")?.clone();
  let (id, rate, frames) = (track.id, bounded(&params)?, track.num_frames);
  let codecs = symphonia::default::get_codecs();
  let mut decoder = codecs.make_audio_decoder(&params, &AudioDecoderOptions::default())?;

  // Reserve from the header's frame count, scaled to `target_rate` and clamped to the longest
  // audio taken: a forged count can never make a huge allocation.
  let cap = max_secs.unwrap_or(DEFAULT_SECS).saturating_mul(target_rate);
  let (expected, exact) = match frames {
    Some(n) => {
      let scaled = (n as u128 * target_rate as u128).div_ceil(rate as u128);
      (scaled.min(cap as u128) as usize, scaled <= cap as u128)
    }
    None => (0, false),
  };
  if out(Step::Reserve { frames: expected, exact }).is_break() {
    return Ok(());
  }

  let mut resampler =
    (rate != target_rate).then(|| Resample::new(rate, target_rate)).transpose()?;
  let (mut mono, mut frame) = (Vec::new(), Vec::new());
  let mut total = 0usize;
  while let Some(packet) = format.next_packet()? {
    if packet.track_id != id {
      continue;
    }
    let audio = match decoder.decode(&packet) {
      Ok(audio) => audio,
      Err(Error::DecodeError(_)) => continue, // a corrupt packet: skip it, as players do
      Err(e) => return Err(e.into()),
    };
    let channels = audio.spec().channels().count();
    if channels == 0 {
      continue;
    }
    audio.copy_to_vec_interleaved(&mut frame);
    mono.clear();
    append_downmixed(&mut mono, &frame, channels);
    match &mut resampler {
      None => {
        total = total.saturating_add(mono.len());
        if let Some(max) = max_secs.filter(|&max| total > max.saturating_mul(target_rate)) {
          return Err(too_long(max));
        }
        if out(Step::Samples(&mono)).is_break() {
          return Ok(());
        }
      }
      Some(rs) => {
        let next_total = rs.input().saturating_add(mono.len());
        if let Some(max) = max_secs.filter(|&max| next_total > max.saturating_mul(rate.min(48_000)))
        {
          return Err(too_long(max));
        }
        if rs.push(&mono, &mut |samples| out(Step::Samples(samples)))?.is_break() {
          return Ok(());
        }
      }
    }
  }
  if let Some(mut rs) = resampler {
    let _ = rs.finish(&mut |samples| out(Step::Samples(samples)))?;
  }
  Ok(())
}

/// The error for audio past `max_secs`.
fn too_long(max: usize) -> anyhow::Error {
  anyhow!("the audio is longer than {:.1} hours: send it in parts", max as f64 / 3600.0)
}

/// A RIFF/WAVE data chunk of a plain 16-bit PCM stream.
enum WavData {
  /// The chunk's length in bytes.
  Bytes(u32),
  /// An unknown length (`0xFFFF_FFFF`, as ffmpeg writes when streaming): read to the end.
  ToEof,
}

/// Maximum header bytes buffered while probing a non-seekable stream for plain PCM16 WAV.
const MAX_WAV_HEADER: usize = 64 * 1024;

/// A non-seekable `MediaSource` that replays already-read header bytes before continuing with
/// `rest`.
struct ReplaySource<'a> {
  prefix: Cursor<Vec<u8>>,
  rest: Box<dyn MediaSource + 'a>,
}

impl Read for ReplaySource<'_> {
  fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
    if (self.prefix.position() as usize) < self.prefix.get_ref().len() {
      return self.prefix.read(buf);
    }
    self.rest.read(buf)
  }
}

impl Seek for ReplaySource<'_> {
  fn seek(&mut self, _: SeekFrom) -> std::io::Result<u64> {
    Err(std::io::Error::from(std::io::ErrorKind::Unsupported))
  }
}

impl MediaSource for ReplaySource<'_> {
  fn is_seekable(&self) -> bool {
    false
  }

  fn byte_len(&self) -> Option<u64> {
    None
  }
}

/// Decodes a plain 16 kHz mono PCM16 WAV straight from its data chunk, handing 16 kHz samples to
/// `out` as they are read, and returns true; or returns false, having rewound `source`, for any
/// other stream, which Symphonia decodes as before.
///
/// Only an uncompressed PCM format chunk of 16 bytes, one channel, 16 kHz and 16 bits takes this
/// path. Any other header, a malformed or truncated chunk, or a chunk past the file's end falls
/// back, so Symphonia's output and errors stay exactly the same. `source` must be seekable.
fn wav_pcm16(
  source: &mut dyn MediaSource,
  max_secs: Option<usize>,
  out: &mut impl FnMut(Step) -> ControlFlow<()>,
) -> Result<bool> {
  let Some(data) = wav_data(source) else {
    source.seek(SeekFrom::Start(0))?;
    return Ok(false);
  };
  wav_pcm16_data(source, data, max_secs, out)?;
  Ok(true)
}

fn wav_pcm16_data(
  source: &mut dyn MediaSource,
  data: WavData,
  max_secs: Option<usize>,
  out: &mut impl FnMut(Step) -> ControlFlow<()>,
) -> Result<()> {
  // The header's frame count, scaled to 16 kHz and clamped to the longest audio taken, as
  // `decode_symphonia_into` reserves it.
  let cap = max_secs.unwrap_or(DEFAULT_SECS).saturating_mul(RATE);
  let (frames, exact) = match data {
    WavData::Bytes(len) => {
      let frames = usize::try_from(u64::from(len) / 2).unwrap_or(usize::MAX);
      (frames.min(cap), frames <= cap)
    }
    WavData::ToEof => (0, false),
  };
  if out(Step::Reserve { frames, exact }).is_break() {
    return Ok(());
  }

  let mut remaining = match data {
    WavData::Bytes(len) => Some(u64::from(len)),
    WavData::ToEof => None,
  };
  let mut buf = [0u8; 16 * 1024];
  let mut samples = Vec::new();
  let mut carry: Option<u8> = None;
  let mut total = 0usize;
  loop {
    let want = match remaining {
      Some(0) => break,
      Some(len) => buf.len().min(usize::try_from(len).unwrap_or(usize::MAX)),
      None => buf.len(),
    };
    let n = match source.read(&mut buf[..want]) {
      Ok(0) if remaining.is_none() => break,
      Ok(0) => return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof).into()),
      Ok(n) => n,
      Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
      Err(e) => return Err(e.into()),
    };
    if let Some(len) = &mut remaining {
      *len -= n as u64;
    }
    samples.clear();
    append_pcm16(&mut samples, &mut carry, &buf[..n]);
    total = total.saturating_add(samples.len());
    if let Some(max) = max_secs.filter(|&max| total > max.saturating_mul(RATE)) {
      return Err(too_long(max));
    }
    if out(Step::Samples(&samples)).is_break() {
      return Ok(());
    }
  }
  Ok(())
}

/// Reads exactly `len` bytes from `source` into `seen`, returning None on EOF, error, or when
/// `seen` would exceed [`MAX_WAV_HEADER`].
fn read_into(source: &mut (impl Read + ?Sized), seen: &mut Vec<u8>, len: usize) -> Option<usize> {
  if len > MAX_WAV_HEADER.saturating_sub(seen.len()) {
    return None;
  }
  let start = seen.len();
  seen.resize(start + len, 0);
  let mut done = 0;
  while done < len {
    match source.read(&mut seen[start + done..]) {
      Ok(0) => {
        seen.truncate(start + done);
        return None;
      }
      Ok(n) => done += n,
      Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
      Err(_) => {
        seen.truncate(start + done);
        return None;
      }
    }
  }
  Some(start)
}

/// The header probe [`walk_riff_wave`] walks a RIFF/WAVE stream through: a seekable source, or a
/// buffered stream that records what it reads for replay.
trait WavProbe {
  /// Reads exactly `N` header bytes.
  fn read_exact_n<const N: usize>(&mut self) -> Option<[u8; N]>;
  /// Reads a chunk body of `len` bytes and passes it to `f`.
  fn read_chunk<T>(&mut self, len: u32, f: impl FnOnce(&[u8]) -> Option<T>) -> Option<T>;
  /// Skips a chunk body of `len` bytes.
  fn skip_chunk(&mut self, len: u32) -> Option<()>;
  /// Ends the data chunk of `len` bytes.
  fn finish_data(&mut self, len: u32) -> Option<WavData>;
}

/// A non-seekable stream, recording every header byte it reads in `seen` (up to
/// [`MAX_WAV_HEADER`]).
struct StreamProbe<'a> {
  source: &'a mut dyn Read,
  seen: &'a mut Vec<u8>,
}

impl WavProbe for StreamProbe<'_> {
  fn read_exact_n<const N: usize>(&mut self) -> Option<[u8; N]> {
    let start = read_into(&mut *self.source, &mut *self.seen, N)?;
    self.seen[start..start + N].try_into().ok()
  }

  fn read_chunk<T>(&mut self, len: u32, f: impl FnOnce(&[u8]) -> Option<T>) -> Option<T> {
    let n = usize::try_from(len).ok()?;
    let start = read_into(&mut *self.source, &mut *self.seen, n)?;
    f(&self.seen[start..start + n])
  }

  fn skip_chunk(&mut self, len: u32) -> Option<()> {
    read_into(&mut *self.source, &mut *self.seen, usize::try_from(len).ok()?)?;
    Some(())
  }

  fn finish_data(&mut self, len: u32) -> Option<WavData> {
    Some(match len {
      u32::MAX => WavData::ToEof,
      len => WavData::Bytes(len),
    })
  }
}

impl WavProbe for &mut dyn MediaSource {
  fn read_exact_n<const N: usize>(&mut self) -> Option<[u8; N]> {
    read_arr(&mut **self)
  }

  fn read_chunk<T>(&mut self, len: u32, f: impl FnOnce(&[u8]) -> Option<T>) -> Option<T> {
    let n = usize::try_from(len).ok()?;
    if n > MAX_WAV_HEADER {
      return None;
    }
    let mut buf = vec![0u8; n];
    self.read_exact(&mut buf).ok()?;
    f(&buf)
  }

  fn skip_chunk(&mut self, len: u32) -> Option<()> {
    let end = stream_len(&mut **self)?;
    skip(&mut **self, u64::from(len), end)
  }

  fn finish_data(&mut self, len: u32) -> Option<WavData> {
    if len == u32::MAX {
      return Some(WavData::ToEof);
    }
    let end = stream_len(&mut **self)?;
    let start = self.stream_position().ok()?;
    // A data chunk past the end is truncation: let Symphonia raise its own error.
    (start + u64::from(len) <= end).then_some(WavData::Bytes(len))
  }
}

/// Whether `fmt` is the one format chunk Symphonia decodes as 16-bit mono PCM at 16 kHz.
fn parse_pcm16_fmt(fmt: &[u8]) -> Option<()> {
  let fmt: [u8; 16] = fmt.try_into().ok()?;
  let format = u16::from_le_bytes([fmt[0], fmt[1]]);
  let channels = u16::from_le_bytes([fmt[2], fmt[3]]);
  let rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
  let block_align = u16::from_le_bytes([fmt[12], fmt[13]]);
  let bits = u16::from_le_bytes([fmt[14], fmt[15]]);
  (format == 1 && channels == 1 && rate as usize == RATE && bits == 16 && block_align == 2)
    .then_some(())
}

/// Walks a RIFF/WAVE header through `probe` to its `data` chunk, validating the `fmt ` chunk with
/// `parse_fmt` and rejecting duplicate `fmt ` chunks, `data` before `fmt `, oversized headers, and
/// chunks exceeding a finite RIFF length.
fn walk_riff_wave<F>(
  probe: &mut impl WavProbe,
  mut parse_fmt: impl FnMut(&[u8]) -> Option<F>,
) -> Option<(F, WavData)> {
  let head: [u8; 12] = probe.read_exact_n()?;
  if &head[..4] != b"RIFF" || &head[8..] != b"WAVE" {
    return None;
  }
  let riff_len = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
  if riff_len < 4 {
    return None;
  }
  // The bytes after the form type that the RIFF chunk covers, or none when unknown.
  let limit = (riff_len < u32::MAX).then(|| u64::from(riff_len) - 4);
  let (mut consumed, mut fmt) = (0u64, None);
  loop {
    if limit.is_some_and(|limit| consumed >= limit) {
      return None;
    }
    if consumed & 1 == 1 {
      probe.read_exact_n::<1>()?; // RIFF pads odd chunks to an even length
      consumed = consumed.checked_add(1)?;
    }
    if limit.is_some_and(|limit| limit.saturating_sub(consumed) < 8) {
      return None;
    }
    let tag: [u8; 4] = probe.read_exact_n()?;
    let len = u32::from_le_bytes(probe.read_exact_n()?);
    consumed = consumed.checked_add(8)?;
    if limit.is_some_and(|limit| limit.saturating_sub(consumed) < u64::from(len)) {
      return None; // Symphonia's own error for a chunk past its parent
    }
    consumed = consumed.checked_add(u64::from(len))?;

    match &tag {
      b"fmt " => {
        if fmt.is_some() {
          return None;
        }
        fmt = Some(probe.read_chunk(len, &mut parse_fmt)?);
      }
      b"data" => {
        let fmt = fmt?;
        return Some((fmt, probe.finish_data(len)?));
      }
      _ => probe.skip_chunk(len)?,
    }
  }
}

/// The data chunk of a plain 16 kHz mono PCM16 WAV, leaving `source` at its first byte, or None
/// for any other stream after reading only its header.
fn wav_data(mut source: &mut dyn MediaSource) -> Option<WavData> {
  walk_riff_wave(&mut source, parse_pcm16_fmt).map(|((), data)| data)
}

/// Non-seekable variant of [`wav_data`] for streaming sources: records probed header bytes in
/// `seen` (up to [`MAX_WAV_HEADER`]) so callers can replay them into Symphonia on `None`.
fn wav_data_stream(source: &mut dyn MediaSource, seen: &mut Vec<u8>) -> Option<WavData> {
  walk_riff_wave(&mut StreamProbe { source, seen }, parse_pcm16_fmt).map(|((), data)| data)
}

/// Appends `bytes` as little-endian 16-bit samples, scaled like Symphonia's, keeping an odd last
/// byte for the next chunk.
fn append_pcm16(out: &mut Vec<f32>, carry: &mut Option<u8>, bytes: &[u8]) {
  let mut bytes = bytes;
  if let Some(lo) = carry.take() {
    let Some((hi, rest)) = bytes.split_first() else {
      *carry = Some(lo);
      return;
    };
    out.push(f32::from(i16::from_le_bytes([lo, *hi])) / 32768.0);
    bytes = rest;
  }
  let (pairs, rest) = bytes.as_chunks::<2>();
  out.extend(pairs.iter().map(|p| f32::from(i16::from_le_bytes(*p)) / 32768.0));
  *carry = rest.first().copied();
}

/// Reads exactly `N` bytes.
fn read_arr<const N: usize>(source: &mut (impl Read + ?Sized)) -> Option<[u8; N]> {
  let mut bytes = [0; N];
  source.read_exact(&mut bytes).ok()?;
  Some(bytes)
}

/// Skips `len` bytes of a chunk body, or None when they run past the stream's end.
fn skip(source: &mut dyn MediaSource, len: u64, end: u64) -> Option<()> {
  let pos = source.stream_position().ok()?;
  if pos.checked_add(len)? > end {
    return None;
  }
  source.seek(SeekFrom::Current(len as i64)).ok()?;
  Some(())
}

/// The stream's length in bytes.
fn stream_len(source: &mut dyn MediaSource) -> Option<u64> {
  let pos = source.stream_position().ok()?;
  let end = source.seek(SeekFrom::End(0)).ok()?;
  source.seek(SeekFrom::Start(pos)).ok()?;
  Some(end)
}

/// Decodes `source`, which need not be seekable, to 16 kHz mono samples of up to `max_secs`
/// seconds, handing each decoded chunk to `out`: a request's upload streams straight into it.
/// Returning `ControlFlow::Break(())` stops decoding early.
#[cfg(test)]
pub fn decode_stream(
  source: Box<dyn MediaSource + '_>,
  ext: Option<&str>,
  max_secs: usize,
  out: &mut impl FnMut(&[f32]) -> ControlFlow<()>,
) -> Result<()> {
  decode_stream_at_rate(source, ext, max_secs, RATE, out)
}

/// Decoded mono 16 kHz sample chunk emitted by [`decode_stream_samples`]: plain 16 kHz mono
/// PCM16 LE WAV stays native `i16` with zero expansion; all other formats emit full-precision
/// `f32`.
#[derive(Clone, Copy)]
pub enum AudioSamples<'a> {
  I16(&'a [i16]),
  F32(&'a [f32]),
}

/// Decodes a plain 16 kHz mono PCM16 WAV straight from its data chunk, yielding native `i16`
/// samples without allocating `f32`.
fn wav_pcm16_data_raw(
  source: &mut dyn MediaSource,
  data: WavData,
  max_secs: Option<usize>,
  out: &mut impl FnMut(AudioSamples<'_>) -> ControlFlow<()>,
) -> Result<()> {
  let mut remaining = match data {
    WavData::Bytes(len) => Some(u64::from(len)),
    WavData::ToEof => None,
  };
  let mut buf = [0u8; 16 * 1024];
  let mut samples = Vec::new();
  let mut carry: Option<u8> = None;
  let mut total = 0usize;
  loop {
    let want = match remaining {
      Some(0) => break,
      Some(len) => buf.len().min(usize::try_from(len).unwrap_or(usize::MAX)),
      None => buf.len(),
    };
    let n = match source.read(&mut buf[..want]) {
      Ok(0) if remaining.is_none() => break,
      Ok(0) => return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof).into()),
      Ok(n) => n,
      Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
      Err(e) => return Err(e.into()),
    };
    if let Some(len) = &mut remaining {
      *len -= n as u64;
    }
    samples.clear();
    let mut bytes = &buf[..n];
    if let Some(lo) = carry.take() {
      let Some((hi, rest)) = bytes.split_first() else {
        carry = Some(lo);
        continue;
      };
      samples.push(i16::from_le_bytes([lo, *hi]));
      bytes = rest;
    }
    let (pairs, rest) = bytes.as_chunks::<2>();
    samples.extend(pairs.iter().map(|p| i16::from_le_bytes(*p)));
    carry = rest.first().copied();
    total = total.saturating_add(samples.len());
    if let Some(max) = max_secs.filter(|&max| total > max.saturating_mul(RATE)) {
      return Err(too_long(max));
    }
    if out(AudioSamples::I16(&samples)).is_break() {
      return Ok(());
    }
  }
  Ok(())
}

/// Like [`decode_stream_at_rate`] at 16 kHz, preserving plain PCM16 LE WAV chunks as native `i16`
/// while decoding all other formats (24/32-bit/float WAV, MP3, M4A, FLAC, OGG) as full-precision
/// `f32`.
pub fn decode_stream_samples(
  source: Box<dyn MediaSource + '_>,
  ext: Option<&str>,
  max_secs: usize,
  out: &mut impl FnMut(AudioSamples<'_>) -> ControlFlow<()>,
) -> Result<()> {
  let seekable = source.is_seekable();
  let mut source = source;
  if seekable {
    if let Some(data) = wav_data(source.as_mut()) {
      return wav_pcm16_data_raw(source.as_mut(), data, Some(max_secs), out)
        .map_err(|e| map_stream_error(e, seekable));
    }
    source.seek(SeekFrom::Start(0)).map_err(|e| map_stream_error(e.into(), seekable))?;
    return decode_symphonia_into(source, ext, Some(max_secs), RATE, &mut |step| match step {
      Step::Samples(s) => out(AudioSamples::F32(s)),
      Step::Reserve { .. } => ControlFlow::Continue(()),
    })
    .map_err(|e| map_stream_error(e, seekable));
  }
  let mut seen = Vec::new();
  if let Some(data) = wav_data_stream(source.as_mut(), &mut seen) {
    return wav_pcm16_data_raw(source.as_mut(), data, Some(max_secs), out)
      .map_err(|e| map_stream_error(e, seekable));
  }
  let replay = ReplaySource { prefix: Cursor::new(seen), rest: source };
  decode_symphonia_into(Box::new(replay), ext, Some(max_secs), RATE, &mut |step| match step {
    Step::Samples(s) => out(AudioSamples::F32(s)),
    Step::Reserve { .. } => ControlFlow::Continue(()),
  })
  .map_err(|e| map_stream_error(e, seekable))
}

/// [`decode_stream`] targeting an explicit output sample rate `target_rate` Hz.
pub fn decode_stream_at_rate(
  source: Box<dyn MediaSource + '_>,
  ext: Option<&str>,
  max_secs: usize,
  target_rate: usize,
  out: &mut impl FnMut(&[f32]) -> ControlFlow<()>,
) -> Result<()> {
  let seekable = source.is_seekable();
  decode_into_at_rate(source, ext, Some(max_secs), target_rate, &mut |step| match step {
    Step::Samples(samples) => out(samples),
    Step::Reserve { .. } => ControlFlow::Continue(()),
  })
  .map_err(|e| map_stream_error(e, seekable))
}

/// Maps Symphonia errors from a streaming decode: a non-seekable container (including an MP4
/// whose `moov` atom sits after `mdat`) gets a seek hint; other unsupported formats become
/// [`Unsupported`].
fn map_stream_error(e: anyhow::Error, seekable: bool) -> anyhow::Error {
  if !seekable {
    let missing_moov = matches!(
      e.downcast_ref::<Error>(),
      Some(Error::Unsupported(msg)) if msg.contains("missing moov")
    );
    let needs_seek = missing_moov
      || matches!(e.downcast_ref::<Error>(), Some(Error::SeekError(_)))
      || format!("{e:#}").to_ascii_lowercase().contains("seek");
    if needs_seek {
      return e.context(
        "the audio's container needs seeking to read it from a request: send wav, flac, ogg, mp3 \
         or a faststart mp4 (its index at the start), or convert it to one",
      );
    }
  }
  match e.downcast_ref() {
    Some(Error::Unsupported(_)) => Unsupported.into(),
    _ => e,
  }
}

/// The longest audio decoded when the caller names no limit, for a reserve hint.
const DEFAULT_SECS: usize = 3600;

/// Resamples one mono stream to 16 kHz as it arrives, keeping a chunk or two in memory.
struct Resample {
  inner: Fft<f32>,
  pending_in: Vec<f32>,
  pending_out: Vec<f32>,
  scratch: Vec<f32>,
  /// The startup delay still to drop from the output.
  delay: usize,
  emitted: usize,
  total_in: usize,
}

impl Resample {
  fn new(from_rate: usize, to_rate: usize) -> Result<Resample> {
    let inner = Fft::<f32>::new(from_rate, to_rate, 1024, 1, FixedSync::Input)?;
    let delay = inner.output_delay();
    Ok(Resample {
      inner,
      pending_in: Vec::new(),
      pending_out: Vec::new(),
      scratch: Vec::new(),
      delay,
      emitted: 0,
      total_in: 0,
    })
  }

  /// The input frames resampled so far, for the length limit.
  fn input(&self) -> usize {
    self.total_in
  }

  /// Resamples `samples`, handing on all but the last chunk (the end may not need it).
  fn push(
    &mut self,
    samples: &[f32],
    out: &mut impl FnMut(&[f32]) -> ControlFlow<()>,
  ) -> Result<ControlFlow<()>> {
    self.pending_in.extend_from_slice(samples);
    self.total_in = self.total_in.saturating_add(samples.len());
    while self.pending_in.len() >= self.inner.input_frames_next() {
      if self.process(None, None, out)?.is_break() {
        return Ok(ControlFlow::Break(()));
      }
    }
    Ok(ControlFlow::Continue(()))
  }

  /// Resamples the end, then zeros until the expected output is complete.
  fn finish(&mut self, out: &mut impl FnMut(&[f32]) -> ControlFlow<()>) -> Result<ControlFlow<()>> {
    let expected = (self.inner.resample_ratio() * self.total_in as f64).ceil() as usize;
    if !self.pending_in.is_empty() {
      let left = self.pending_in.len();
      if self.process(Some(left), Some(expected), out)?.is_break() {
        return Ok(ControlFlow::Break(()));
      }
    } else if self.flush(Some(expected), out).is_break() {
      return Ok(ControlFlow::Break(()));
    }
    while self.emitted < expected {
      if self.process(Some(0), Some(expected), out)?.is_break() {
        return Ok(ControlFlow::Break(()));
      }
    }
    Ok(ControlFlow::Continue(()))
  }

  /// One resampler call: `partial` valid input frames (zeros past them), and with `target` the
  /// final length, emitted at once instead of held back.
  fn process(
    &mut self,
    partial: Option<usize>,
    target: Option<usize>,
    out: &mut impl FnMut(&[f32]) -> ControlFlow<()>,
  ) -> Result<ControlFlow<()>> {
    let frames = self.inner.input_frames_next();
    let len = partial.unwrap_or(frames).min(self.pending_in.len());
    let input = InterleavedSlice::new(&self.pending_in[..len], 1, len)?;
    let out_frames = self.inner.output_frames_next();
    self.scratch.resize(out_frames, 0.0);
    let mut adapter = InterleavedSlice::new_mut(&mut self.scratch, 1, out_frames)?;
    let indexing = Indexing {
      input_offset: 0,
      output_offset: 0,
      partial_len: partial,
      active_channels_mask: None,
    };
    let (_, n) = self.inner.process_into_buffer(&input, &mut adapter, Some(&indexing))?;
    self.pending_in.drain(..len);

    // Drop the resampler's startup delay, then hold back a chunk until the end sets the length.
    let drop = self.delay.min(n);
    self.delay -= drop;
    self.pending_out.extend_from_slice(&self.scratch[drop..n]);
    Ok(self.flush(target, out))
  }

  fn flush(
    &mut self,
    target: Option<usize>,
    out: &mut impl FnMut(&[f32]) -> ControlFlow<()>,
  ) -> ControlFlow<()> {
    let keep = if target.is_some() { 0 } else { self.inner.output_frames_next() };
    let room = target.map_or(usize::MAX, |target| target.saturating_sub(self.emitted));
    let n = self.pending_out.len().saturating_sub(keep).min(room);
    if n > 0 {
      let flow = out(&self.pending_out[..n]);
      self.emitted += n;
      self.pending_out.drain(..n);
      return flow;
    }
    ControlFlow::Continue(())
  }
}

/// Decodes multi-channel audio packet-by-packet directly into `center` (only when `mode` needs
/// it and the layout has a unique labeled `FRONT_CENTER`) and `mix`, discarding each packet buffer.
fn decode_multi(
  source: Box<dyn MediaSource>,
  ext: Option<&str>,
  max_secs: Option<usize>,
  mode: ChannelMode,
) -> Result<SelectedAudio> {
  let mut hint = Hint::new();
  if let Some(ext) = ext {
    hint.with_extension(ext);
  }
  let source = MediaSourceStream::new(source, Default::default());
  let options = (FormatOptions::default(), MetadataOptions::default());
  let mut format = symphonia::default::get_probe().probe(&hint, source, options.0, options.1)?;
  let track = format.default_track(TrackType::Audio).context("no audio track")?;
  let params = track.codec_params.as_ref().and_then(|p| p.audio()).context("not audio")?.clone();
  let (id, rate) = (track.id, bounded(&params)?);
  let codecs = symphonia::default::get_codecs();
  let mut decoder = codecs.make_audio_decoder(&params, &AudioDecoderOptions::default())?;
  let mut accum = MultiAccum::new(mode, rate);
  let mut frame = Vec::new();
  while let Some(packet) = format.next_packet()? {
    if packet.track_id != id {
      continue;
    }
    let audio = match decoder.decode(&packet) {
      Ok(audio) => audio,
      Err(Error::DecodeError(_)) => continue,
      Err(e) => return Err(e.into()),
    };
    if audio.spec().channels().count() == 0 {
      continue;
    }
    audio.copy_to_vec_interleaved(&mut frame);
    accum.push_packet(&frame, audio.spec().channels())?;

    if let Some(max) = max_secs.filter(|&max| accum.frames() > max.saturating_mul(rate.min(48_000)))
    {
      bail!("the audio is longer than {:.1} hours: send it in parts", max as f64 / 3600.0);
    }
  }
  drop(frame);
  accum.finish()
}

/// Appends `frame` downmixed across `channels` to `pcm`, skipping 0-channel packets.
fn append_downmixed(pcm: &mut Vec<f32>, frame: &[f32], channels: usize) {
  match channels {
    0 => {}
    1 => pcm.extend_from_slice(frame),
    n => pcm.extend(frame.chunks(n).map(|f| f.iter().sum::<f32>() / n as f32)),
  }
}

/// The sample rate of a track with `params`, checked against headers that would make the
/// resampler or the decoder allocate gigabytes: a rate of GHz, or packets of billions of samples.
fn bounded(params: &AudioCodecParameters) -> Result<usize> {
  let rate = params.sample_rate.context("unknown sample rate")? as usize;
  if !(1000..=384_000).contains(&rate) {
    bail!("a sample rate of {rate} Hz: wavo takes 1 to 384 kHz");
  }

  // FLAC's largest, 65535 frames of 8 channels, is half of it.
  const MAX_PACKET: u64 = 1 << 20;
  let channels = params.channels.as_ref().map_or(1, |c| c.count()) as u64;
  let samples = params.max_frames_per_packet.unwrap_or(0).saturating_mul(channels);
  if samples > MAX_PACKET {
    bail!("packets of {samples} samples: wavo takes up to {MAX_PACKET}");
  }

  Ok(rate)
}

#[cfg(test)]
mod tests;
