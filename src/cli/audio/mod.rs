// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Audio files to the 16 kHz mono samples the models take.

mod channels;

use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::ops::ControlFlow;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use channels::MultiAccum;
pub use channels::{ChannelMode, ChannelSelection, FallbackReason, SelectedAudio};
#[cfg(test)]
pub use channels::{SelectedSource, passthrough_mono_16k, select_auto_center, select_channels};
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

/// The header probe [`wav_data_with`] walks a RIFF/WAVE stream through: a seekable source, or a
/// buffered stream that records what it reads for replay.
trait WavProbe {
  /// Reads exactly `N` header bytes.
  fn read_exact_n<const N: usize>(&mut self) -> Option<[u8; N]>;
  /// Skips a chunk body of `len` bytes.
  fn skip_chunk(&mut self, len: u32) -> Option<()>;
  /// Ends the data chunk of `len` bytes.
  fn finish_data(&mut self, len: u32) -> Option<WavData>;
}

/// A non-seekable stream, recording every header byte it reads in `seen` (up to
/// [`MAX_WAV_HEADER`]).
struct StreamProbe<'a> {
  source: &'a mut dyn MediaSource,
  seen: &'a mut Vec<u8>,
}

impl WavProbe for StreamProbe<'_> {
  fn read_exact_n<const N: usize>(&mut self) -> Option<[u8; N]> {
    let start = read_into(&mut *self.source, &mut *self.seen, N)?;
    self.seen[start..start + N].try_into().ok()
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
fn parse_pcm16_fmt(fmt: [u8; 16]) -> bool {
  let format = u16::from_le_bytes([fmt[0], fmt[1]]);
  let channels = u16::from_le_bytes([fmt[2], fmt[3]]);
  let rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
  let block_align = u16::from_le_bytes([fmt[12], fmt[13]]);
  let bits = u16::from_le_bytes([fmt[14], fmt[15]]);
  format == 1 && channels == 1 && rate as usize == RATE && bits == 16 && block_align == 2
}

/// Walks a RIFF/WAVE header through `probe` to its data chunk, if the stream is plain 16 kHz mono
/// PCM16, else None after reading only its header.
fn wav_data_with(probe: &mut impl WavProbe) -> Option<WavData> {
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
  let (mut consumed, mut pcm) = (0u64, false);
  loop {
    if limit.is_some_and(|limit| consumed >= limit) {
      return None;
    }
    if consumed & 1 == 1 {
      probe.read_exact_n::<1>()?; // RIFF pads odd chunks to an even length
      consumed += 1;
    }
    if limit.is_some_and(|limit| consumed + 8 > limit) {
      return None;
    }
    let tag: [u8; 4] = probe.read_exact_n()?;
    let len = u32::from_le_bytes(probe.read_exact_n()?);
    consumed += 8;
    if limit.is_some_and(|limit| limit - consumed < u64::from(len)) {
      return None; // Symphonia's own error for a chunk past its parent
    }
    consumed = consumed.saturating_add(u64::from(len));

    match &tag {
      b"fmt " => {
        // The one format Symphonia decodes as 16-bit mono PCM: a plain 16-byte fmt chunk.
        if len != 16 {
          return None;
        }
        pcm = parse_pcm16_fmt(probe.read_exact_n()?);
        if !pcm {
          return None;
        }
      }
      b"data" => {
        if !pcm {
          return None;
        }
        return probe.finish_data(len);
      }
      _ => probe.skip_chunk(len)?,
    }
  }
}

/// The data chunk of a plain 16 kHz mono PCM16 WAV, leaving `source` at its first byte, or None
/// for any other stream after reading only its header.
fn wav_data(mut source: &mut dyn MediaSource) -> Option<WavData> {
  wav_data_with(&mut source)
}

/// Non-seekable variant of [`wav_data`] for streaming sources: records probed header bytes in
/// `seen` (up to [`MAX_WAV_HEADER`]) so callers can replay them into Symphonia on `None`.
fn wav_data_stream(source: &mut dyn MediaSource, seen: &mut Vec<u8>) -> Option<WavData> {
  wav_data_with(&mut StreamProbe { source, seen })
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
mod tests {
  use std::f32::consts::TAU;

  use symphonia::core::audio::{ChannelLabel, Channels, Position};

  use super::channels::rms;
  use super::*;

  /// Writes `samples` as a WAV in the temp dir, decodes it with `read` and deletes it.
  fn decode_wav<S: hound::Sample + Copy>(
    name: &str,
    spec: hound::WavSpec,
    samples: &[S],
  ) -> Vec<f32> {
    let path = std::env::temp_dir().join(format!("wavo-{}-{name}.wav", std::process::id()));
    let mut wav = hound::WavWriter::create(&path, spec).unwrap();
    samples.iter().for_each(|&s| wav.write_sample(s).unwrap());
    wav.finalize().unwrap();
    let pcm = read(path.to_str().unwrap()).unwrap();
    std::fs::remove_file(&path).unwrap();
    pcm
  }

  fn spec(channels: u16, sample_rate: u32, format: hound::SampleFormat) -> hound::WavSpec {
    let bits_per_sample = if format == hound::SampleFormat::Int { 16 } else { 32 };
    hound::WavSpec { channels, sample_rate, bits_per_sample, sample_format: format }
  }

  /// The fixtures' samples: a 16 kHz mono PCM16 WAV read with hound as `s as f32 / 32768.0`.
  #[test]
  fn pcm16_16k_mono_is_bit_exact() {
    let mut x = 1u32;
    let mut samples = vec![i16::MIN, i16::MIN + 1, -1, 0, 1, i16::MAX - 1, i16::MAX];
    samples.extend((0..48000).map(|_| {
      x = x.wrapping_mul(1664525).wrapping_add(1013904223);
      (x >> 16) as i16
    }));
    let pcm = decode_wav("pcm16", spec(1, 16000, hound::SampleFormat::Int), &samples);
    let expected: Vec<u32> = samples.iter().map(|&s| (s as f32 / 32768.0).to_bits()).collect();
    assert!(pcm.iter().map(|s| s.to_bits()).eq(expected), "samples differ from hound's");
  }

  #[test]
  fn bytes_decode_as_files_do() {
    let mut wav = Cursor::new(Vec::new());
    let mut w = hound::WavWriter::new(&mut wav, spec(1, 16000, hound::SampleFormat::Int)).unwrap();
    [0i16, 1000, -1000].iter().for_each(|&s| w.write_sample(s).unwrap());
    w.finalize().unwrap();
    let pcm = decode_bytes(wav.into_inner(), None, 1).unwrap();
    assert_eq!(pcm, [0.0, 1000.0 / 32768.0, -1000.0 / 32768.0]);
    // WebM's magic, then nothing a decoder knows
    let e = decode_bytes(b"\x1a\x45\xdf\xa3 then junk".repeat(100), Some("webm"), 1).unwrap_err();
    assert!(e.is::<Unsupported>(), "{e:#}");
    let mut wav = Cursor::new(Vec::new());
    let mut w = hound::WavWriter::new(&mut wav, spec(2, 8000, hound::SampleFormat::Int)).unwrap();
    (0..2 * 8001).for_each(|_| w.write_sample(0i16).unwrap());
    w.finalize().unwrap();
    let e = decode_bytes(wav.into_inner(), None, 1).unwrap_err().to_string();
    assert_eq!(e, "the audio is longer than 0.0 hours: send it in parts", "1 s and a sample");
    let mut wav = Cursor::new(Vec::new());
    let mut w =
      hound::WavWriter::new(&mut wav, spec(1, 2_000_000, hound::SampleFormat::Int)).unwrap();
    w.write_sample(0i16).unwrap();
    w.finalize().unwrap();
    let e = decode_bytes(wav.into_inner(), None, 1).unwrap_err().to_string();
    assert_eq!(e, "a sample rate of 2000000 Hz: wavo takes 1 to 384 kHz");
  }

  #[test]
  fn headers_that_would_take_gigabytes() {
    use symphonia::core::audio::Channels;
    let mut params = AudioCodecParameters::new();
    params.with_sample_rate(16000).with_channels(Channels::Discrete(8));
    assert_eq!(bounded(&params).unwrap(), 16000, "no packet size");
    assert_eq!(bounded(params.clone().with_max_frames_per_packet(65535)).unwrap(), 16000, "FLAC");
    let e = bounded(params.with_max_frames_per_packet(1 << 18)).unwrap_err().to_string();
    assert_eq!(e, "packets of 2097152 samples: wavo takes up to 1048576", "8 channels count");
    let e = bounded(params.with_max_frames_per_packet(u64::MAX)).unwrap_err().to_string();
    assert_eq!(e, format!("packets of {} samples: wavo takes up to 1048576", u64::MAX));
  }

  #[test]
  fn skips_zero_channel_packets_and_empty_pcm() {
    let mut out = Vec::new();
    append_downmixed(&mut out, &[0.5, -0.5], 0);
    assert!(out.is_empty());

    // Empty PCM at a non-16 kHz rate must return immediately without entering rubato.
    let mut wav = Cursor::new(Vec::new());
    let w = hound::WavWriter::new(&mut wav, spec(1, 44100, hound::SampleFormat::Int)).unwrap();
    w.finalize().unwrap();
    assert!(decode_bytes(wav.into_inner(), Some("wav"), 1).unwrap().is_empty());
  }

  #[test]
  fn stereo_44k_is_averaged_and_resampled() {
    let tone = |t: f32| (TAU * 440.0 * t).sin();
    let samples: Vec<f32> =
      (0..44100).map(|i| tone(i as f32 / 44100.0)).flat_map(|s| [s, 0.5 * s]).collect();
    let pcm = decode_wav("stereo", spec(2, 44100, hound::SampleFormat::Float), &samples);
    assert!(pcm.len().abs_diff(16000) <= 1, "{} samples", pcm.len());
    // The resampler leaves a delay of a fraction of a sample (~11 µs here).
    for (i, s) in pcm.iter().enumerate().take(15000).skip(1000) {
      let expected = 0.75 * tone(i as f32 / 16000.0);
      assert!((s - expected).abs() < 0.03, "sample {i}: {s} vs {expected}");
    }
    let peak = pcm[1000..15000].iter().fold(0f32, |m, s| m.max(s.abs()));
    assert!((peak - 0.75).abs() < 0.005, "peak {peak}");
  }

  #[test]
  fn resample_mono_44k_to_16k_preserves_duration_and_finiteness() {
    let src_rate = 44_100usize;
    let dst_rate = 16_000usize;
    let secs = 2;
    let input = sine(src_rate * secs, src_rate, 440.0, 0.6);
    let out = resample_mono(&input, src_rate, dst_rate).unwrap();
    let expected_len = dst_rate * secs;
    assert!(
      out.len().abs_diff(expected_len) <= 1,
      "got {} samples, expected ~{expected_len}",
      out.len()
    );
    assert!(out.iter().all(|s| s.is_finite()));
    let peak = out[1000..expected_len - 1000].iter().fold(0.0f32, |m, s| m.max(s.abs()));
    assert!((peak - 0.6).abs() < 0.01, "peak {peak}");

    // Same-rate and empty inputs pass through cleanly; zero rates error.
    assert!(resample_mono(&[], src_rate, dst_rate).unwrap().is_empty());
    assert_eq!(resample_mono(&input[..16], dst_rate, dst_rate).unwrap(), &input[..16]);
    assert!(resample_mono(&input[..16], 0, dst_rate).is_err());
    assert!(resample_mono(&input[..16], src_rate, 0).is_err());
  }

  #[test]
  fn decode_stream_and_channel_at_44k() {
    let tone = sine(16_000, 16_000, 440.0, 0.5);
    let mut wav = Cursor::new(Vec::new());
    let mut w =
      hound::WavWriter::new(&mut wav, spec(1, 16_000, hound::SampleFormat::Float)).unwrap();
    for &s in &tone {
      w.write_sample(s).unwrap();
    }
    w.finalize().unwrap();
    let bytes = wav.into_inner();

    let mut streamed = Vec::new();
    decode_stream_at_rate(Box::new(Cursor::new(bytes.clone())), Some("wav"), 5, 44_100, &mut |s| {
      streamed.extend_from_slice(s);
      ControlFlow::Continue(())
    })
    .unwrap();
    assert!(streamed.len().abs_diff(44_100) <= 2, "got {}", streamed.len());
    assert!(streamed.iter().all(|s| s.is_finite()));

    let selected =
      decode_bytes_channel_at_rate(bytes, Some("wav"), 5, ChannelMode::AutoCenter, 44_100).unwrap();
    assert!(selected.pcm.len().abs_diff(44_100) <= 2, "got {}", selected.pcm.len());
    assert_eq!(selected.selection.selected_source, SelectedSource::MonoPassthrough);
  }

  /// Interleaves per-channel impulse tracks into a flat interleaved buffer.
  fn interleave_tracks(tracks: &[Vec<f32>]) -> Vec<f32> {
    let frames = tracks[0].len();
    let mut out = Vec::with_capacity(frames * tracks.len());
    for i in 0..frames {
      for track in tracks {
        out.push(track[i]);
      }
    }
    out
  }

  fn sine(len: usize, sample_rate: usize, freq: f32, amp: f32) -> Vec<f32> {
    (0..len).map(|i| amp * (TAU * freq * i as f32 / sample_rate as f32).sin()).collect()
  }

  #[test]
  fn labeled_center_selection_across_layouts() {
    use symphonia::core::audio::layouts;

    // 5.1(side), 5.1(back), 7.1 with unique impulse amplitudes per channel: FC is index 2 in each.
    for layout in
      [layouts::CHANNEL_LAYOUT_5P1_SIDE, layouts::CHANNEL_LAYOUT_5P1, layouts::CHANNEL_LAYOUT_7P1]
    {
      let n = layout.count();
      let tracks: Vec<Vec<f32>> = (0..n)
        .map(|c| {
          let mut t = vec![0.0f32; 8];
          t[c] = (c + 1) as f32 / 10.0;
          t
        })
        .collect();
      let interleaved = interleave_tracks(&tracks);
      let sel = select_channels(&interleaved, &layout, 16_000, ChannelMode::Center).unwrap();
      assert_eq!(sel.selection.selected_source, SelectedSource::FrontCenter, "{layout}");
      assert_eq!(sel.selection.fallback_reason, None);
      assert_eq!(sel.selection.channel_count, n);
      assert_eq!(sel.selection.sample_rate, 16_000);
      assert_eq!(sel.pcm, tracks[2], "must pick labeled FC track for {layout}");
    }

    // Custom order with FC at index 5 (never infer index 2).
    let custom = Channels::Custom(
      vec![
        ChannelLabel::Positioned(Position::FRONT_LEFT),
        ChannelLabel::Positioned(Position::FRONT_RIGHT),
        ChannelLabel::Positioned(Position::LFE1),
        ChannelLabel::Positioned(Position::SIDE_LEFT),
        ChannelLabel::Positioned(Position::SIDE_RIGHT),
        ChannelLabel::Positioned(Position::FRONT_CENTER),
      ]
      .into_boxed_slice(),
    );
    let tracks: Vec<Vec<f32>> = (0..6)
      .map(|c| {
        let mut t = vec![0.0f32; 8];
        t[c] = (c + 1) as f32 / 10.0;
        t
      })
      .collect();
    let sel =
      select_channels(&interleave_tracks(&tracks), &custom, 16_000, ChannelMode::Center).unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::FrontCenter);
    assert_eq!(sel.pcm, tracks[5], "must follow FRONT_CENTER label, not index 2");

    // Stereo has no FRONT_CENTER -> Mix fallback.
    let stereo = interleave_tracks(&[vec![0.4, 0.4], vec![0.2, 0.2]]);
    let sel =
      select_channels(&stereo, &layouts::CHANNEL_LAYOUT_STEREO, 16_000, ChannelMode::Center)
        .unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::Mix);
    assert_eq!(sel.selection.fallback_reason, Some(FallbackReason::NoFrontCenter));
    assert!(sel.selection.whole_track_fallback);
    assert!((sel.pcm[0] - 0.3).abs() < 1e-6);

    // Discrete / unknown order -> never guess FC.
    let discrete = interleave_tracks(&[
      vec![0.0; 4],
      vec![0.0; 4],
      vec![0.9; 4],
      vec![0.0; 4],
      vec![0.0; 4],
      vec![0.0; 4],
    ]);
    let sel =
      select_channels(&discrete, &Channels::Discrete(6), 16_000, ChannelMode::Center).unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::Mix);
    assert_eq!(sel.selection.fallback_reason, Some(FallbackReason::UnknownLayout));

    // Silent center with active mix -> SilentCenter fallback.
    let silent_fc = interleave_tracks(&[
      vec![0.6; 4],
      vec![0.0; 4],
      vec![0.0; 4],
      vec![0.0; 4],
      vec![0.0; 4],
      vec![0.0; 4],
    ]);
    let sel =
      select_channels(&silent_fc, &layouts::CHANNEL_LAYOUT_5P1_SIDE, 16_000, ChannelMode::Center)
        .unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::Mix);
    assert_eq!(sel.selection.fallback_reason, Some(FallbackReason::SilentCenter));

    // Exact mono passthrough (bit-exact, including caller-prepared helper).
    let raw_mono = vec![-1.0f32, -0.0, 0.12345679, 0.9999695];
    let expected_bits: Vec<u32> = raw_mono.iter().map(|s| s.to_bits()).collect();
    let sel =
      select_channels(&raw_mono, &layouts::CHANNEL_LAYOUT_MONO, 16_000, ChannelMode::Center)
        .unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::MonoPassthrough);
    assert!(sel.pcm.iter().map(|s| s.to_bits()).eq(expected_bits.iter().copied()));
    let prepared = passthrough_mono_16k(raw_mono);
    assert_eq!(prepared.selection.selected_source, SelectedSource::MonoPassthrough);
    assert!(prepared.pcm.iter().map(|s| s.to_bits()).eq(expected_bits));

    // Duplicate FRONT_CENTER labels are ambiguous -> UnknownLayout fallback.
    let dup = Channels::Custom(
      vec![
        ChannelLabel::Positioned(Position::FRONT_CENTER),
        ChannelLabel::Positioned(Position::FRONT_CENTER),
      ]
      .into_boxed_slice(),
    );
    let sel = select_channels(&[0.5, 0.1, 0.5, 0.1], &dup, 16_000, ChannelMode::Center).unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::Mix);
    assert_eq!(sel.selection.fallback_reason, Some(FallbackReason::UnknownLayout));

    // Clipping / non-finite samples are sanitized on multi-channel paths.
    let hot = interleave_tracks(&[vec![2.5, f32::NAN], vec![2.5, -2.5]]);
    let sel =
      select_channels(&hot, &layouts::CHANNEL_LAYOUT_STEREO, 16_000, ChannelMode::Mix).unwrap();
    assert_eq!(sel.pcm, [1.0, -0.5]);
  }

  #[test]
  fn auto_center_selection_and_fallbacks() {
    use symphonia::core::audio::layouts;

    let sr = 16_000usize;
    let layout = layouts::CHANNEL_LAYOUT_5P1_SIDE;
    let len = sr * 3; // 3 s

    // 1. Center-dominant dialogue stays on FrontCenter.
    let mut tracks = vec![vec![0.0f32; len]; 6];
    tracks[2] = sine(len, sr, 1000.0, 0.5);
    let sel =
      select_channels(&interleave_tracks(&tracks), &layout, sr, ChannelMode::AutoCenter).unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::FrontCenter);
    assert_eq!(sel.selection.fallback_reason, None);
    assert_eq!(sel.selection.fallback_windows, 0);
    assert_eq!(sel.selection.fallback_spans, 0);
    assert!(!sel.selection.whole_track_fallback);
    assert!(sel.mix_pcm.is_some());

    // 2. Silent center with speech-band off-axis signal falls back to whole-track Mix.
    let mut tracks = vec![vec![0.0f32; len]; 6];
    tracks[0] = sine(len, sr, 1000.0, 0.5);
    let sel =
      select_channels(&interleave_tracks(&tracks), &layout, sr, ChannelMode::AutoCenter).unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::Mix);
    assert_eq!(sel.selection.fallback_reason, Some(FallbackReason::SilentCenter));
    assert!(sel.selection.whole_track_fallback);
    assert_eq!(sel.pcm.len(), len);

    // 3. Off-axis dialogue (1.0 s in FL between center segments) recovers into HybridCenterMix.
    let mut tracks = vec![vec![0.0f32; len]; 6];
    let fc_tone = sine(len, sr, 1000.0, 0.5);
    let fl_tone = sine(len, sr, 1200.0, 0.5);
    tracks[2][..sr].copy_from_slice(&fc_tone[..sr]);
    tracks[0][sr..2 * sr].copy_from_slice(&fl_tone[sr..2 * sr]);
    tracks[2][2 * sr..].copy_from_slice(&fc_tone[2 * sr..]);
    let sel =
      select_channels(&interleave_tracks(&tracks), &layout, sr, ChannelMode::AutoCenter).unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::HybridCenterMix);
    assert_eq!(sel.selection.fallback_reason, Some(FallbackReason::OffAxisDialogue));
    assert_eq!(sel.selection.fallback_spans, 1);
    assert_eq!(sel.pcm.len(), len);
    assert!(rms(&sel.pcm[sr..2 * sr]) > 0.25, "off-axis span must be recovered at matched level");

    // 4. Short reply (300 ms in FR) recovers with ShortReplyMissing.
    let short_len = sr * 4;
    let mut tracks = vec![vec![0.0f32; short_len]; 6];
    let fc_tone = sine(short_len, sr, 1000.0, 0.5);
    let fr_reply = sine(short_len, sr, 1100.0, 0.5);
    let (rs, re) = (sr * 2, sr * 2 + sr * 3 / 10);
    tracks[2][..rs].copy_from_slice(&fc_tone[..rs]);
    tracks[1][rs..re].copy_from_slice(&fr_reply[rs..re]);
    tracks[2][re..].copy_from_slice(&fc_tone[re..]);
    let sel =
      select_channels(&interleave_tracks(&tracks), &layout, sr, ChannelMode::AutoCenter).unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::HybridCenterMix);
    assert_eq!(sel.selection.fallback_reason, Some(FallbackReason::ShortReplyMissing));
    assert_eq!(sel.selection.fallback_spans, 1);
    assert_eq!(sel.pcm.len(), short_len);
    assert!(rms(&sel.pcm[rs..re]) > 0.25, "short reply must be recovered");

    // 5. Stereo-only falls back cleanly with NoFrontCenter.
    let stereo = interleave_tracks(&[sine(sr, sr, 1000.0, 0.4), sine(sr, sr, 1000.0, 0.4)]);
    let sel =
      select_channels(&stereo, &layouts::CHANNEL_LAYOUT_STEREO, sr, ChannelMode::AutoCenter)
        .unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::Mix);
    assert_eq!(sel.selection.fallback_reason, Some(FallbackReason::NoFrontCenter));
    assert!(sel.selection.whole_track_fallback);

    // 6. Effects-only / LFE rumble does not falsely trigger off-axis fallback.
    let mut tracks = vec![vec![0.0f32; len]; 6];
    tracks[2] = sine(len, sr, 1000.0, 0.4);
    tracks[3] = sine(len, sr, 60.0, 0.8);
    let sel =
      select_channels(&interleave_tracks(&tracks), &layout, sr, ChannelMode::AutoCenter).unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::FrontCenter);
    assert_eq!(sel.selection.fallback_windows, 0);
    assert_eq!(sel.selection.fallback_reason, None);

    // Effects-only with silent center (low rumble + high shimmer) stays clean without panic.
    let mut tracks = vec![vec![0.0f32; len]; 6];
    tracks[0] = sine(len, sr, 60.0, 0.6);
    tracks[1] = sine(len, sr, 7500.0, 0.4);
    let sel =
      select_channels(&interleave_tracks(&tracks), &layout, sr, ChannelMode::AutoCenter).unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::FrontCenter);
    assert_eq!(sel.selection.fallback_windows, 0);

    // Corrupt/discrete layout in AutoCenter falls back cleanly with UnknownLayout.
    let sel = select_channels(
      &interleave_tracks(&tracks),
      &Channels::Discrete(6),
      sr,
      ChannelMode::AutoCenter,
    )
    .unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::Mix);
    assert_eq!(sel.selection.fallback_reason, Some(FallbackReason::UnknownLayout));

    // Ambisonic and empty/none layouts also fall back cleanly with UnknownLayout.
    for bad_layout in [Channels::Ambisonic(1), Channels::None] {
      let sel = select_auto_center(&vec![0.1; 160], &vec![0.2; 160], &bad_layout, sr).unwrap();
      assert_eq!(sel.selection.selected_source, SelectedSource::Mix);
      assert_eq!(sel.selection.fallback_reason, Some(FallbackReason::UnknownLayout));
      assert!(sel.selection.whole_track_fallback);
    }

    // Empty buffers preserve length and do not panic.
    let sel = select_auto_center(&[], &[], &layout, sr).unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::FrontCenter);
    assert!(sel.pcm.is_empty());

    // Two separated short replies produce 2 deduplicated spans.
    let two_len = sr * 5;
    let mut tracks = vec![vec![0.0f32; two_len]; 6];
    let fc_tone = sine(two_len, sr, 1000.0, 0.5);
    let fl_tone = sine(two_len, sr, 1150.0, 0.5);
    tracks[2].copy_from_slice(&fc_tone);
    // Zero center and put speech in FL for two well-separated 300 ms windows.
    let (a0, a1) = (sr, sr + sr * 3 / 10);
    let (b0, b1) = (sr * 3, sr * 3 + sr * 3 / 10);
    tracks[2][a0..a1].fill(0.0);
    tracks[0][a0..a1].copy_from_slice(&fl_tone[a0..a1]);
    tracks[2][b0..b1].fill(0.0);
    tracks[0][b0..b1].copy_from_slice(&fl_tone[b0..b1]);
    let sel =
      select_channels(&interleave_tracks(&tracks), &layout, sr, ChannelMode::AutoCenter).unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::HybridCenterMix);
    assert_eq!(sel.selection.fallback_reason, Some(FallbackReason::ShortReplyMissing));
    assert_eq!(sel.selection.fallback_spans, 2);
    assert_eq!(sel.pcm.len(), two_len);

    // One quiet 100 ms gap inside off-axis speech merges into 1 span via hangover.
    let mut tracks = vec![vec![0.0f32; two_len]; 6];
    tracks[2].copy_from_slice(&fc_tone);
    let (g0, g1, g2, g3) = (sr, sr + sr * 2 / 10, sr + sr * 3 / 10, sr + sr * 5 / 10);
    tracks[2][g0..g3].fill(0.0);
    tracks[0][g0..g1].copy_from_slice(&fl_tone[g0..g1]);
    tracks[0][g2..g3].copy_from_slice(&fl_tone[g2..g3]);
    let sel =
      select_channels(&interleave_tracks(&tracks), &layout, sr, ChannelMode::AutoCenter).unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::HybridCenterMix);
    assert_eq!(sel.selection.fallback_spans, 1, "hangover must bridge a 100 ms pause");

    // Majority off-axis dialogue (>= 60% of active windows) triggers whole-track Mix fallback.
    let mut tracks = vec![vec![0.0f32; len]; 6];
    tracks[2][..sr / 2].copy_from_slice(&sine(sr / 2, sr, 1000.0, 0.5));
    tracks[0][sr / 2..].copy_from_slice(&sine(len - sr / 2, sr, 1200.0, 0.5));
    let sel =
      select_channels(&interleave_tracks(&tracks), &layout, sr, ChannelMode::AutoCenter).unwrap();
    assert_eq!(sel.selection.selected_source, SelectedSource::Mix);
    assert_eq!(sel.selection.fallback_reason, Some(FallbackReason::OffAxisDialogue));
    assert!(sel.selection.whole_track_fallback);
    assert_eq!(sel.pcm.len(), len);

    // Direct select_auto_center sanitizes NaN, infinity and out-of-range samples.
    let dirty_center = vec![f32::NAN, f32::INFINITY, 2.5, -2.5, 0.25];
    let dirty_mix = vec![f32::NEG_INFINITY, f32::NAN, -2.0, 2.0, 0.1];
    let sel = select_auto_center(&dirty_center, &dirty_mix, &layout, sr).unwrap();
    assert!(sel.pcm.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
    assert_eq!(sel.pcm.len(), dirty_center.len());
  }

  #[test]
  fn channel_fallback_note_reports_retries() {
    let selection = |mode, reason, windows, spans, whole| ChannelSelection {
      mode,
      selected_source: SelectedSource::HybridCenterMix,
      fallback_reason: reason,
      layout: "[FL,FR,FC]".into(),
      channel_count: 3,
      sample_rate: 16_000,
      fallback_windows: windows,
      fallback_spans: spans,
      whole_track_fallback: whole,
    };
    assert_eq!(
      selection(ChannelMode::AutoCenter, Some(FallbackReason::OffAxisDialogue), 30, 2, false)
        .fallback_note()
        .unwrap(),
      "auto-center fallback (off-axis dialogue): 30 window(s) in 2 span(s), whole track: false"
    );
    assert_eq!(selection(ChannelMode::AutoCenter, None, 0, 0, false).fallback_note(), None);
    assert_eq!(
      selection(ChannelMode::Center, Some(FallbackReason::SilentCenter), 5, 1, true)
        .fallback_note(),
      None,
      "only auto-center is reported"
    );
    assert_eq!(ChannelMode::Mix.as_str(), "mix");
    assert_eq!(ChannelMode::Center.as_str(), "center");
    assert_eq!(ChannelMode::AutoCenter.as_str(), "auto-center");
    assert_eq!(SelectedSource::MonoPassthrough.as_str(), "mono_passthrough");
    assert_eq!(SelectedSource::Mix.as_str(), "mix");
    assert_eq!(SelectedSource::FrontCenter.as_str(), "center");
    assert_eq!(SelectedSource::HybridCenterMix.as_str(), "hybrid_center_mix");
    assert_eq!(FallbackReason::NoFrontCenter.as_str(), "no_front_center");
    assert_eq!(FallbackReason::UnknownLayout.as_str(), "unknown_layout");
    assert_eq!(FallbackReason::SilentCenter.as_str(), "silent_center");
    assert_eq!(FallbackReason::OffAxisDialogue.as_str(), "off_axis_dialogue");
    assert_eq!(FallbackReason::ShortReplyMissing.as_str(), "short_reply_missing");
  }

  #[test]
  fn streaming_resampler_matches_process_all() {
    for rate in [8000, 11025, 22050, 44100, 48000, 96000] {
      for len in [0, 1, 100, 1023, 1024, 1025, 5000] {
        let input: Vec<f32> =
          (0..len).map(|i| (TAU * 440.0 * i as f32 / rate as f32).sin()).collect();
        let expected = resample_to_16k(input.clone(), rate).unwrap();

        for chunk in [17, 512, 1024, 4096] {
          let mut rs = Resample::new(rate, RATE).unwrap();
          let mut got = Vec::new();
          for part in input.chunks(chunk) {
            let flow = rs
              .push(part, &mut |s| {
                got.extend_from_slice(s);
                ControlFlow::Continue(())
              })
              .unwrap();
            assert!(flow.is_continue());
          }
          let flow = rs
            .finish(&mut |s| {
              got.extend_from_slice(s);
              ControlFlow::Continue(())
            })
            .unwrap();
          assert!(flow.is_continue());
          assert_eq!(got.len(), expected.len(), "rate={rate} len={len} chunk={chunk}");
          for (i, (a, b)) in got.iter().zip(&expected).enumerate() {
            assert!(
              (a - b).abs() < 1e-6,
              "rate={rate} len={len} chunk={chunk} sample {i}: {a} vs {b}"
            );
          }
        }
      }
    }
  }

  #[test]
  fn decode_stream_stops_early_and_maps_errors() {
    let mut wav = Cursor::new(Vec::new());
    let mut w = hound::WavWriter::new(&mut wav, spec(1, 44100, hound::SampleFormat::Int)).unwrap();
    for i in 0..44100 {
      let s = ((TAU * 440.0 * i as f32 / 44100.0).sin() * 16000.0) as i16;
      w.write_sample(s).unwrap();
    }
    w.finalize().unwrap();
    let wav = wav.into_inner();

    let mut received = 0usize;
    decode_stream(Box::new(Cursor::new(wav)), Some("wav"), 60, &mut |s| {
      received += s.len();
      if received >= 1000 { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
    })
    .unwrap();
    assert!((1000..16000).contains(&received), "stopped early at {received}");

    // Unsupported container maps to Unsupported (HTTP 415), not a generic decode error.
    let junk = b"\x1a\x45\xdf\xa3 then junk".repeat(100);
    let err = decode_stream(Box::new(Cursor::new(junk)), Some("webm"), 60, &mut |_| {
      ControlFlow::Continue(())
    })
    .unwrap_err();
    assert!(err.is::<Unsupported>(), "{err:#}");

    // Non-seekable missing-moov error gets the faststart seek hint rather than Unsupported.
    let moov_err = map_stream_error(Error::Unsupported("isomp4: missing moov atom").into(), false);
    assert!(!moov_err.is::<Unsupported>(), "{moov_err:#}");
    assert!(format!("{moov_err:#}").contains("faststart mp4"), "{moov_err:#}");
  }

  /// Every 16 kHz sample `decode_into` hands on for `wav`.
  fn decoded(wav: &[u8], max: Option<usize>) -> Result<Vec<f32>> {
    let mut pcm = Vec::new();
    decode_into(Box::new(Cursor::new(wav.to_vec())), None, max, &mut |step| {
      if let Step::Samples(samples) = step {
        pcm.extend_from_slice(samples);
      }
      ControlFlow::Continue(())
    })?;
    Ok(pcm)
  }

  /// The same through Symphonia alone, the fast path's reference.
  fn decoded_by_symphonia(wav: &[u8], max: Option<usize>) -> Result<Vec<f32>> {
    let mut pcm = Vec::new();
    decode_symphonia_into(Box::new(Cursor::new(wav.to_vec())), None, max, RATE, &mut |step| {
      if let Step::Samples(samples) = step {
        pcm.extend_from_slice(samples);
      }
      ControlFlow::Continue(())
    })?;
    Ok(pcm)
  }

  /// The fast path's samples for `wav`, or None when it declined the stream.
  fn fast(wav: &[u8], max: Option<usize>) -> Result<Option<Vec<f32>>> {
    let mut source = Cursor::new(wav.to_vec());
    let mut pcm = Vec::new();
    let taken = wav_pcm16(&mut source, max, &mut |step| {
      if let Step::Samples(samples) = step {
        pcm.extend_from_slice(samples);
      }
      ControlFlow::Continue(())
    })?;
    Ok(taken.then_some(pcm))
  }

  /// A RIFF/WAVE stream of `chunks`, each padded to an even length.
  fn riff(chunks: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
    let mut body = Vec::new();
    for (tag, data) in chunks {
      body.extend_from_slice(*tag);
      body.extend_from_slice(&(data.len() as u32).to_le_bytes());
      body.extend_from_slice(data);
      if data.len() & 1 == 1 {
        body.push(0);
      }
    }
    let mut wav = b"RIFF".to_vec();
    wav.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(&body);
    wav
  }

  fn fmt_pcm(channels: u16, rate: u32, bits: u16) -> Vec<u8> {
    let block_align = channels * bits / 8;
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&1u16.to_le_bytes());
    fmt.extend_from_slice(&channels.to_le_bytes());
    fmt.extend_from_slice(&rate.to_le_bytes());
    fmt.extend_from_slice(&(rate * u32::from(block_align)).to_le_bytes());
    fmt.extend_from_slice(&block_align.to_le_bytes());
    fmt.extend_from_slice(&bits.to_le_bytes());
    fmt
  }

  fn fmt_extensible(channels: u16, rate: u32, bits: u16) -> Vec<u8> {
    let mut fmt = fmt_pcm(channels, rate, bits);
    fmt[..2].copy_from_slice(&0xFFFEu16.to_le_bytes());
    fmt.extend_from_slice(&22u16.to_le_bytes()); // extension size
    fmt.extend_from_slice(&bits.to_le_bytes()); // valid bits
    fmt.extend_from_slice(&0u32.to_le_bytes()); // channel mask
    fmt.extend_from_slice(&[0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00]);
    fmt.extend_from_slice(&[0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71]);
    fmt
  }

  fn pcm16(samples: &[i16]) -> Vec<u8> {
    samples.iter().flat_map(|s| s.to_le_bytes()).collect()
  }

  fn noise(n: usize) -> Vec<i16> {
    let mut x = 1u32;
    (0..n)
      .map(|_| {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        (x >> 16) as i16
      })
      .collect()
  }

  fn bits(pcm: &[f32]) -> Vec<u32> {
    pcm.iter().map(|s| s.to_bits()).collect()
  }

  #[test]
  fn wav_fast_path_matches_symphonia() {
    let samples = noise(16000);
    let wav = riff(&[(b"fmt ", fmt_pcm(1, 16000, 16)), (b"data", pcm16(&samples))]);
    let fast = fast(&wav, None).unwrap().expect("a plain 16 kHz mono PCM16 WAV");
    let slow = decoded_by_symphonia(&wav, None).unwrap();
    assert_eq!(fast.len(), samples.len());
    assert_eq!(bits(&fast), bits(&slow));
    assert_eq!(bits(&decoded(&wav, None).unwrap()), bits(&slow), "decode_into takes the fast path");
  }

  #[test]
  fn wav_fast_path_scales_like_symphonia() {
    let samples = [i16::MIN, i16::MIN + 1, -1, 0, 1, i16::MAX - 1, i16::MAX];
    let wav = riff(&[(b"fmt ", fmt_pcm(1, 16000, 16)), (b"data", pcm16(&samples))]);
    let fast = fast(&wav, None).unwrap().unwrap();
    let expected: Vec<f32> = samples.iter().map(|&s| s as f32 / 32768.0).collect();
    assert_eq!(bits(&fast), bits(&expected));
  }

  #[test]
  fn wav_fast_path_skips_extra_chunks_and_padding() {
    let samples = noise(1001);
    let wav = riff(&[
      (b"JUNK", vec![7; 3]), // odd: a pad byte follows
      (b"LIST", b"adtljunk".to_vec()),
      (b"fact", 4u32.to_le_bytes().to_vec()),
      (b"fmt ", fmt_pcm(1, 16000, 16)),
      (b"JUNK", vec![9; 2]),
      (b"data", pcm16(&samples)),
      (b"junk", vec![1; 7]), // after the data: never read
    ]);
    let fast = fast(&wav, None).unwrap().expect("extra chunks before data are skipped");
    assert_eq!(bits(&fast), bits(&decoded_by_symphonia(&wav, None).unwrap()));
  }

  #[test]
  fn wav_fast_path_drops_half_a_sample() {
    let samples = noise(5);
    let mut data = pcm16(&samples);
    data.push(0x7f);
    let wav = riff(&[(b"fmt ", fmt_pcm(1, 16000, 16)), (b"data", data)]);
    let fast = fast(&wav, None).unwrap().unwrap();
    assert_eq!(fast.len(), samples.len());
    assert_eq!(bits(&fast), bits(&decoded_by_symphonia(&wav, None).unwrap()));
  }

  #[test]
  fn wav_fast_path_respects_the_limit() {
    let samples = noise(2 * 16000);
    let wav = riff(&[(b"fmt ", fmt_pcm(1, 16000, 16)), (b"data", pcm16(&samples))]);
    let e = fast(&wav, Some(1)).unwrap_err().to_string();
    assert_eq!(e, decoded_by_symphonia(&wav, Some(1)).unwrap_err().to_string());
    assert_eq!(e, "the audio is longer than 0.0 hours: send it in parts");

    // Exactly the limit decodes, as in Symphonia's loop.
    let one_sec = riff(&[(b"fmt ", fmt_pcm(1, 16000, 16)), (b"data", pcm16(&samples[..16000]))]);
    assert_eq!(fast(&one_sec, Some(1)).unwrap().unwrap().len(), 16000);
  }

  #[test]
  fn wav_fast_path_reads_streaming_length_to_eof() {
    let samples = noise(3000);
    let mut wav = b"RIFF".to_vec();
    wav.extend_from_slice(&u32::MAX.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&fmt_pcm(1, 16000, 16));
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&u32::MAX.to_le_bytes());
    wav.extend_from_slice(&pcm16(&samples));
    let fast = fast(&wav, None).unwrap().expect("0xFFFF_FFFF data length reads to the end");
    let expected: Vec<f32> = samples.iter().map(|&s| s as f32 / 32768.0).collect();
    assert_eq!(bits(&fast), bits(&expected));
  }

  #[test]
  fn wav_fast_path_declines_crafted_or_truncated_headers() {
    // A JUNK chunk claiming more than the stream holds: bounded by a seek, never read.
    let mut wav = b"RIFF".to_vec();
    wav.extend_from_slice(&u32::MAX.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"JUNK");
    wav.extend_from_slice(&0xFFFF_FFF0u32.to_le_bytes());
    wav.extend_from_slice(&[0; 8]);
    assert!(fast(&wav, None).unwrap().is_none());

    // A data chunk past the end: the fast path declines and Symphonia raises its own error.
    let mut wav = b"RIFF".to_vec();
    wav.extend_from_slice(&u32::MAX.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&fmt_pcm(1, 16000, 16));
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&1000u32.to_le_bytes());
    wav.extend_from_slice(&[0; 10]);
    assert!(fast(&wav, None).unwrap().is_none());
    assert_eq!(
      decoded(&wav, None).unwrap_err().to_string(),
      decoded_by_symphonia(&wav, None).unwrap_err().to_string()
    );
  }

  #[test]
  fn wav_fast_path_declines_other_wavs() {
    let samples = noise(400);
    let cases = [
      ("stereo", riff(&[(b"fmt ", fmt_pcm(2, 16000, 16)), (b"data", pcm16(&samples))])),
      ("44.1 kHz", riff(&[(b"fmt ", fmt_pcm(1, 44100, 16)), (b"data", pcm16(&samples))])),
      (
        "8-bit",
        riff(&[
          (b"fmt ", fmt_pcm(1, 16000, 8)),
          (b"data", samples.iter().map(|&s| (s >> 8) as u8).collect()),
        ]),
      ),
      ("extensible", riff(&[(b"fmt ", fmt_extensible(1, 16000, 16)), (b"data", pcm16(&samples))])),
      (
        "fmt extension",
        riff(&[
          (b"fmt ", [fmt_pcm(1, 16000, 16), vec![0, 0]].concat()),
          (b"data", pcm16(&samples)),
        ]),
      ),
    ];
    for (name, wav) in cases {
      assert!(fast(&wav, None).unwrap().is_none(), "{name} must not take the fast path");
      assert_eq!(
        bits(&decoded(&wav, None).unwrap()),
        bits(&decoded_by_symphonia(&wav, None).unwrap()),
        "{name}"
      );
    }

    // Data before the format chunk: both paths end in Symphonia's error.
    let wav = riff(&[(b"data", pcm16(&samples)), (b"fmt ", fmt_pcm(1, 16000, 16))]);
    assert!(fast(&wav, None).unwrap().is_none());
    assert_eq!(
      decoded(&wav, None).unwrap_err().to_string(),
      decoded_by_symphonia(&wav, None).unwrap_err().to_string()
    );
  }

  #[test]
  fn wav_fast_path_declines_a_bad_duplicate_fmt() {
    let samples = noise(400);
    let wav = riff(&[
      (b"fmt ", fmt_pcm(1, 16000, 16)),
      (b"fmt ", fmt_pcm(1, 16000, 8)),
      (b"data", pcm16(&samples)),
    ]);
    assert!(fast(&wav, None).unwrap().is_none(), "a later bad fmt chunk declines");
    let mut seen = Vec::new();
    let mut src = NonSeekable(Cursor::new(wav));
    assert!(wav_data_stream(&mut src, &mut seen).is_none());
  }

  #[test]
  fn wav_fast_path_stops_early() {
    let samples = noise(16000);
    let wav = riff(&[(b"fmt ", fmt_pcm(1, 16000, 16)), (b"data", pcm16(&samples))]);
    let mut received = 0usize;
    decode_stream(Box::new(Cursor::new(wav)), Some("wav"), 60, &mut |s| {
      received += s.len();
      ControlFlow::Break(())
    })
    .unwrap();
    assert!(received > 0 && received < samples.len(), "stopped early at {received}");
  }

  /// A non-seekable `MediaSource` mirroring `serve`'s HTTP upload stream.
  struct NonSeekable(Cursor<Vec<u8>>);

  impl Read for NonSeekable {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
      self.0.read(buf)
    }
  }

  impl Seek for NonSeekable {
    fn seek(&mut self, _: SeekFrom) -> std::io::Result<u64> {
      Err(std::io::Error::from(std::io::ErrorKind::Unsupported))
    }
  }

  impl MediaSource for NonSeekable {
    fn is_seekable(&self) -> bool {
      false
    }

    fn byte_len(&self) -> Option<u64> {
      None
    }
  }

  #[test]
  fn wav_fast_path_handles_non_seekable_streams() {
    let samples = noise(16000);
    let wav =
      riff(&[(b"JUNK", vec![7; 3]), (b"fmt ", fmt_pcm(1, 16000, 16)), (b"data", pcm16(&samples))]);
    let mut seen = Vec::new();
    let mut src = NonSeekable(Cursor::new(wav.clone()));
    assert!(wav_data_stream(&mut src, &mut seen).is_some(), "streaming PCM16 WAV takes fast path");
    let mut pcm = Vec::new();
    decode_stream(Box::new(NonSeekable(Cursor::new(wav.clone()))), Some("wav"), 60, &mut |s| {
      pcm.extend_from_slice(s);
      ControlFlow::Continue(())
    })
    .unwrap();
    assert_eq!(bits(&pcm), bits(&decoded_by_symphonia(&wav, None).unwrap()));

    // Unknown `0xFFFF_FFFF` length also streams to EOF without seeking.
    let mut stream_wav = b"RIFF".to_vec();
    stream_wav.extend_from_slice(&u32::MAX.to_le_bytes());
    stream_wav.extend_from_slice(b"WAVE");
    stream_wav.extend_from_slice(b"fmt ");
    stream_wav.extend_from_slice(&16u32.to_le_bytes());
    stream_wav.extend_from_slice(&fmt_pcm(1, 16000, 16));
    stream_wav.extend_from_slice(b"data");
    stream_wav.extend_from_slice(&u32::MAX.to_le_bytes());
    stream_wav.extend_from_slice(&pcm16(&samples));
    let mut pcm_eof = Vec::new();
    decode_stream(Box::new(NonSeekable(Cursor::new(stream_wav))), Some("wav"), 60, &mut |s| {
      pcm_eof.extend_from_slice(s);
      ControlFlow::Continue(())
    })
    .unwrap();
    let expected: Vec<f32> = samples.iter().map(|&s| s as f32 / 32768.0).collect();
    assert_eq!(bits(&pcm_eof), bits(&expected));

    // Non-PCM and oversized-header WAVs cleanly replay into Symphonia.
    let stereo = riff(&[(b"fmt ", fmt_pcm(2, 16000, 16)), (b"data", pcm16(&samples))]);
    let mut stereo_pcm = Vec::new();
    decode_stream(Box::new(NonSeekable(Cursor::new(stereo.clone()))), Some("wav"), 60, &mut |s| {
      stereo_pcm.extend_from_slice(s);
      ControlFlow::Continue(())
    })
    .unwrap();
    assert_eq!(bits(&stereo_pcm), bits(&decoded_by_symphonia(&stereo, None).unwrap()));

    let big_junk = riff(&[
      (b"JUNK", vec![0; MAX_WAV_HEADER + 16]),
      (b"fmt ", fmt_pcm(1, 16000, 16)),
      (b"data", pcm16(&samples)),
    ]);
    let mut big_seen = Vec::new();
    let mut big_src = NonSeekable(Cursor::new(big_junk.clone()));
    assert!(wav_data_stream(&mut big_src, &mut big_seen).is_none());
    let mut big_pcm = Vec::new();
    decode_stream(
      Box::new(NonSeekable(Cursor::new(big_junk.clone()))),
      Some("wav"),
      60,
      &mut |s| {
        big_pcm.extend_from_slice(s);
        ControlFlow::Continue(())
      },
    )
    .unwrap();
    assert_eq!(bits(&big_pcm), bits(&decoded_by_symphonia(&big_junk, None).unwrap()));
  }

  fn wav_extensible_f32(channels: u16, rate: u32, mask: u32, interleaved: &[f32]) -> Vec<u8> {
    let mut fmt = fmt_pcm(channels, rate, 32);
    fmt[..2].copy_from_slice(&0xFFFEu16.to_le_bytes());
    fmt.extend_from_slice(&22u16.to_le_bytes()); // extension size
    fmt.extend_from_slice(&32u16.to_le_bytes()); // valid bits
    fmt.extend_from_slice(&mask.to_le_bytes()); // channel mask
    // KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
    fmt.extend_from_slice(&[0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00]);
    fmt.extend_from_slice(&[0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71]);
    let data: Vec<u8> = interleaved.iter().flat_map(|s| s.to_le_bytes()).collect();
    riff(&[(b"fmt ", fmt), (b"data", data)])
  }

  #[test]
  fn streaming_decode_multi_matches_reference_selection() {
    use symphonia::core::audio::layouts;

    let sr = 16_000usize;
    let layout = layouts::CHANNEL_LAYOUT_5P1_SIDE;
    let len = sr * 3;
    let mut tracks = vec![vec![0.0f32; len]; 6];
    let fc_tone = sine(len, sr, 1000.0, 0.5);
    let fl_tone = sine(len, sr, 1200.0, 0.5);
    // Active center, mid-stream silent center with off-axis speech, then active center again.
    tracks[2][..sr].copy_from_slice(&fc_tone[..sr]);
    tracks[0][sr..2 * sr].copy_from_slice(&fl_tone[sr..2 * sr]);
    tracks[2][2 * sr..].copy_from_slice(&fc_tone[2 * sr..]);
    // Inject clipping, NaN and infinities across center and non-center channels.
    tracks[2][5] = 2.5;
    tracks[2][6] = -2.5;
    tracks[2][7] = f32::NAN;
    tracks[0][7] = f32::INFINITY;
    tracks[1][8] = f32::NEG_INFINITY;
    let interleaved = interleave_tracks(&tracks);

    // 1. Packet-by-packet MultiAccum matches select_channels bit-for-bit across packet sizes.
    for mode in [ChannelMode::Mix, ChannelMode::Center, ChannelMode::AutoCenter] {
      let expected = select_channels(&interleaved, &layout, sr, mode).unwrap();
      for chunk_frames in [1, 17, 256, 4096] {
        let mut accum = MultiAccum::new(mode, sr);
        for packet in interleaved.chunks(chunk_frames * 6) {
          accum.push_packet(packet, &layout).unwrap();
        }
        assert_eq!(accum.has_center_buf(), mode != ChannelMode::Mix);
        let got = accum.finish().unwrap();
        assert_eq!(got.selection, expected.selection, "mode={mode:?} chunk={chunk_frames}");
        assert_eq!(bits(&got.pcm), bits(&expected.pcm), "mode={mode:?} chunk={chunk_frames}");
      }
    }

    // 2. End-to-end Symphonia decode_multi on 5.1 WAVE_FORMAT_EXTENSIBLE float WAV (mask 0x60f).
    let wav = wav_extensible_f32(6, sr as u32, 0x60f, &interleaved);
    for mode in [ChannelMode::Mix, ChannelMode::Center, ChannelMode::AutoCenter] {
      let expected = select_channels(&interleaved, &layout, sr, mode).unwrap();
      let got = decode_multi(Box::new(Cursor::new(wav.clone())), Some("wav"), None, mode).unwrap();
      assert_eq!(got.selection.mode, mode);
      assert_eq!(got.selection.selected_source, expected.selection.selected_source);
      assert_eq!(got.selection.fallback_reason, expected.selection.fallback_reason);
      assert_eq!(got.selection.fallback_windows, expected.selection.fallback_windows);
      assert_eq!(got.selection.fallback_spans, expected.selection.fallback_spans);
      assert_eq!(got.selection.whole_track_fallback, expected.selection.whole_track_fallback);
      assert_eq!(bits(&got.pcm), bits(&expected.pcm), "wav decode_multi mode={mode:?}");
      assert!(got.pcm.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
    }

    // 3. Stereo and discrete layouts never allocate a center buffer.
    for no_fc in [layouts::CHANNEL_LAYOUT_STEREO, Channels::Discrete(6)] {
      let n = no_fc.count();
      let mut accum = MultiAccum::new(ChannelMode::AutoCenter, sr);
      let packet = vec![0.3f32; n * 32];
      accum.push_packet(&packet, &no_fc).unwrap();
      assert!(!accum.has_center_buf(), "must not allocate center buffer for {no_fc}");
      let got = accum.finish().unwrap();
      let expected = select_channels(&packet, &no_fc, sr, ChannelMode::AutoCenter).unwrap();
      assert_eq!(got.selection, expected.selection);
      assert_eq!(bits(&got.pcm), bits(&expected.pcm));
    }

    // 4. Custom FRONT_CENTER at index 5 stays exact (never guesses index 2).
    let custom = Channels::Custom(
      vec![
        ChannelLabel::Positioned(Position::FRONT_LEFT),
        ChannelLabel::Positioned(Position::FRONT_RIGHT),
        ChannelLabel::Positioned(Position::LFE1),
        ChannelLabel::Positioned(Position::SIDE_LEFT),
        ChannelLabel::Positioned(Position::SIDE_RIGHT),
        ChannelLabel::Positioned(Position::FRONT_CENTER),
      ]
      .into_boxed_slice(),
    );
    let custom_tracks: Vec<Vec<f32>> = (0..6).map(|c| vec![(c + 1) as f32 / 10.0; 16]).collect();
    let custom_interleaved = interleave_tracks(&custom_tracks);
    let mut accum = MultiAccum::new(ChannelMode::Center, sr);
    accum.push_packet(&custom_interleaved, &custom).unwrap();
    assert!(accum.has_center_buf());
    let got = accum.finish().unwrap();
    assert_eq!(got.selection.selected_source, SelectedSource::FrontCenter);
    assert_eq!(bits(&got.pcm), bits(&custom_tracks[5]));

    // 5. Mid-stream label change with same channel count drops center and keeps mixed audio.
    let p1 = interleave_tracks(&vec![vec![0.6; 4]; 6]);
    let p2 = interleave_tracks(&vec![vec![0.3; 4]; 6]);
    let p3 = interleave_tracks(&vec![vec![-0.3; 4]; 6]);
    let mut accum = MultiAccum::new(ChannelMode::AutoCenter, sr);
    accum.push_packet(&p1, &layouts::CHANNEL_LAYOUT_5P1_SIDE).unwrap();
    assert!(accum.has_center_buf());
    accum.push_packet(&p2, &layouts::CHANNEL_LAYOUT_5P1).unwrap();
    assert!(!accum.has_center_buf(), "must drop center buffer after label change");
    accum.push_packet(&p3, &layouts::CHANNEL_LAYOUT_5P1).unwrap();
    let got = accum.finish().unwrap();
    assert_eq!(got.selection.selected_source, SelectedSource::Mix);
    assert_eq!(got.selection.fallback_reason, Some(FallbackReason::UnknownLayout));
    assert_eq!(got.selection.channel_count, 6);
    assert_eq!(got.selection.layout, "none");
    assert_eq!(got.pcm.len(), 12);
    assert!((got.pcm[0] - 0.6).abs() < 1e-6);
    assert!((got.pcm[4] - 0.3).abs() < 1e-6);
    assert!((got.pcm[8] + 0.3).abs() < 1e-6);

    // 6. Mid-stream channel count change errors explicitly.
    let mut accum = MultiAccum::new(ChannelMode::AutoCenter, sr);
    accum.push_packet(&p1, &layouts::CHANNEL_LAYOUT_5P1_SIDE).unwrap();
    let err =
      accum.push_packet(&[0.1, 0.2], &layouts::CHANNEL_LAYOUT_STEREO).unwrap_err().to_string();
    assert_eq!(err, "audio channel count changed mid-stream from 6 to 2");

    // 7. Mono passthrough remains bit-exact; mono with mid-stream label change sanitizes cleanly.
    let raw_mono = vec![-1.0f32, -0.0, 0.12345679, 0.9999695];
    let mut accum = MultiAccum::new(ChannelMode::AutoCenter, sr);
    accum.push_packet(&raw_mono, &layouts::CHANNEL_LAYOUT_MONO).unwrap();
    let got = accum.finish().unwrap();
    assert_eq!(got.selection.selected_source, SelectedSource::MonoPassthrough);
    assert_eq!(bits(&got.pcm), bits(&raw_mono));

    let dirty_mono = vec![2.5f32, f32::NAN];
    let alt_mono =
      Channels::Custom(vec![ChannelLabel::Positioned(Position::FRONT_CENTER)].into_boxed_slice());
    let mut accum = MultiAccum::new(ChannelMode::Center, sr);
    accum.push_packet(&dirty_mono, &layouts::CHANNEL_LAYOUT_MONO).unwrap();
    accum.push_packet(&[-2.5, 0.5], &alt_mono).unwrap();
    let got = accum.finish().unwrap();
    assert_eq!(got.selection.fallback_reason, Some(FallbackReason::UnknownLayout));
    assert_eq!(got.pcm, [1.0, 0.0, -1.0, 0.5]);

    // 8. auto_center_owned matches select_auto_center on dirty samples (NaN, inf, out-of-range).
    let dirty_center = vec![f32::NAN, f32::INFINITY, 2.5, -2.5, 0.25];
    let dirty_mix = vec![f32::NEG_INFINITY, f32::NAN, -2.0, 2.0, 0.1];
    let owned =
      channels::auto_center_owned(dirty_center.clone(), dirty_mix.clone(), &layout, sr).unwrap();
    let slice = select_auto_center(&dirty_center, &dirty_mix, &layout, sr).unwrap();
    assert_eq!(owned.selection, slice.selection);
    assert_eq!(bits(&owned.pcm), bits(&slice.pcm));
  }
}
