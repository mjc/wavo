// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
use std::io::{self, BufRead, Read, Seek, SeekFrom, Write};
use std::ops::ControlFlow;

use symphonia::core::io::MediaSource;

use super::options::extension;
use super::{MAX_AUDIO, MAX_BODY};
use crate::audio;
use crate::http::{self, Fail, Head, Res, fail};

/// Appends `samples` to `buf`, growing geometrically up to `limit` (when set) so a rolling
/// staging buffer does not double to 2× `limit` right before handing off to `Stream`.
pub(super) fn extend_capped(buf: &mut Vec<f32>, samples: &[f32], limit: Option<usize>) {
  if let Some(limit) = limit {
    let need = buf.len().saturating_add(samples.len());
    if need > buf.capacity() {
      let grow = buf.capacity().max(65_536).saturating_mul(2).min(limit).max(need);
      buf.reserve_exact(grow - buf.len());
    }
  }
  buf.extend_from_slice(samples);
}

/// Lossless PCM16 counterpart to [`extend_capped`].
pub(super) fn extend_capped_i16(buf: &mut Vec<i16>, samples: &[i16], limit: Option<usize>) {
  if let Some(limit) = limit {
    let need = buf.len().saturating_add(samples.len());
    if need > buf.capacity() {
      let grow = buf.capacity().max(65_536).saturating_mul(2).min(limit).max(need);
      buf.reserve_exact(grow - buf.len());
    }
  }
  buf.extend_from_slice(samples);
}

/// A decode error as an HTTP failure: a format wavo doesn't read is 415, anything else 400.
fn decode_error(e: anyhow::Error) -> Fail {
  match e.is::<audio::Unsupported>() {
    true => fail(415, "the audio is not wav, mp3, m4a, flac or ogg (Vorbis): convert it first"),
    false => fail(400, format!("decoding the audio: {e:#}")),
  }
}

/// A request's audio part as a `MediaSource`: read as it arrives, and never seekable.
struct StreamSource<'a, 'p, 'm, R: BufRead> {
  reader: &'a mut http::FileReader<'p, 'm, R>,
}

impl<R: BufRead> Read for StreamSource<'_, '_, '_, R> {
  fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
    self.reader.read(buf)
  }
}

impl<R: BufRead> Seek for StreamSource<'_, '_, '_, R> {
  fn seek(&mut self, _: SeekFrom) -> io::Result<u64> {
    Err(io::Error::new(io::ErrorKind::Unsupported, "the request's audio can't seek"))
  }
}

impl<R: BufRead + Send + Sync> MediaSource for StreamSource<'_, '_, '_, R> {
  fn is_seekable(&self) -> bool {
    false
  }

  fn byte_len(&self) -> Option<u64> {
    None
  }
}

/// Appends the little-endian 16-bit samples of `bytes` to `out`, keeping an odd last byte for
/// the next chunk.
pub(super) fn pcm16(bytes: &[u8], carry: &mut Option<u8>, out: &mut Vec<f32>) {
  let mut bytes = bytes;
  if let Some(odd) = carry.take() {
    let Some((&first, rest)) = bytes.split_first() else {
      *carry = Some(odd);
      return;
    };
    out.push(i16::from_le_bytes([odd, first]) as f32 / 32768.0);
    bytes = rest;
  }
  let (pairs, rest) = bytes.as_chunks::<2>();
  out.extend(pairs.iter().map(|&s| i16::from_le_bytes(s) as f32 / 32768.0));
  if let Some(&last) = rest.first() {
    *carry = Some(last);
  }
}

/// Lossless native-`i16` counterpart to [`pcm16`].
fn pcm16_raw(bytes: &[u8], carry: &mut Option<u8>, out: &mut Vec<i16>) {
  let mut bytes = bytes;
  if let Some(odd) = carry.take() {
    let Some((&first, rest)) = bytes.split_first() else {
      *carry = Some(odd);
      return;
    };
    out.push(i16::from_le_bytes([odd, first]));
    bytes = rest;
  }
  let (pairs, rest) = bytes.as_chunks::<2>();
  out.extend(pairs.iter().map(|&s| i16::from_le_bytes(s)));
  if let Some(&last) = rest.first() {
    *carry = Some(last);
  }
}

/// Multipart audio extraction options shared by [`stream_form_audio_at_rate`] and
/// [`stream_form_audio_samples_into`].
#[derive(Clone, Copy)]
pub(super) struct FormAudio<'a> {
  pub(super) field: &'a str,
  pub(super) raw: bool,
  pub(super) channel: audio::ChannelMode,
}

/// Streams the multipart form's audio field `field` into 16 kHz mono PCM, collecting small fields.
/// Returns `ChannelSelection` only when `channel == ChannelMode::AutoCenter`.
pub(super) fn stream_form_audio<R: BufRead + Send + Sync>(
  r: &mut R,
  w: &mut impl Write,
  head: &Head,
  field: &str,
  raw: bool,
  channel: audio::ChannelMode,
  fields: &mut Vec<(String, Vec<u8>)>,
) -> Res<(Vec<f32>, Option<audio::ChannelSelection>)> {
  stream_form_audio_at_rate(r, w, head, FormAudio { field, raw, channel }, 16_000, fields)
}

/// [`stream_form_audio`] targeting an explicit output sample rate `target_rate` Hz.
pub(super) fn stream_form_audio_at_rate<R: BufRead + Send + Sync>(
  r: &mut R,
  w: &mut impl Write,
  head: &Head,
  audio: FormAudio<'_>,
  target_rate: usize,
  fields: &mut Vec<(String, Vec<u8>)>,
) -> Res<(Vec<f32>, Option<audio::ChannelSelection>)> {
  let found =
    http::multipart_stream(r, w, head, MAX_BODY, audio.field, fields, |filename, reader| {
      stream_audio_at_rate(reader, extension(filename), audio.raw, audio.channel, target_rate)
    })?;
  let Some(audio) = found else {
    return Err(fail(400, format!("send the audio in the form field {}", audio.field)));
  };
  Ok(audio)
}

/// Streams the multipart form's audio field `audio.field` into `out` as native PCM16 for plain
/// 16 kHz mono PCM16 WAV / raw PCM16, and full-precision `f32` for every other format.
pub(super) fn stream_form_audio_samples_into<R: BufRead + Send + Sync>(
  r: &mut R,
  w: &mut impl Write,
  head: &Head,
  audio: FormAudio<'_>,
  fields: &mut Vec<(String, Vec<u8>)>,
  mut out: impl FnMut(audio::AudioSamples<'_>) -> ControlFlow<()>,
) -> Res<()> {
  let found =
    http::multipart_stream(r, w, head, MAX_BODY, audio.field, fields, |filename, reader| {
      stream_audio_samples_into(reader, extension(filename), audio.raw, audio.channel, &mut out)
    })?;
  if found.is_none() {
    return Err(fail(400, format!("send the audio in the form field {}", audio.field)));
  }
  Ok(())
}

/// Streams a request's 16 kHz mono audio as [`audio::AudioSamples`], keeping plain PCM16 lossless.
pub(super) fn stream_audio_samples_into<R: BufRead + Send + Sync>(
  reader: &mut http::FileReader<'_, '_, R>,
  ext: Option<&str>,
  raw: bool,
  channel: audio::ChannelMode,
  out: &mut impl FnMut(audio::AudioSamples<'_>) -> ControlFlow<()>,
) -> Res<Option<audio::ChannelSelection>> {
  if raw {
    stream_raw_pcm16_i16(reader, out)?;
    return Ok(None);
  }
  if channel != audio::ChannelMode::Mix {
    let selected = decode_selected_channel(reader, ext, channel, 16_000)?;
    let _ = out(audio::AudioSamples::F32(&selected.pcm));
    return Ok((channel == audio::ChannelMode::AutoCenter).then_some(selected.selection));
  }
  let source = StreamSource { reader };
  audio::decode_stream_samples(Box::new(source), ext, MAX_AUDIO, out).map_err(decode_error)?;
  Ok(None)
}

fn stream_raw_pcm16_i16<R: BufRead + Send + Sync>(
  reader: &mut http::FileReader<'_, '_, R>,
  out: &mut impl FnMut(audio::AudioSamples<'_>) -> ControlFlow<()>,
) -> Res<()> {
  let (mut carry, mut total, mut buf, mut samples) = (None, 0usize, [0u8; 8192], Vec::new());
  loop {
    let n = reader.read(&mut buf).map_err(|e| fail(400, format!("reading the audio: {e}")))?;
    if n == 0 {
      return Ok(());
    }
    samples.clear();
    pcm16_raw(&buf[..n], &mut carry, &mut samples);
    total = total.saturating_add(samples.len());
    if total > MAX_AUDIO * 16_000 {
      return Err(fail(400, format!("the audio is over {} hours", MAX_AUDIO / 3600)));
    }
    if out(audio::AudioSamples::I16(&samples)).is_break() {
      return Ok(());
    }
  }
}

/// Decodes a non-`Mix` upload into an owned [`audio::SelectedAudio`] without buffering a second
/// PCM copy, prepending any already-probed `prefix` bytes before reading the rest from `reader`.
pub(super) fn decode_selected_channel_prefixed<R: BufRead + Send + Sync>(
  prefix: Vec<u8>,
  reader: &mut http::FileReader<'_, '_, R>,
  ext: Option<&str>,
  channel: audio::ChannelMode,
  target_rate: usize,
) -> Res<audio::SelectedAudio> {
  // Channel selection needs the whole interleaved track: hold the upload, not a temp file.
  let mut bytes = prefix;
  reader.read_to_end(&mut bytes).map_err(|e| fail(400, format!("reading the audio: {e}")))?;
  let selected = audio::decode_bytes_channel_at_rate(bytes, ext, MAX_AUDIO, channel, target_rate)
    .map_err(decode_error)?;
  // Retry counts go to the request log; auto-center metadata also attaches to JSON formats.
  if let Some(note) = selected.selection.fallback_note() {
    eprintln!("channel {note}");
  }
  Ok(selected)
}

fn decode_selected_channel<R: BufRead + Send + Sync>(
  reader: &mut http::FileReader<'_, '_, R>,
  ext: Option<&str>,
  channel: audio::ChannelMode,
  target_rate: usize,
) -> Res<audio::SelectedAudio> {
  decode_selected_channel_prefixed(Vec::new(), reader, ext, channel, target_rate)
}

/// Reads a request's audio part at `target_rate` Hz, returning owned PCM: `raw` 16 kHz mono
/// 16-bit PCM (resampled when `target_rate != 16_000`), or a file `ext` names the format of.
/// Returns `ChannelSelection` only for `AutoCenter`.
pub(super) fn stream_audio_at_rate<R: BufRead + Send + Sync>(
  reader: &mut http::FileReader<'_, '_, R>,
  ext: Option<&str>,
  raw: bool,
  channel: audio::ChannelMode,
  target_rate: usize,
) -> Res<(Vec<f32>, Option<audio::ChannelSelection>)> {
  if raw && target_rate != 16_000 {
    let mut pcm_16k = Vec::new();
    stream_raw_pcm16(reader, &mut |samples| {
      pcm_16k.extend_from_slice(samples);
      ControlFlow::Continue(())
    })?;
    let resampled = audio::resample_mono(&pcm_16k, 16_000, target_rate).map_err(decode_error)?;
    return Ok((resampled, None));
  }
  if !raw && channel != audio::ChannelMode::Mix {
    let selected = decode_selected_channel(reader, ext, channel, target_rate)?;
    let selection = (channel == audio::ChannelMode::AutoCenter).then_some(selected.selection);
    return Ok((selected.pcm, selection));
  }
  let mut pcm = Vec::new();
  let selection = stream_audio_into_at_rate(reader, ext, raw, channel, target_rate, &mut |s| {
    pcm.extend_from_slice(s);
    ControlFlow::Continue(())
  })?;
  Ok((pcm, selection))
}

fn stream_raw_pcm16<R: BufRead + Send + Sync>(
  reader: &mut http::FileReader<'_, '_, R>,
  out: &mut impl FnMut(&[f32]) -> ControlFlow<()>,
) -> Res<()> {
  let (mut carry, mut total, mut buf, mut samples) = (None, 0usize, [0u8; 8192], Vec::new());
  loop {
    let n = reader.read(&mut buf).map_err(|e| fail(400, format!("reading the audio: {e}")))?;
    if n == 0 {
      return Ok(());
    }
    samples.clear();
    pcm16(&buf[..n], &mut carry, &mut samples);
    total = total.saturating_add(samples.len());
    if total > MAX_AUDIO * 16_000 {
      return Err(fail(400, format!("the audio is over {} hours", MAX_AUDIO / 3600)));
    }
    if out(&samples).is_break() {
      return Ok(());
    }
  }
}

/// Reads a request's audio part, handing 16 kHz mono chunks to `out` as they decode. Returning
/// `ControlFlow::Break(())` stops decoding early; `multipart_stream` drains the remaining bytes.
/// Returns `ChannelSelection` only when `channel == ChannelMode::AutoCenter`.
pub(super) fn stream_audio_into<R: BufRead + Send + Sync>(
  reader: &mut http::FileReader<'_, '_, R>,
  ext: Option<&str>,
  raw: bool,
  channel: audio::ChannelMode,
  out: &mut impl FnMut(&[f32]) -> ControlFlow<()>,
) -> Res<Option<audio::ChannelSelection>> {
  stream_audio_into_at_rate(reader, ext, raw, channel, 16_000, out)
}

/// [`stream_audio_into`] targeting an explicit output sample rate `target_rate` Hz.
pub(super) fn stream_audio_into_at_rate<R: BufRead + Send + Sync>(
  reader: &mut http::FileReader<'_, '_, R>,
  ext: Option<&str>,
  raw: bool,
  channel: audio::ChannelMode,
  target_rate: usize,
  out: &mut impl FnMut(&[f32]) -> ControlFlow<()>,
) -> Res<Option<audio::ChannelSelection>> {
  if raw {
    if target_rate == 16_000 {
      stream_raw_pcm16(reader, out)?;
    } else {
      let mut pcm_16k = Vec::new();
      stream_raw_pcm16(reader, &mut |samples| {
        pcm_16k.extend_from_slice(samples);
        ControlFlow::Continue(())
      })?;
      let resampled = audio::resample_mono(&pcm_16k, 16_000, target_rate).map_err(decode_error)?;
      drop(pcm_16k);
      let _ = out(&resampled);
    }
    return Ok(None);
  }

  if channel != audio::ChannelMode::Mix {
    let selected = decode_selected_channel(reader, ext, channel, target_rate)?;
    let _ = out(&selected.pcm);
    return Ok((channel == audio::ChannelMode::AutoCenter).then_some(selected.selection));
  }

  let source = StreamSource { reader };
  audio::decode_stream_at_rate(Box::new(source), ext, MAX_AUDIO, target_rate, out)
    .map_err(decode_error)?;
  Ok(None)
}
