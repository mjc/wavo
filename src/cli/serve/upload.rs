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
  let mut pcm = Vec::new();
  let found = http::multipart_stream(r, w, head, MAX_BODY, field, fields, |filename, reader| {
    stream_audio(reader, extension(filename), raw, channel, &mut pcm)
  })?;
  let Some(selection) = found else {
    return Err(fail(400, format!("send the audio in the form field {field}")));
  };
  Ok((pcm, selection))
}

/// Streams the multipart form's audio field `field` into `out` as it decodes, collecting small
/// fields; `out` returning [`ControlFlow::Break`] stops decoding and drains the rest.
#[allow(clippy::too_many_arguments)]
pub(super) fn stream_form_audio_into<R: BufRead + Send + Sync>(
  r: &mut R,
  w: &mut impl Write,
  head: &Head,
  field: &str,
  raw: bool,
  channel: audio::ChannelMode,
  fields: &mut Vec<(String, Vec<u8>)>,
  mut out: impl FnMut(&[f32]) -> ControlFlow<()>,
) -> Res<()> {
  let found = http::multipart_stream(r, w, head, MAX_BODY, field, fields, |filename, reader| {
    stream_audio_into(reader, extension(filename), raw, channel, &mut out)
  })?;
  if found.is_none() {
    return Err(fail(400, format!("send the audio in the form field {field}")));
  }
  Ok(())
}

/// Reads a request's audio part into `pcm`, streaming it: `raw` 16 kHz mono 16-bit PCM, or a
/// file `ext` names the format of. Returns `ChannelSelection` only for `AutoCenter`.
pub(super) fn stream_audio<R: BufRead + Send + Sync>(
  reader: &mut http::FileReader<'_, '_, R>,
  ext: Option<&str>,
  raw: bool,
  channel: audio::ChannelMode,
  pcm: &mut Vec<f32>,
) -> Res<Option<audio::ChannelSelection>> {
  stream_audio_into(reader, ext, raw, channel, &mut |samples| {
    pcm.extend_from_slice(samples);
    ControlFlow::Continue(())
  })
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
  if raw {
    let (mut carry, mut total, mut buf, mut samples) = (None, 0usize, [0u8; 8192], Vec::new());
    loop {
      let n = reader.read(&mut buf).map_err(|e| fail(400, format!("reading the audio: {e}")))?;
      if n == 0 {
        return Ok(None);
      }
      samples.clear();
      pcm16(&buf[..n], &mut carry, &mut samples);
      total = total.saturating_add(samples.len());
      if total > MAX_AUDIO * 16_000 {
        return Err(fail(400, format!("the audio is over {} hours", MAX_AUDIO / 3600)));
      }
      if out(&samples).is_break() {
        return Ok(None);
      }
    }
  }

  if channel != audio::ChannelMode::Mix {
    // Channel selection needs the whole interleaved track: hold the upload, not a temp file.
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes).map_err(|e| fail(400, format!("reading the audio: {e}")))?;
    let selected =
      audio::decode_bytes_channel(bytes, ext, MAX_AUDIO, channel).map_err(decode_error)?;
    // Retry counts go to the request log; auto-center metadata also attaches to JSON formats.
    if let Some(note) = selected.selection.fallback_note() {
      eprintln!("channel {note}");
    }
    let _ = out(&selected.pcm);
    return Ok((channel == audio::ChannelMode::AutoCenter).then_some(selected.selection));
  }

  let source = StreamSource { reader };
  audio::decode_stream(Box::new(source), ext, MAX_AUDIO, out).map_err(decode_error)?;
  Ok(None)
}
