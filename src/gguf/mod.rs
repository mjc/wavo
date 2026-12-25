// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! GGUF v3 reader: metadata from the header,
//! F32/F16/BF16/Q8_0/Q5_0/Q4_0/Q4_1/Q5_1/Q4_K/Q5_K/Q6_K tensors streamed from the file.
//!
//! A file may come from any link, so the header is checked against the file's size as it is read:
//! every count, length and offset, each tensor's data range, and its byte size from its shape and
//! type. A crafted or truncated header is an error, never a panic, a read past the file or an
//! allocation the file doesn't back. The checks run once, at load; tensor reads trust them.

use std::collections::HashMap;
use std::fmt::Debug;
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::path::Path;

use crate::error::{Error, Result, bail};

mod blocks;
#[cfg(test)]
mod testing;

use blocks::{
  decode_bf16, decode_f16, decode_f32, decode_q4_0, decode_q4_1, decode_q4_k, decode_q5_0,
  decode_q5_1, decode_q5_k, decode_q6_k, decode_q8_0,
};
pub(crate) use blocks::{
  q4_0_packed, q4_1_packed, q4_codes, q4k_codes, q4k_dm_bytes, q4k_group_dm, q4k_packed,
  q5_1_packed, q5_codes, q5_packed, q5k_codes, q5k_scales, q6k_codes, q6k_packed, q6k_scales,
  scale_min_k4,
};
#[cfg(test)]
pub(crate) use testing::{
  TestValue, pack_scales_k4, q5k_block, quantize_q4_0, quantize_q4_1, quantize_q4_k,
  quantize_q4_k_gptq, quantize_q4_k_weighted, quantize_q5_0, quantize_q5_1, write_q4_k, write_q5_0,
};
#[cfg(test)]
use testing::{pack_qs_k4, q4k_scales};

/// The longest header read, metadata and tensor infos: a few MiB in every model, a vocabulary of
/// 150k tokens with its merges included.
pub const MAX_HEADER: usize = 64 << 20;

/// What `open` reads first: the whole header of most models.
const FIRST: usize = 1 << 20;

/// ggml's `GGML_MAX_DIMS`.
const MAX_DIMS: usize = 4;

/// One block of a tensor type in the file.
pub(crate) struct FileLayout {
  /// Elements in one block.
  pub elems: usize,
  /// Bytes of one block.
  pub bytes: usize,
  /// A row holds a whole multiple of this many elements.
  pub row_multiple: usize,
}

/// The tensor types wavo reads, one row each: its ggml id, block layout and the decoder of one
/// block. A cloned format reuses another's decoder instead of adding a `to_f32` match arm.
macro_rules! types {
  ($(
    $(#[$attr:meta])*
    $name:ident = $id:literal, $elems:literal, $bytes:literal, $row:literal, $decode:ident;
  )*) => {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Type {
      $(
        $(#[$attr])*
        $name,
      )*
    }

    impl Type {
      fn from_ggml(id: u32) -> Option<Self> {
        match id {
          $($id => Some(Self::$name),)*
          _ => None,
        }
      }

      /// The file layout of one block of this type.
      pub(crate) const fn layout(self) -> FileLayout {
        match self {
          $(Self::$name => FileLayout { elems: $elems, bytes: $bytes, row_multiple: $row },)*
        }
      }

      /// The function decoding one block into its `layout().elems` f32 values.
      const fn decode(self) -> fn(&[u8], &mut [f32]) {
        match self {
          $(Self::$name => $decode,)*
        }
      }

      /// The readable names in declaration order, for the error that names them.
      fn readable() -> String {
        const NAMES: &[&str] = &[$(stringify!($name)),*];
        let (last, rest) = NAMES.split_last().unwrap();
        format!("{} and {last}", rest.join(", "))
      }
    }

    /// ggml type id of `ty`.
    #[cfg(test)]
    fn ggml_id(ty: Type) -> u32 {
      match ty {
        $(Type::$name => $id,)*
      }
    }
  };
}

types! {
  F32 = 0, 1, 4, 1, decode_f32;
  F16 = 1, 1, 2, 1, decode_f16;
  /// bfloat16: the high 16 bits of an f32, so a value is `f32::from_bits(u16 << 16)`.
  BF16 = 30, 1, 2, 1, decode_bf16;
  /// Blocks of 32 weights: f16 scale + 32 × i8 (34 bytes).
  Q8_0 = 8, 32, 34, 32, decode_q8_0;
  /// Blocks of 32 weights: f16 scale, 4 high-bit bytes, 16 low nibbles (22 bytes). A weight is
  /// `(code - 16) · scale`, with `code` in 0..31.
  Q5_0 = 6, 32, 22, 32, decode_q5_0;
  /// Blocks of 32 weights: f16 scale and 16 bytes of nibbles (18 bytes). A weight is
  /// `(code - 8) · scale`, with `code` in 0..15.
  Q4_0 = 2, 32, 18, 32, decode_q4_0;
  /// Blocks of 32 weights: f16 scale, f16 minimum, 16 bytes of nibbles (20 bytes). A weight is
  /// `code · scale + minimum`, with `code` in 0..15.
  Q4_1 = 3, 32, 20, 32, decode_q4_1;
  /// Blocks of 32 weights: f16 scale, f16 minimum, 4 high-bit bytes, 16 low nibbles (24 bytes). A
  /// weight is `code · scale + minimum`, with `code` in 0..31.
  Q5_1 = 7, 32, 24, 32, decode_q5_1;
  /// Blocks of 256 weights: f16 superblock scale, f16 superblock minimum, 12 bytes of 6-bit
  /// scales and minimums, 128 bytes of nibbles (144 bytes). A weight is
  /// `code · d · scale - dmin · min`, with `code` in 0..15 and `scale` and `min` in 0..63. The
  /// element count is a multiple of 256. Blocks follow weight order, so a row whose length is not
  /// a multiple of 256 shares a block with the next row.
  #[allow(non_camel_case_types)]
  Q4_K = 12, 256, 144, 32, decode_q4_k;
  /// Blocks of 256 weights: f16 superblock scale, f16 superblock minimum, 12 bytes of 6-bit
  /// scales and minimums, 32 high-bit bytes, 128 low nibbles (176 bytes). A weight is
  /// `code · d · scale - dmin · min`, with `code` in 0..31 and `scale` and `min` in 0..63. The
  /// element count is a multiple of 256. Blocks follow weight order, so a row whose length is not
  /// a multiple of 256 shares a block with the next row.
  #[allow(non_camel_case_types)]
  Q5_K = 13, 256, 176, 256, decode_q5_k;
  /// Blocks of 256 weights: 128 low-nibble bytes, 64 high-bit bytes, 16 i8 scales, one f16
  /// superblock scale (210 bytes). A weight is `d · scale · (code - 32)`, with `code` in 0..63
  /// and `scale` a signed i8. Sixteen weights share a scale. The element count is a multiple of
  /// 256. Blocks follow weight order, so a row whose length is not a multiple of 256 shares a
  /// block with the next row.
  #[allow(non_camel_case_types)]
  Q6_K = 14, 256, 210, 256, decode_q6_k;
}

impl Type {
  /// The bytes of a tensor of ggml-order `dims`; `None` when they pass `usize`, when a row isn't
  /// a whole number of blocks, as ggml requires, or when the flat tensor isn't.
  fn bytes(self, dims: &[usize]) -> Option<usize> {
    let n = dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?;
    let FileLayout { elems, bytes, row_multiple } = self.layout();
    if row_multiple > 1 && !dims.first().is_some_and(|row| row.is_multiple_of(row_multiple)) {
      return None;
    }
    if !n.is_multiple_of(elems) {
      return None;
    }
    (n / elems).checked_mul(bytes)
  }
}

/// The name of a ggml type wavo doesn't read, for the error that names it.
fn type_name(id: u32) -> String {
  let name = match id {
    9 => "Q8_1",
    10 => "Q2_K",
    11 => "Q3_K",
    15 => "Q8_K",
    30 => "BF16",
    _ => return format!("ggml type {id}"),
  };
  name.into()
}

/// A metadata value, decoded from the header when a model reads it.
#[derive(Debug, Clone, Copy)]
pub enum Value<'a> {
  /// Any integer type: no model reads a u64 above `i64::MAX`.
  Int(i64),
  Float(f64),
  Bool(bool),
  /// `None` when not UTF-8.
  Str(Option<&'a str>),
  /// Items of GGUF type `item`, read by `Gguf::array`.
  Array {
    item: u32,
    len: usize,
  },
}

/// A metadata type that models read: `u32`, `i32`, `f32`, `bool` or `&str`.
pub trait Meta<'a>: Sized {
  fn from(v: Value<'a>) -> Option<Self>;
}

impl Meta<'_> for u32 {
  fn from(v: Value) -> Option<Self> {
    if let Value::Int(v) = v { v.try_into().ok() } else { None }
  }
}

impl Meta<'_> for i32 {
  fn from(v: Value) -> Option<Self> {
    if let Value::Int(v) = v { v.try_into().ok() } else { None }
  }
}

impl Meta<'_> for f32 {
  fn from(v: Value) -> Option<Self> {
    if let Value::Float(v) = v { Some(v as f32) } else { None }
  }
}

impl Meta<'_> for bool {
  fn from(v: Value) -> Option<Self> {
    if let Value::Bool(v) = v { Some(v) } else { None }
  }
}

impl<'a> Meta<'a> for &'a str {
  fn from(v: Value<'a>) -> Option<Self> {
    if let Value::Str(s) = v { s } else { None }
  }
}

struct Info {
  dims: Vec<usize>,
  /// The ggml type id of one wavo doesn't read: an error only when the tensor is read.
  ty: std::result::Result<Type, u32>,
  /// From the start of the data section, a multiple of the alignment.
  offset: usize,
  /// Bytes, from `dims` and `ty`; 0 for a type wavo doesn't read.
  size: usize,
}

/// An open file read by position, so parallel layer loaders share one descriptor instead of
/// opening, seeking, reading and closing the file for every tensor.
struct Source {
  #[cfg(any(unix, windows))]
  file: File,
  /// Platforms without positioned reads take turns seeking and reading.
  #[cfg(not(any(unix, windows)))]
  file: std::sync::Mutex<File>,
}

impl Source {
  fn new(file: File) -> Self {
    #[cfg(any(unix, windows))]
    {
      Self { file }
    }
    #[cfg(not(any(unix, windows)))]
    {
      Self { file: std::sync::Mutex::new(file) }
    }
  }

  /// Fills `buf` with the file's bytes at `offset`, however short each read is.
  fn read_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
      use std::os::unix::fs::FileExt;
      fill(|b, at| self.file.read_at(b, at), buf, offset)
    }
    #[cfg(windows)]
    {
      use std::os::windows::fs::FileExt;
      fill(|b, at| self.file.seek_read(b, at), buf, offset)
    }
    #[cfg(not(any(unix, windows)))]
    {
      use std::io::{Seek, SeekFrom};
      let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
      file.seek(SeekFrom::Start(offset))?;
      file.read_exact(buf)
    }
  }
}

/// Fills `buf` from `offset` with `read`, which may read short or be interrupted.
#[cfg(any(unix, windows))]
fn fill(
  mut read: impl FnMut(&mut [u8], u64) -> std::io::Result<usize>,
  buf: &mut [u8],
  offset: u64,
) -> std::io::Result<()> {
  let mut done = 0;
  while done < buf.len() {
    match read(&mut buf[done..], offset + done as u64) {
      Ok(0) => return Err(ErrorKind::UnexpectedEof.into()),
      Ok(n) => done += n,
      Err(e) if e.kind() == ErrorKind::Interrupted => {}
      Err(e) => return Err(e),
    }
  }
  Ok(())
}

pub struct Gguf {
  /// The open file tensors are read from, by position so layers load in parallel; `None` for a
  /// header alone, whose tensors past `head` read as zeros: `Model::load`'s checks without the
  /// data (`crate::check`).
  file: Option<Source>,
  /// The start of the file, at least the header; tensors inside it are read from here.
  head: Vec<u8>,
  /// Per key the value's GGUF type and its offset in `head`. Values are decoded when read, so a
  /// vocabulary nobody reads costs nothing.
  meta: HashMap<String, (u32, usize)>,
  tensors: HashMap<String, Info>,
  data: usize,
}

/// Why a header didn't parse from the bytes given.
#[derive(Debug)]
pub enum Parse {
  /// The header goes on past them: it needs at least this many bytes of the file.
  Short(usize),
  /// It is not a GGUF wavo reads, or corrupt.
  Bad(Error),
}

impl Parse {
  fn into_error(self) -> Error {
    match self {
      Self::Short(_) => Error::Model("truncated GGUF header".into()),
      Self::Bad(e) => e,
    }
  }
}

/// `Parse::Bad` with a formatted `Error::Model`.
macro_rules! bad {
  ($($arg:tt)*) => {
    return Err(Parse::Bad(Error::Model(format!($($arg)*))))
  };
}

/// A header's maps, checked against the file's size.
struct Parsed {
  meta: HashMap<String, (u32, usize)>,
  tensors: HashMap<String, Info>,
  data: usize,
}

/// A file's header from its first bytes `head`, the file `len` bytes long.
fn parse(head: &[u8], len: u64) -> std::result::Result<Parsed, Parse> {
  let mut r = Reader { bytes: head, pos: 0, len };
  if r.take(4)? != b"GGUF" {
    bad!("not a GGUF file");
  }
  let version = r.u32()?;
  if version != 3 {
    bad!("unsupported GGUF version {version}");
  }
  let (n_tensors, n_meta) = (r.u64()?, r.u64()?);
  // A key takes at least 13 bytes (its length, type and a value of one), a tensor 24 (its name's
  // length, dimension count, type and offset).
  if n_meta > len / 13 || n_tensors > len / 24 {
    bad!("the header lists {n_meta} keys and {n_tensors} tensors, more than {len} bytes hold");
  }

  let mut meta = HashMap::new();
  for _ in 0..n_meta {
    let key = r.string()?;
    let ty = r.u32()?;
    let pos = r.pos;
    r.skip(ty)?;
    if meta.insert(key.clone(), (ty, pos)).is_some() {
      bad!("metadata key {key} twice");
    }
  }

  let mut tensors = HashMap::new();
  for _ in 0..n_tensors {
    let name = r.string()?;
    let n_dims = r.u32()? as usize;
    if n_dims > MAX_DIMS {
      bad!("tensor {name}: {n_dims} dimensions, at most {MAX_DIMS}");
    }
    let mut dims = Vec::with_capacity(n_dims);
    for _ in 0..n_dims {
      dims.push(usize::try_from(r.u64()?).map_err(|_| r.bad(&name))?);
    }
    // Loaders divide by and index the dims: a weight has at least one, none empty.
    if dims.is_empty() || dims.contains(&0) {
      bad!("tensor {name}: shape {dims:?}");
    }
    let id = r.u32()?;
    let ty = Type::from_ggml(id).ok_or(id);
    let offset = usize::try_from(r.u64()?).map_err(|_| r.bad(&name))?;
    let size = match ty {
      Ok(t) => t.bytes(&dims).ok_or_else(|| r.bad(&format!("{name}: {t:?} of shape {dims:?}")))?,
      Err(_) => 0,
    };
    if tensors.insert(name.clone(), Info { dims, ty, offset, size }).is_some() {
      bad!("tensor {name} twice");
    }
  }

  let align = match meta.get("general.alignment") {
    None => 32,
    Some(&(ty, pos)) => match (Reader { bytes: head, pos, len }).value(ty)? {
      Value::Int(a @ 1..=0x10000) if a.count_ones() == 1 => a as usize,
      v => bad!("general.alignment is {v:?}, not a power of two"),
    },
  };
  let data = r.pos.next_multiple_of(align);
  for (name, t) in &tensors {
    if t.offset % align != 0 {
      bad!("tensor {name}: offset {} is not a multiple of the alignment {align}", t.offset);
    }
    let end = data.checked_add(t.offset).and_then(|start| start.checked_add(t.size));
    if end.is_none_or(|end| end as u64 > len) {
      bad!("tensor {name} runs past the end of the file");
    }
  }
  Ok(Parsed { meta, tensors, data })
}

impl Gguf {
  /// Reads the header only, as many bytes as it takes; tensor data is read when used.
  pub fn open(path: &Path) -> Result<Self> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    let limit = len.min(MAX_HEADER as u64) as usize;
    let (mut head, mut want) = (Vec::new(), limit.min(FIRST));
    loop {
      let old = head.len();
      if want > old {
        head.reserve_exact(want - old);
        head.resize(want, 0);
        file.read_exact(&mut head[old..want]).map_err(|e| match e.kind() {
          ErrorKind::UnexpectedEof => Error::Model("the file shrank while read".into()),
          _ => e.into(),
        })?;
      }

      match parse(&head, len) {
        Ok(p) => return Ok(Self::new(Some(Source::new(file)), head, p)),
        // `want` stays inside the file and `MAX_HEADER`, and advances strictly on every step.
        Err(Parse::Short(need)) => {
          let step = (head.len() / 2).max(FIRST);
          let grown = head.len().checked_add(step).unwrap_or(limit);
          want = need.max(grown).min(limit);
          if want <= head.len() {
            return Err(Parse::Short(need).into_error());
          }
        }
        Err(Parse::Bad(e)) => return Err(e),
      }
    }
  }

  /// The header of a file of `len` bytes from its first bytes, without the file: its tensors read
  /// as zeros. `Parse::Short` asks for more of the file.
  #[cfg(feature = "hub")]
  pub fn from_head(head: &[u8], len: u64) -> std::result::Result<Self, Parse> {
    let p = parse(head, len)?;
    Ok(Self::new(None, head[..p.data.min(head.len())].to_vec(), p))
  }

  /// The header alone, its tensors read as zeros: `Model::load`'s checks without the data.
  #[cfg(any(feature = "hub", test))]
  pub fn without_data(mut self) -> Self {
    self.file = None;
    self.head.truncate(self.data);
    self
  }

  fn new(file: Option<Source>, head: Vec<u8>, p: Parsed) -> Self {
    Self { file, head, meta: p.meta, tensors: p.tensors, data: p.data }
  }

  /// The value of `key`, and a reader past it (at an array's items).
  fn value(&self, key: &str) -> Result<(Reader<'_>, Value<'_>)> {
    let Some(&(ty, pos)) = self.meta.get(key) else { bail!("missing metadata {key}") };
    let mut r = Reader { bytes: &self.head, pos, len: self.head.len() as u64 };
    let v = r.value(ty).map_err(Parse::into_error)?;
    Ok((r, v))
  }

  /// The metadata value `key` as a `T`.
  pub fn get<'a, T: Meta<'a>>(&'a self, key: &str) -> Result<T> {
    let (_, v) = self.value(key)?;
    match T::from(v) {
      Some(v) => Ok(v),
      None => bail!("metadata {key}: expected {}, got {v:?}", std::any::type_name::<T>()),
    }
  }

  /// The metadata value `key` as a `T`, or `None` when the file has no `key`.
  pub fn optional<'a, T: Meta<'a>>(&'a self, key: &str) -> Result<Option<T>> {
    if !self.meta.contains_key(key) {
      return Ok(None);
    }
    self.get(key).map(Some)
  }

  /// Fails unless the metadata value `key` is one of `allowed`.
  pub fn check<'a, T: Meta<'a> + PartialEq + Debug>(
    &'a self,
    key: &str,
    allowed: &[T],
  ) -> Result<()> {
    let got = self.get::<T>(key)?;
    if !allowed.contains(&got) {
      bail!("{key} is {got:?}, only {allowed:?} supported");
    }
    Ok(())
  }

  /// The metadata array `key` as `T`s.
  pub fn array<'a, T: Meta<'a>>(&'a self, key: &str) -> Result<Vec<T>> {
    let (mut r, Value::Array { item, len }) = self.value(key)? else {
      bail!("metadata {key}: expected an array")
    };
    let items = (0..len).map(|_| r.value(item).map(T::from)).collect::<std::result::Result<_, _>>();
    let Some(items) = items.map_err(Parse::into_error)? else {
      bail!("metadata {key}: expected an array of {}", std::any::type_name::<T>())
    };
    Ok(items)
  }

  /// The metadata array `key` as `T`s, empty when the file has no `key`.
  pub fn optional_array<'a, T: Meta<'a>>(&'a self, key: &str) -> Result<Vec<T>> {
    if !self.meta.contains_key(key) {
      return Ok(Vec::new());
    }
    self.array(key)
  }

  /// The ggml-order dims of the tensor `name`.
  pub fn dims(&self, name: &str) -> Result<&[usize]> {
    match self.tensors.get(name) {
      Some(t) => Ok(&t.dims),
      None => bail!("missing tensor {name}"),
    }
  }

  /// The tensor `name`, which must have exactly the ggml-order `dims`.
  pub fn tensor(&self, name: &str, dims: &[usize]) -> Result<Tensor<'_>> {
    let Some(t) = self.tensors.get(name) else { bail!("missing tensor {name}") };
    if t.dims != dims {
      bail!("tensor {name}: shape {:?}, expected {dims:?}", t.dims);
    }
    let ty = match t.ty {
      Ok(ty) => ty,
      Err(id) => {
        bail!("tensor {name} is {}: wavo reads {}", type_name(id), Type::readable())
      }
    };
    Ok(Tensor { dims: &t.dims, ty, gguf: self, start: self.data + t.offset, size: t.size })
  }
}

/// What the CLI needs from a model file's header, read once: the architecture, and whether the
/// file is a diarization model or a voice activity detector.
#[doc(hidden)]
#[derive(Clone, Debug, Default)]
pub struct ModelHeader {
  pub architecture: Option<String>,
  pub diarization: bool,
  pub detector: bool,
}

/// Reads `path`'s GGUF header once, as a [`ModelHeader`]: `general.architecture`, whether
/// `parakeet.arch` is `diarization` and whether `stt.gigaam.head_kind` is `vad`. A file that is not
/// a GGUF wavo reads gives an empty header. Only the header is read, with [`Gguf::open`]'s bounds.
#[doc(hidden)]
pub fn model_header(path: &Path) -> ModelHeader {
  let Ok(g) = Gguf::open(path) else { return ModelHeader::default() };
  let str = |key| g.optional::<&str>(key).ok().flatten().map(str::to_owned);
  ModelHeader {
    architecture: str("general.architecture"),
    diarization: str("parakeet.arch").as_deref() == Some("diarization"),
    detector: str("stt.gigaam.head_kind").as_deref() == Some("vad"),
  }
}

/// The string value of `key` from a header's first bytes `head`, the file `len` bytes long, read
/// as far as they go: the architecture before the rest of a large header arrives.
#[cfg(feature = "hub")]
pub fn peek(head: &[u8], len: u64, key: &str) -> Option<String> {
  let mut r = Reader { bytes: head, pos: 0, len };
  (r.take(4).ok()? == b"GGUF" && r.u32().ok()? == 3).then_some(())?;
  let (_, n_meta) = (r.u64().ok()?, r.u64().ok()?);
  for _ in 0..n_meta {
    let (name, ty) = (r.string().ok()?, r.u32().ok()?);
    if name == key && ty == 8 {
      return String::from_utf8(r.bytes().ok()?.to_vec()).ok();
    }
    r.skip(ty).ok()?;
  }
  None
}

/// A tensor in the file. `dims` are in ggml order: `dims[0]` is the contiguous axis, so a linear
/// weight `[in, out]` is row-major `[out][in]`.
pub struct Tensor<'a> {
  pub dims: &'a [usize],
  pub ty: Type,
  gguf: &'a Gguf,
  start: usize,
  size: usize,
}

impl Tensor<'_> {
  pub fn len(&self) -> usize {
    self.dims.iter().product()
  }

  /// Whether its bytes can be read: not past the header read of a `Gguf` without its file, where
  /// `read` reads nothing and `to_f32` zeros.
  pub fn has_data(&self) -> bool {
    self.gguf.file.is_some() || self.start + self.size <= self.gguf.head.len()
  }

  /// Calls `f(offset, bytes)` on consecutive pieces of the tensor's data of up to `chunk` bytes;
  /// never without data (`has_data`).
  pub fn read(&self, chunk: usize, mut f: impl FnMut(usize, &[u8])) -> Result<()> {
    if let Some(bytes) = self.gguf.head.get(self.start..self.start + self.size) {
      bytes.chunks(chunk).enumerate().for_each(|(i, c)| f(i * chunk, c));
      return Ok(());
    }
    let Some(file) = &self.gguf.file else { return Ok(()) };
    let mut buf = vec![0; chunk.min(self.size)];
    for offset in (0..self.size).step_by(chunk) {
      let piece = &mut buf[..chunk.min(self.size - offset)];
      file.read_at(piece, (self.start + offset) as u64)?;
      f(offset, piece);
    }
    Ok(())
  }

  pub fn to_f32(&self) -> Result<Vec<f32>> {
    if !self.has_data() {
      return Ok(vec![0.0; self.len()]);
    }
    let mut b = Vec::with_capacity(self.size);
    self.read(self.size.max(1), |_, piece| b.extend_from_slice(piece))?;
    let layout = self.ty.layout();
    let decode = self.ty.decode();
    let blocks = b.len() / layout.bytes;
    let mut out = vec![0.0; blocks * layout.elems];
    for (block, values) in b.chunks_exact(layout.bytes).zip(out.chunks_exact_mut(layout.elems)) {
      decode(block, values);
    }
    Ok(out)
  }
}

struct Reader<'a> {
  bytes: &'a [u8],
  pos: usize,
  /// The file's size: a value past it is corrupt, one past `bytes` needs more of the file.
  len: u64,
}

impl<'a> Reader<'a> {
  fn take(&mut self, n: u64) -> std::result::Result<&'a [u8], Parse> {
    let Some(end) = (self.pos as u64).checked_add(n).filter(|&end| end <= self.len) else {
      bad!("truncated GGUF header: a value of {n} bytes at {} runs past the end", self.pos)
    };
    if end > MAX_HEADER as u64 {
      bad!("GGUF header over {} MiB", MAX_HEADER >> 20);
    }
    let Some(s) = self.bytes.get(self.pos..end as usize) else {
      return Err(Parse::Short(end as usize));
    };
    self.pos = end as usize;
    Ok(s)
  }

  /// A corrupt tensor info: a dimension or offset past `usize`, or a shape its type can't have.
  fn bad(&self, what: &str) -> Parse {
    Parse::Bad(Error::Model(format!("tensor {what}: corrupt tensor info at {}", self.pos)))
  }

  fn array<const N: usize>(&mut self) -> std::result::Result<[u8; N], Parse> {
    Ok(self.take(N as u64)?.try_into().unwrap())
  }

  fn u32(&mut self) -> std::result::Result<u32, Parse> {
    Ok(u32::from_le_bytes(self.array()?))
  }

  fn u64(&mut self) -> std::result::Result<u64, Parse> {
    Ok(u64::from_le_bytes(self.array()?))
  }

  fn bytes(&mut self) -> std::result::Result<&'a [u8], Parse> {
    let n = self.u64()?;
    self.take(n)
  }

  fn string(&mut self) -> std::result::Result<String, Parse> {
    Ok(String::from_utf8_lossy(self.bytes()?).into_owned())
  }

  /// Moves past a value of type `ty`. Arrays of arrays are refused, as ggml does: none of the
  /// models has one.
  fn skip(&mut self, ty: u32) -> std::result::Result<(), Parse> {
    let size = |ty| match ty {
      0 | 1 | 7 => Some(1),
      2 | 3 => Some(2),
      4..=6 => Some(4),
      10..=12 => Some(8),
      _ => None,
    };
    match ty {
      8 => _ = self.bytes()?,
      9 => {
        let item = self.u32()?;
        let n = self.u64()?;
        let left = self.len - self.pos as u64;
        match (item, size(item)) {
          (_, Some(size)) => _ = self.take(n.saturating_mul(size))?,
          // Each string takes at least its 8-byte length.
          (8, None) if n <= left / 8 => (0..n).try_for_each(|_| self.bytes().map(drop))?,
          (8, None) => bad!("an array of {n} strings runs past the end of the file"),
          (9, None) => bad!("arrays of arrays are not supported"),
          _ => bad!("unknown GGUF value type {item}"),
        }
      }
      _ => match size(ty) {
        Some(size) => _ = self.take(size)?,
        None => bad!("unknown GGUF value type {ty}"),
      },
    }
    Ok(())
  }

  /// Reads a value of type `ty`; for an array its item type and length, the items follow.
  fn value(&mut self, ty: u32) -> std::result::Result<Value<'a>, Parse> {
    Ok(match ty {
      0 => Value::Int(self.array::<1>()?[0] as i64),
      1 => Value::Int(self.array::<1>()?[0] as i8 as i64),
      2 => Value::Int(u16::from_le_bytes(self.array()?) as i64),
      3 => Value::Int(i16::from_le_bytes(self.array()?) as i64),
      4 => Value::Int(self.u32()? as i64),
      5 => Value::Int(i32::from_le_bytes(self.array()?) as i64),
      6 => Value::Float(f32::from_le_bytes(self.array()?) as f64),
      7 => Value::Bool(self.array::<1>()?[0] != 0),
      8 => Value::Str(std::str::from_utf8(self.bytes()?).ok()),
      9 => {
        let item = self.u32()?;
        let len = usize::try_from(self.u64()?).unwrap_or(usize::MAX);
        Value::Array { item, len }
      }
      10 => {
        let v = self.u64()?;
        // `Value::Int` is an i64: a larger u64 would wrap to a negative number, which `Meta for
        // i32` could accept.
        let Ok(v) = i64::try_from(v) else {
          bad!("metadata u64 {v} at {} is past i64::MAX", self.pos - 8)
        };
        Value::Int(v)
      }
      11 => Value::Int(i64::from_le_bytes(self.array()?)),
      12 => Value::Float(f64::from_le_bytes(self.array()?)),
      _ => bad!("unknown GGUF value type {ty}"),
    })
  }
}

#[cfg(test)]
pub(crate) mod tests {
  use half::f16;

  use super::*;

  /// A GGUF file in memory, for tests: metadata, then tensors whose data is zeros, or the bytes
  /// given.
  #[derive(Default)]
  pub(crate) struct Builder {
    meta: Vec<u8>,
    keys: u64,
    tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)>,
  }

  impl Builder {
    fn key(&mut self, key: &str, ty: u32) -> &mut Vec<u8> {
      self.keys += 1;
      string(&mut self.meta, key);
      self.meta.extend(ty.to_le_bytes());
      &mut self.meta
    }

    pub(crate) fn str(mut self, key: &str, v: &str) -> Self {
      string(self.key(key, 8), v);
      self
    }

    pub(crate) fn u32(mut self, key: &str, v: u32) -> Self {
      self.key(key, 4).extend(v.to_le_bytes());
      self
    }

    pub(crate) fn u64(mut self, key: &str, v: u64) -> Self {
      self.key(key, 10).extend(v.to_le_bytes());
      self
    }

    pub(crate) fn f32(mut self, key: &str, v: f32) -> Self {
      self.key(key, 6).extend(v.to_le_bytes());
      self
    }

    pub(crate) fn bool(mut self, key: &str, v: bool) -> Self {
      self.key(key, 7).push(v as u8);
      self
    }

    pub(crate) fn strs(mut self, key: &str, v: &[&str]) -> Self {
      let out = self.key(key, 9);
      out.extend(8u32.to_le_bytes());
      out.extend((v.len() as u64).to_le_bytes());
      v.iter().for_each(|s| string(out, s));
      self
    }

    pub(crate) fn u32s(mut self, key: &str, v: &[u32]) -> Self {
      let out = self.key(key, 9);
      out.extend(4u32.to_le_bytes());
      out.extend((v.len() as u64).to_le_bytes());
      v.iter().for_each(|x| out.extend(x.to_le_bytes()));
      self
    }

    pub(crate) fn i32s(mut self, key: &str, v: &[i32]) -> Self {
      let out = self.key(key, 9);
      out.extend(5u32.to_le_bytes());
      out.extend((v.len() as u64).to_le_bytes());
      v.iter().for_each(|x| out.extend(x.to_le_bytes()));
      self
    }

    /// An F32 tensor of zeros.
    pub(crate) fn tensor(self, name: &str, dims: &[usize]) -> Self {
      let bytes = vec![0; dims.iter().product::<usize>() * 4];
      self.raw(name, dims, 0, bytes)
    }

    /// A tensor of ggml type `ty` and its bytes.
    pub(crate) fn raw(mut self, name: &str, dims: &[usize], ty: u32, data: Vec<u8>) -> Self {
      self.tensors.push((name.into(), dims.to_vec(), ty, data));
      self
    }

    pub(crate) fn build(self) -> Vec<u8> {
      let mut f = b"GGUF".to_vec();
      f.extend(3u32.to_le_bytes());
      f.extend((self.tensors.len() as u64).to_le_bytes());
      f.extend(self.keys.to_le_bytes());
      f.extend(&self.meta);
      let mut offset = 0;
      for (name, dims, ty, data) in &self.tensors {
        string(&mut f, name);
        f.extend((dims.len() as u32).to_le_bytes());
        dims.iter().for_each(|d| f.extend((*d as u64).to_le_bytes()));
        f.extend(ty.to_le_bytes());
        f.extend((offset as u64).to_le_bytes());
        offset += data.len().next_multiple_of(32);
      }
      for (_, _, _, data) in &self.tensors {
        f.resize(f.len().next_multiple_of(32), 0);
        f.extend(data);
      }
      f
    }
  }

  fn string(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
  }

  /// A file with a u32, a string array, a bool, a negative i32, an i32 array and an f32, and an
  /// F32 + a Q8_0 tensor.
  fn sample() -> Vec<u8> {
    let mut q = f16::from_f32(0.5).to_le_bytes().to_vec();
    q.extend((0..32).map(|i| (i as i8 - 16) as u8));
    let w = [1.5f32, -2.0].iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut f =
      Builder::default().u32("a.n", 7).strs("a.tokens", &["▁x", "y"]).bool("a.flag", true);
    f.key("a.left", 5).extend((-1i32).to_le_bytes());
    f.i32s("a.durations", &[0, 2, -4])
      .f32("a.alpha", 0.97)
      .raw("w", &[2, 1], 0, w)
      .raw("q", &[32], 8, q)
      .build()
  }

  /// The `Gguf` of a whole file `f`.
  pub(crate) fn parse(f: Vec<u8>) -> Result<Gguf> {
    let len = f.len() as u64;
    let p = super::parse(&f, len).map_err(Parse::into_error)?;
    Ok(Gguf::new(None, f, p))
  }

  /// The error of parsing `f` whole.
  fn error(f: &[u8]) -> String {
    match super::parse(f, f.len() as u64) {
      Err(Parse::Bad(e)) => e.to_string(),
      Err(Parse::Short(n)) => panic!("short at {n} of a whole file"),
      Ok(_) => panic!("parsed"),
    }
  }

  /// The offset of the end of the metadata in `sample()`, where the tensor infos start.
  fn infos(f: &[u8]) -> usize {
    f.windows(9).position(|w| w == b"\x01\0\0\0\0\0\0\0w").unwrap()
  }

  #[test]
  fn reads_metadata_and_tensors() {
    let g = parse(sample()).unwrap();
    assert_eq!(g.get::<u32>("a.n").unwrap(), 7);
    assert_eq!(g.get::<i32>("a.n").unwrap(), 7);
    assert!(g.get::<u32>("missing").is_err());
    assert!(g.get::<&str>("a.n").is_err());
    assert_eq!(g.array::<&str>("a.tokens").unwrap(), ["▁x", "y"]);
    assert!(g.get::<bool>("a.flag").unwrap());
    assert_eq!(g.optional::<bool>("a.flag").unwrap(), Some(true));
    assert_eq!(g.optional::<bool>("missing").unwrap(), None);
    assert!(g.optional::<&str>("a.flag").is_err());
    assert_eq!(g.get::<i32>("a.left").unwrap(), -1);
    assert!(g.get::<u32>("a.left").is_err());
    assert_eq!(g.array::<i32>("a.durations").unwrap(), [0, 2, -4]);
    assert!(g.array::<u32>("a.durations").is_err());
    assert_eq!(g.optional_array::<i32>("a.durations").unwrap(), [0, 2, -4]);
    assert!(g.optional_array::<i32>("missing").unwrap().is_empty());
    assert!(g.optional_array::<u32>("a.durations").is_err());
    assert_eq!(g.get::<f32>("a.alpha").unwrap(), 0.97);

    assert_eq!(g.tensor("w", &[2, 1]).unwrap().to_f32().unwrap(), [1.5, -2.0]);
    assert!(g.tensor("w", &[1, 2]).is_err());

    let q = g.tensor("q", &[32]).unwrap();
    assert_eq!(q.ty, Type::Q8_0);
    let expected: Vec<f32> = (0..32).map(|i| (i - 16) as f32 * 0.5).collect();
    assert_eq!(q.to_f32().unwrap(), expected);

    let mut pieces = Vec::new();
    q.read(16, |offset, piece| pieces.push((offset, piece.len()))).unwrap();
    assert_eq!(pieces, [(0, 16), (16, 16), (32, 2)]);
  }

  /// A u64 metadata value is an i64: `i64::MAX` reads, one more is an error, not a negative.
  #[test]
  fn u64_metadata_past_i64_max() {
    let g = parse(Builder::default().u64("a.max", i64::MAX as u64).build()).unwrap();
    assert!(matches!(g.value("a.max").unwrap().1, Value::Int(v) if v == i64::MAX));

    let g = parse(Builder::default().u64("a.over", i64::MAX as u64 + 1).build()).unwrap();
    let e = g.value("a.over").err().unwrap().to_string();
    assert!(e.contains("past i64::MAX"), "{e}");
  }

  /// One descriptor serves parallel readers: each thread reads its tensor's exact bytes, past
  /// the header read, by position.
  #[test]
  fn concurrent_positioned_reads() {
    const N: usize = 8;
    const BYTES: usize = 200_000;
    let data = |i: usize| -> Vec<u8> { (0..BYTES).map(|j| (i * 37 + j * 13) as u8).collect() };
    let mut f = Builder::default();
    fn check<T: Send + Sync>() {}
    for i in 0..N {
      f = f.raw(&format!("t{i}"), &[BYTES / 4], 0, data(i));
    }
    let path = std::env::temp_dir().join(format!("wavo-{}-concurrent.gguf", std::process::id()));
    std::fs::write(&path, f.build()).unwrap();
    let g = std::sync::Arc::new(Gguf::open(&path).unwrap());

    check::<Gguf>();
    // The last tensor is past the header read, so its reads use the file.
    assert!(g.data + g.tensors["t7"].offset >= g.head.len());

    let threads: Vec<_> = (0..N)
      .map(|i| {
        let g = g.clone();
        std::thread::spawn(move || {
          let mut got = Vec::new();
          let t = g.tensor(&format!("t{i}"), &[BYTES / 4]).unwrap();
          t.read(4096, |_, piece| got.extend_from_slice(piece)).unwrap();
          assert_eq!(got, data(i), "tensor {i}");
        })
      })
      .collect();
    for t in threads {
      t.join().unwrap();
    }
    drop(g);
    std::fs::remove_file(&path).unwrap();
  }

  /// One Q5_0 block: f16 scale, high bits of `codes`, then the low nibbles. `codes` are 0..31.
  fn q5_block(codes: [u8; 32], scale: f32) -> [u8; 22] {
    let mut qh = 0u32;
    let mut qs = [0u8; 16];
    for j in 0..16 {
      qs[j] = (codes[j] & 0x0f) | (codes[j + 16] << 4);
      qh |= ((codes[j] >> 4) as u32) << j;
      qh |= ((codes[j + 16] >> 4) as u32) << (j + 16);
    }
    let mut block = [0u8; 22];
    block[0..2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
    block[2..6].copy_from_slice(&qh.to_le_bytes());
    block[6..22].copy_from_slice(&qs);
    block
  }

  /// The shader's group load: four codes at `group`, from the 24-byte pack.
  fn q5_group(packed: &[u8; 24], group: usize) -> [u8; 4] {
    let bit = group * 20;
    let byte = bit >> 3;
    let i = byte >> 2;
    let s = (byte & 3) * 8;
    let mut word = u32::from_le_bytes(packed[i * 4..][..4].try_into().unwrap());
    if s != 0 {
      let hi = u32::from_le_bytes(packed[(i + 1) * 4..][..4].try_into().unwrap());
      word = (word >> s) | (hi << (32 - s));
    }
    word >>= bit & 7;
    [
      (word & 31) as u8,
      ((word >> 5) & 31) as u8,
      ((word >> 10) & 31) as u8,
      ((word >> 15) & 31) as u8,
    ]
  }

  #[test]
  fn bf16_reads_as_the_high_half_of_f32() {
    let bits: [u16; 4] = [0x3f80, 0xc000, 0x0000, 0x4049];
    let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    let g = Gguf::with_tensors(&[("b", &[4], Type::BF16, &bytes)]);
    let t = g.tensor("b", &[4]).unwrap();
    assert_eq!(t.ty, Type::BF16);
    let got = t.to_f32().unwrap();
    let want: Vec<f32> = bits.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
    assert_eq!(got, want);
    assert_eq!(got[0], 1.0);
    assert_eq!(got[1], -2.0);
  }

  #[test]
  fn q5_0_round_trips() {
    let codes = std::array::from_fn(|i| i as u8);
    let block = q5_block(codes, 0.5);
    let g = Gguf::with_tensors(&[("q", &[32], Type::Q5_0, &block)]);
    let expected: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.5).collect();
    assert_eq!(g.tensor("q", &[32]).unwrap().to_f32().unwrap(), expected);

    // −16..15 is an exact grid: the scale is 1 and the codes are 0..31.
    let grid: Vec<f32> = (0i32..32).map(|i| (i - 16) as f32).collect();
    assert_eq!(quantize_q5_0(&grid), q5_block(codes, 1.0));
    let mut off_grid = grid.clone();
    off_grid[1] = 2.7;
    let q = quantize_q5_0(&off_grid);
    let g = Gguf::with_tensors(&[("o", &[32], Type::Q5_0, &q)]);
    assert_eq!(g.tensor("o", &[32]).unwrap().to_f32().unwrap()[1], 3.0);

    let packed = q5_packed(&block);
    for group in 0..8 {
      assert_eq!(&q5_group(&packed, group), &codes[group * 4..group * 4 + 4]);
    }

    let zeros = quantize_q5_0(&[0.0; 32]);
    let z: &[u8; 22] = zeros.as_slice().try_into().unwrap();
    assert_eq!(q5_codes(z), [16; 32]);
    assert_eq!(f16::from_le_bytes([zeros[0], zeros[1]]).to_f32(), 0.0);
    let g = Gguf::with_tensors(&[("z", &[32], Type::Q5_0, &zeros)]);
    assert_eq!(g.tensor("z", &[32]).unwrap().to_f32().unwrap(), vec![0.0; 32]);

    // The first of two equal magnitudes wins, so the scale is negative and −8 clips to −7.5.
    let mut tied = [0.0; 32];
    tied[0] = 8.0;
    tied[1] = -8.0;
    let q = quantize_q5_0(&tied);
    let g = Gguf::with_tensors(&[("t", &[32], Type::Q5_0, &q)]);
    let got = g.tensor("t", &[32]).unwrap().to_f32().unwrap();
    assert_eq!(got[0], 8.0);
    assert_eq!(got[1], -7.5);
  }

  #[test]
  fn q5_0_second_half_high_bits() {
    let codes: [u8; 32] = std::array::from_fn(|i| ((i * 7) % 32) as u8);
    let block = q5_block(codes, 0.5);
    let g = Gguf::with_tensors(&[("q", &[32], Type::Q5_0, &block)]);
    let expected: Vec<f32> = codes.iter().map(|&c| (c as f32 - 16.0) * 0.5).collect();
    assert_eq!(g.tensor("q", &[32]).unwrap().to_f32().unwrap(), expected);
  }

  /// One Q4_0 block: f16 scale, then weight `j` in the low nibble and `j + 16` in the high one.
  fn q4_0_block(codes: [u8; 32], scale: f32) -> [u8; 18] {
    let mut block = [0u8; 18];
    block[0..2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
    for j in 0..16 {
      block[2 + j] = (codes[j] & 0x0f) | (codes[j + 16] << 4);
    }
    block
  }

  /// One Q4_1 block: f16 scale, f16 minimum, then the same nibbles.
  fn q4_1_block(codes: [u8; 32], scale: f32, min: f32) -> [u8; 20] {
    let mut block = [0u8; 20];
    block[0..2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
    block[2..4].copy_from_slice(&f16::from_f32(min).to_le_bytes());
    for j in 0..16 {
      block[4 + j] = (codes[j] & 0x0f) | (codes[j + 16] << 4);
    }
    block
  }

  /// One Q5_1 block: f16 scale, f16 minimum, high bits, then the low nibbles.
  fn q5_1_block(codes: [u8; 32], scale: f32, min: f32) -> [u8; 24] {
    let mut qh = 0u32;
    let mut qs = [0u8; 16];
    for j in 0..16 {
      qs[j] = (codes[j] & 0x0f) | (codes[j + 16] << 4);
      qh |= ((codes[j] >> 4) as u32) << j;
      qh |= ((codes[j + 16] >> 4) as u32) << (j + 16);
    }
    let mut block = [0u8; 24];
    block[0..2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
    block[2..4].copy_from_slice(&f16::from_f32(min).to_le_bytes());
    block[4..8].copy_from_slice(&qh.to_le_bytes());
    block[8..24].copy_from_slice(&qs);
    block
  }

  /// The shader's Q4 group load: four codes at `group`, from the 16-byte pack.
  fn q4_group(packed: &[u8; 16], group: usize) -> [u8; 4] {
    let local = group * 4;
    let word = u32::from_le_bytes(packed[local / 8 * 4..][..4].try_into().unwrap());
    let bits = (word >> ((local % 8) * 4)) & 0xffff;
    [
      (bits & 15) as u8,
      ((bits >> 4) & 15) as u8,
      ((bits >> 8) & 15) as u8,
      ((bits >> 12) & 15) as u8,
    ]
  }

  #[test]
  fn q4_0_round_trips() {
    let codes = std::array::from_fn(|i| (i % 16) as u8);
    let block = q4_0_block(codes, 0.5);
    let g = Gguf::with_tensors(&[("q", &[32], Type::Q4_0, &block)]);
    let expected: Vec<f32> = (0..32).map(|i| ((i % 16) as f32 - 8.0) * 0.5).collect();
    assert_eq!(g.tensor("q", &[32]).unwrap().to_f32().unwrap(), expected);
    let distinct: [u8; 32] = std::array::from_fn(|i| if i < 16 { i as u8 } else { (31 - i) as u8 });
    let distinct_block = q4_0_block(distinct, 0.5);
    let g = Gguf::with_tensors(&[("q", &[32], Type::Q4_0, &distinct_block)]);
    let expected: Vec<f32> = distinct.iter().map(|&c| (c as f32 - 8.0) * 0.5).collect();
    assert_eq!(g.tensor("q", &[32]).unwrap().to_f32().unwrap(), expected);

    // −8..7 twice is an exact grid: the scale is 1 and each half is codes 0..15.
    let grid: Vec<f32> = (0..32).map(|i| (i % 16) as f32 - 8.0).collect();
    assert_eq!(quantize_q4_0(&grid), q4_0_block(codes, 1.0));
    let packed = q4_0_packed(quantize_q4_0(&grid).as_slice().try_into().unwrap());
    for group in 0..8 {
      assert_eq!(&q4_group(&packed, group), &codes[group * 4..group * 4 + 4]);
    }

    let zeros = quantize_q4_0(&[0.0; 32]);
    let z: &[u8; 18] = zeros.as_slice().try_into().unwrap();
    assert_eq!(q4_codes(z[2..].try_into().unwrap()), [8; 32]);
    assert_eq!(f16::from_le_bytes([zeros[0], zeros[1]]).to_f32(), 0.0);
    let g = Gguf::with_tensors(&[("z", &[32], Type::Q4_0, &zeros)]);
    assert_eq!(g.tensor("z", &[32]).unwrap().to_f32().unwrap(), vec![0.0; 32]);

    // The first of two equal magnitudes wins, so the scale is negative and −8 clips to −7.
    let mut tied = [0.0; 32];
    tied[0] = 8.0;
    tied[1] = -8.0;
    let got = Gguf::with_tensors(&[("t", &[32], Type::Q4_0, &quantize_q4_0(&tied))])
      .tensor("t", &[32])
      .unwrap()
      .to_f32()
      .unwrap();
    assert_eq!(got[0], 8.0);
    assert_eq!(got[1], -7.0);
  }

  #[test]
  fn q4_1_round_trips() {
    let codes = std::array::from_fn(|i| (i % 16) as u8);
    let block = q4_1_block(codes, 1.0, -1.0);
    let g = Gguf::with_tensors(&[("q", &[32], Type::Q4_1, &block)]);
    let expected: Vec<f32> = (0..32).map(|i| (i % 16) as f32 - 1.0).collect();
    assert_eq!(g.tensor("q", &[32]).unwrap().to_f32().unwrap(), expected);
    let distinct: [u8; 32] = std::array::from_fn(|i| if i < 16 { i as u8 } else { (31 - i) as u8 });
    let distinct_block = q4_1_block(distinct, 0.5, -2.0);
    let g = Gguf::with_tensors(&[("q", &[32], Type::Q4_1, &distinct_block)]);
    let expected: Vec<f32> = distinct.iter().map(|&c| c as f32 * 0.5 - 2.0).collect();
    assert_eq!(g.tensor("q", &[32]).unwrap().to_f32().unwrap(), expected);

    let grid: Vec<f32> = (0..32).map(|i| (i % 16) as f32 - 1.0).collect();
    assert_eq!(quantize_q4_1(&grid), block);
    let packed = q4_1_packed(quantize_q4_1(&grid).as_slice().try_into().unwrap());
    for group in 0..8 {
      assert_eq!(&q4_group(&packed, group), &codes[group * 4..group * 4 + 4]);
    }

    // A constant block stores that value as the minimum and a zero scale.
    let flat = quantize_q4_1(&[2.5; 32]);
    let g = Gguf::with_tensors(&[("f", &[32], Type::Q4_1, &flat)]);
    assert_eq!(g.tensor("f", &[32]).unwrap().to_f32().unwrap(), vec![2.5; 32]);
  }

  #[test]
  fn q5_1_round_trips() {
    let codes = std::array::from_fn(|i| i as u8);
    let block = q5_1_block(codes, 0.5, -2.0);
    let g = Gguf::with_tensors(&[("q", &[32], Type::Q5_1, &block)]);
    let expected: Vec<f32> = (0..32).map(|i| i as f32 * 0.5 - 2.0).collect();
    assert_eq!(g.tensor("q", &[32]).unwrap().to_f32().unwrap(), expected);

    // 0..31 is an exact grid at scale 1 and minimum 0. −2 + 0.5·code is the other exact grid.
    let grid: Vec<f32> = (0..32).map(|i| i as f32).collect();
    assert_eq!(quantize_q5_1(&grid), q5_1_block(codes, 1.0, 0.0));
    let shifted: Vec<f32> = (0..32).map(|i| i as f32 * 0.5 - 2.0).collect();
    assert_eq!(quantize_q5_1(&shifted), block);
    let packed = q5_1_packed(block.as_slice().try_into().unwrap());
    for group in 0..8 {
      assert_eq!(&q5_group(&packed, group), &codes[group * 4..group * 4 + 4]);
    }

    let flat = quantize_q5_1(&[2.5; 32]);
    let g = Gguf::with_tensors(&[("f", &[32], Type::Q5_1, &flat)]);
    assert_eq!(g.tensor("f", &[32]).unwrap().to_f32().unwrap(), vec![2.5; 32]);
  }

  /// Two Q8_0 rows on the exact −16..15 grid become Q5_0. A one-dimensional Q8_0 block stays,
  /// because its row length is 1, and an F32 tensor is copied. `general.file_type` 7 becomes 8.
  #[test]
  fn write_q5_0_repacks_rows() {
    let grid: [i8; 32] = std::array::from_fn(|i| i as i8 - 16);
    let mut q8 = [0u8; 34];
    q8[..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
    for (i, v) in grid.iter().enumerate() {
      q8[2 + i] = *v as u8;
    }
    let weights = q8.repeat(2);
    let floats = [1.5f32, -2.0];
    let mut data = Vec::new();
    let place = |data: &mut Vec<u8>| {
      let at = data.len().next_multiple_of(32);
      data.resize(at, 0);
      at as u64
    };
    let w_at = place(&mut data);
    data.extend(&weights);
    let kept_at = place(&mut data);
    data.extend(q8);
    let bias_at = place(&mut data);
    data.extend(floats.iter().flat_map(|v| v.to_le_bytes()));

    let mut f = b"GGUF".to_vec();
    f.extend(3u32.to_le_bytes());
    f.extend(3u64.to_le_bytes());
    f.extend(1u64.to_le_bytes());
    string(&mut f, "general.file_type");
    f.extend(4u32.to_le_bytes());
    f.extend(7u32.to_le_bytes());
    let info = |f: &mut Vec<u8>, name: &str, dims: &[u64], ty: u32, at: u64| {
      string(f, name);
      f.extend((dims.len() as u32).to_le_bytes());
      for d in dims {
        f.extend(d.to_le_bytes());
      }
      f.extend(ty.to_le_bytes());
      f.extend(at.to_le_bytes());
    };
    info(&mut f, "w", &[32, 2], 8, w_at);
    info(&mut f, "kept", &[32], 8, kept_at);
    info(&mut f, "bias", &[2], 0, bias_at);
    f.resize(f.len().next_multiple_of(32), 0);
    f.extend(data);

    let dir = std::env::temp_dir();
    let src = dir.join(format!("wavo-q5-src-{}", std::process::id()));
    let dst = dir.join(format!("wavo-q5-dst-{}", std::process::id()));
    std::fs::write(&src, &f).unwrap();
    let wrote = write_q5_0(&src, &dst).unwrap();
    let g = Gguf::open(&dst).unwrap();
    assert_eq!((wrote.converted, wrote.elements), (1, 64));
    assert_eq!(wrote.src_bytes, std::fs::metadata(&src).unwrap().len());
    assert_eq!(wrote.dst_bytes, std::fs::metadata(&dst).unwrap().len());
    assert!(wrote.dst_bytes < wrote.src_bytes);
    assert_eq!(g.get::<u32>("general.file_type").unwrap(), 8);
    let expected: Vec<f32> = grid.iter().map(|&v| v as f32).cycle().take(64).collect();
    assert_eq!(g.tensor("w", &[32, 2]).unwrap().ty, Type::Q5_0);
    assert_eq!(g.tensor("w", &[32, 2]).unwrap().to_f32().unwrap(), expected);
    assert_eq!(g.tensor("kept", &[32]).unwrap().ty, Type::Q8_0);
    assert_eq!(g.tensor("kept", &[32]).unwrap().to_f32().unwrap(), &expected[..32]);
    assert_eq!(g.tensor("bias", &[2]).unwrap().to_f32().unwrap(), floats);
    drop(g);
    std::fs::remove_file(src).unwrap();
    std::fs::remove_file(dst).unwrap();
  }

  /// Eight Q8_0 rows on the −16..15 grid become one Q4_K block. A tensor named in `q5` stays
  /// Q5_0, a 64-weight tensor is too short for Q4_K and stays Q5_0, a one-dimensional block is
  /// copied, and an F32 tensor is copied. `general.file_type` 7 becomes 15 for that mix and 14
  /// when every converted tensor is Q4_K.
  #[test]
  fn write_q4_k_repacks_blocks() {
    let grid: [i8; 32] = std::array::from_fn(|i| i as i8 - 16);
    let mut q8 = [0u8; 34];
    q8[..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
    for (i, v) in grid.iter().enumerate() {
      q8[2 + i] = *v as u8;
    }
    let weights = q8.repeat(8);
    let tail = q8.repeat(2);
    let floats = [1.5f32, -2.0];
    let values = |n: usize| grid.iter().map(|&v| v as f32).cycle().take(n).collect::<Vec<_>>();
    let dequant = |ty: Type, dims: &[usize], bytes: &[u8]| {
      Gguf::with_tensors(&[("t", dims, ty, bytes)]).tensor("t", dims).unwrap().to_f32().unwrap()
    };
    let q4 = dequant(Type::Q4_K, &[32, 8], &quantize_q4_k(&values(256)));
    let q5_wide = dequant(Type::Q5_0, &[32, 8], &quantize_q5_0(&values(256)));
    let q5_tail = dequant(Type::Q5_0, &[32, 2], &quantize_q5_0(&values(64)));

    let build = |parts: &[(&str, &[u64], u32, &[u8])]| {
      let mut data = Vec::new();
      let mut placed = Vec::new();
      for (name, dims, ty, bytes) in parts {
        let at = data.len().next_multiple_of(32);
        data.resize(at, 0);
        placed.push((*name, *dims, *ty, at as u64));
        data.extend(*bytes);
      }
      let mut f = b"GGUF".to_vec();
      f.extend(3u32.to_le_bytes());
      f.extend((parts.len() as u64).to_le_bytes());
      f.extend(1u64.to_le_bytes());
      string(&mut f, "general.file_type");
      f.extend(4u32.to_le_bytes());
      f.extend(7u32.to_le_bytes());
      for (name, dims, ty, at) in placed {
        string(&mut f, name);
        f.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
          f.extend(d.to_le_bytes());
        }
        f.extend(ty.to_le_bytes());
        f.extend(at.to_le_bytes());
      }
      f.resize(f.len().next_multiple_of(32), 0);
      f.extend(data);
      f
    };
    let open = |bytes: &[u8], tag: &str, q5: fn(&str) -> bool| {
      let dir = std::env::temp_dir();
      let src = dir.join(format!("wavo-q4-src-{tag}-{}", std::process::id()));
      let dst = dir.join(format!("wavo-q4-dst-{tag}-{}", std::process::id()));
      std::fs::write(&src, bytes).unwrap();
      let wrote = write_q4_k(&src, &dst, q5).unwrap();
      let g = Gguf::open(&dst).unwrap();
      assert_eq!(wrote.src_bytes, std::fs::metadata(&src).unwrap().len());
      assert_eq!(wrote.dst_bytes, std::fs::metadata(&dst).unwrap().len());
      assert!(wrote.dst_bytes < wrote.src_bytes);
      (wrote, g, src, dst)
    };

    let mixed = build(&[
      ("narrow", &[32, 8], 8, &weights),
      ("wide", &[32, 8], 8, &weights),
      ("tail", &[32, 2], 8, &tail),
      ("kept", &[32], 8, &q8),
      ("bias", &[2], 0, &floats.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()),
    ]);
    let (wrote, g, src, dst) = open(&mixed, "mix", |name| name == "wide");
    assert_eq!((wrote.q4, wrote.q4_elements), (1, 256));
    assert_eq!((wrote.q5, wrote.q5_elements), (2, 256 + 64));
    assert_eq!(g.get::<u32>("general.file_type").unwrap(), 15);
    assert_eq!(g.tensor("narrow", &[32, 8]).unwrap().ty, Type::Q4_K);
    assert_eq!(g.tensor("narrow", &[32, 8]).unwrap().to_f32().unwrap(), q4);
    assert_eq!(g.tensor("wide", &[32, 8]).unwrap().ty, Type::Q5_0);
    assert_eq!(g.tensor("wide", &[32, 8]).unwrap().to_f32().unwrap(), q5_wide);
    assert_eq!(g.tensor("tail", &[32, 2]).unwrap().ty, Type::Q5_0);
    assert_eq!(g.tensor("tail", &[32, 2]).unwrap().to_f32().unwrap(), q5_tail);
    assert_eq!(g.tensor("kept", &[32]).unwrap().ty, Type::Q8_0);
    assert_eq!(g.tensor("kept", &[32]).unwrap().to_f32().unwrap(), values(32));
    assert_eq!(g.tensor("bias", &[2]).unwrap().to_f32().unwrap(), floats);

    let only = build(&[("narrow", &[32, 8], 8, &weights)]);
    let (wrote, g, only_src, only_dst) = open(&only, "q4", |_| false);
    assert_eq!((wrote.q4, wrote.q5), (1, 0));
    assert_eq!(g.get::<u32>("general.file_type").unwrap(), 14);
    assert_eq!(g.tensor("narrow", &[32, 8]).unwrap().ty, Type::Q4_K);
    drop(g);
    for p in [src, dst, only_src, only_dst] {
      std::fs::remove_file(p).unwrap();
    }
  }

  #[test]
  fn q4_k_round_trips() {
    let scale = [1u8, 2, 3, 4, 5, 6, 7, 8];
    let min = [0u8, 1, 0, 1, 0, 1, 0, 1];
    let codes = std::array::from_fn(|i| (i % 16) as u8);
    let mut block = [0u8; 144];
    block[..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
    block[2..4].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
    block[4..16].copy_from_slice(&pack_scales_k4(&scale, &min));
    block[16..].copy_from_slice(&pack_qs_k4(&codes));
    for j in 0..8 {
      assert_eq!(scale_min_k4(block[4..16].try_into().unwrap(), j), (scale[j], min[j]));
    }
    let scales = q4k_scales(&block);
    assert_eq!(&scales[4..12], &scale);
    assert_eq!(&scales[12..20], &min);
    let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
    let min_d = f16::from_le_bytes([block[2], block[3]]).to_f32();
    for (j, (dj, mj)) in q4k_group_dm(&block).into_iter().enumerate() {
      assert_eq!((dj, mj), (d * scale[j] as f32, min_d * min[j] as f32));
    }
    assert_eq!(q4k_dm_bytes(&block)[0..4], (d * scale[0] as f32).to_le_bytes());
    let packed = q4k_packed(&block);
    for group in 0..64 {
      let local = group * 4;
      let word = u32::from_le_bytes(packed[local / 8 * 4..][..4].try_into().unwrap());
      let bits = (word >> ((local % 8) * 4)) & 0xffff;
      let got = [
        (bits & 15) as u8,
        ((bits >> 4) & 15) as u8,
        ((bits >> 8) & 15) as u8,
        ((bits >> 12) & 15) as u8,
      ];
      assert_eq!(got, codes[local..local + 4]);
    }
    let g = Gguf::with_tensors(&[("q", &[256], Type::Q4_K, &block)]);
    let expected: Vec<f32> = (0..256)
      .map(|i| 0.5 * scale[i / 32] as f32 * codes[i] as f32 - 0.25 * min[i / 32] as f32)
      .collect();
    assert_eq!(g.tensor("q", &[256]).unwrap().to_f32().unwrap(), expected);

    let zeros = quantize_q4_k(&[0.0; 256]);
    assert_eq!(zeros, vec![0u8; 144]);
    let g = Gguf::with_tensors(&[("z", &[256], Type::Q4_K, &zeros)]);
    assert_eq!(g.tensor("z", &[256]).unwrap().to_f32().unwrap(), vec![0.0; 256]);
  }

  /// A hand-built Q6_K block: 6-bit codes minus 32, times an i8 scale, times the f16 superblock
  /// scale. The GPU pack stores those signed codes in weight order.
  #[test]
  fn q6_k_round_trips() {
    let codes: [i8; 256] = std::array::from_fn(|i| ((i * 3) % 64) as i8 - 32);
    let scales: [i8; 16] = std::array::from_fn(|i| (i as i8) * 3 - 20);
    let mut block = [0u8; 210];
    for ip in 0..2 {
      for il in 0..32 {
        let at = 128 * ip + il;
        let c = |i: usize| (codes[i] as i16 + 32) as u8;
        let (c0, c32, c64, c96) = (c(at), c(at + 32), c(at + 64), c(at + 96));
        block[64 * ip + il] = (c0 & 0x0f) | ((c64 & 0x0f) << 4);
        block[64 * ip + 32 + il] = (c32 & 0x0f) | ((c96 & 0x0f) << 4);
        block[128 + 32 * ip + il] =
          (c0 >> 4) | ((c32 >> 4) << 2) | ((c64 >> 4) << 4) | ((c96 >> 4) << 6);
      }
    }
    for (i, s) in scales.iter().enumerate() {
      block[192 + i] = *s as u8;
    }
    block[208..210].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());

    assert_eq!(q6k_codes(&block), codes);
    let packed = q6k_packed(&block);
    assert_eq!(packed, codes.map(|c| c as u8));
    let rec = q6k_scales(&block);
    assert_eq!(&rec[..2], &f16::from_f32(0.5).to_le_bytes());
    assert_eq!(&rec[2..18], &scales.map(|s| s as u8));
    assert_eq!(&rec[18..], &[0, 0]);

    let g = Gguf::with_tensors(&[("q", &[256], Type::Q6_K, &block)]);
    let d = f16::from_f32(0.5).to_f32();
    let expected: Vec<f32> =
      (0..256).map(|i| d * scales[i / 16] as f32 * codes[i] as f32).collect();
    assert_eq!(g.tensor("q", &[256]).unwrap().to_f32().unwrap(), expected);
  }

  /// A hand-built Q5_K block: codes 0..31, a 6-bit scale and minimum per 32 weights, and the f16
  /// superblock scale and minimum. The low nibble of each pair of groups is the first 32 weights
  /// and the high nibble the next 32. Bit `g` of `qh[l]` is the fifth bit of lane `l` in group `g`.
  #[test]
  fn q5_k_round_trips() {
    let codes: [u8; 256] = std::array::from_fn(|i| ((i * 3) % 32) as u8);
    let scale = [1u8, 2, 3, 4, 21, 22, 45, 63];
    let min = [0u8, 1, 5, 7, 17, 33, 40, 62];
    let block = q5k_block(0.5, 0.25, &scale, &min, &codes);

    assert_eq!(q5k_codes(&block), codes);
    let rec = q5k_scales(&block);
    let d = f16::from_f32(0.5);
    let dmin = f16::from_f32(0.25);
    assert_eq!(&rec[..2], &d.to_le_bytes());
    assert_eq!(&rec[2..4], &dmin.to_le_bytes());
    assert_eq!(&rec[4..12], &scale);
    assert_eq!(&rec[12..20], &min);

    let g = Gguf::with_tensors(&[("q", &[256], Type::Q5_K, &block)]);
    let (d, dmin) = (d.to_f32(), dmin.to_f32());
    let expected: Vec<f32> = (0..256)
      .map(|i| d * scale[i / 32] as f32 * codes[i] as f32 - dmin * min[i / 32] as f32)
      .collect();
    assert_eq!(g.tensor("q", &[256]).unwrap().to_f32().unwrap(), expected);
  }

  /// A diagonal inverse leaves every weight where it was, so the bytes match round-to-nearest.
  #[test]
  fn q4_k_gptq_identity_matches_round_to_nearest() {
    let row = 64;
    let w: Vec<f32> = (0..256).map(|i| ((i * 3) % 19) as f32 - 9.0).collect();
    let mut hinv = vec![0.0; row * row];
    for i in 0..row {
      hinv[i * row + i] = 1.0;
    }
    assert_eq!(quantize_q4_k_gptq(&w, row, &hinv), quantize_q4_k(&w));
  }

  /// With a single 32-column group per row, off-diagonal `hinv` entries still compensate later
  /// columns inside the group instead of degrading to round-to-nearest.
  #[test]
  fn q4_k_gptq_compensates_within_group() {
    let row = 32;
    let w: Vec<f32> = (0..256).map(|i| ((i * 3) % 19) as f32 * 0.37 - 3.3).collect();
    let mut hinv = vec![0.0; row * row];
    for i in 0..row {
      hinv[i * row + i] = 1.0;
    }
    hinv[1..row].fill(0.5);
    assert_ne!(quantize_q4_k_gptq(&w, row, &hinv), quantize_q4_k(&w));
  }

  /// A non-uniform channel weight changes the packed block. The 6-bit snap can still raise the
  /// error of one column, so this checks the bytes, not a single-column score.
  #[test]
  fn q4_k_weighted_differs_from_round_to_nearest() {
    let row = 32;
    let w: Vec<f32> =
      (0..256).map(|i| if i % row == 0 { 7.0 } else { ((i % 15) as f32 - 7.0) * 0.1 }).collect();
    let mut channel_w = vec![0.01; row];
    channel_w[0] = 100.0;
    let weighted = quantize_q4_k_weighted(&w, row, &channel_w);
    assert_eq!(weighted.len(), 144);
    assert_ne!(weighted, quantize_q4_k(&w));
  }

  /// Every prefix of a file is an error on its own, and asks for more of the file while the header
  /// goes on; past the header, the tensors' data is missing.
  #[test]
  fn rejects_truncated_files() {
    let f = sample();
    let (mut end, mut needs) = (None, Vec::new());
    for n in 0..f.len() {
      assert!(super::parse(&f[..n], n as u64).is_err(), "{n} bytes");
      match super::parse(&f[..n], f.len() as u64) {
        Err(Parse::Short(need)) => {
          assert!(end.is_none() && need > n, "{n}: {need}");
          needs.push(need);
        }
        Ok(_) => _ = end.get_or_insert(n),
        Err(Parse::Bad(e)) => panic!("{n}: {e}"),
      }
    }
    let end = end.unwrap();
    assert!(
      needs.iter().all(|&need| need <= end) && end <= super::parse(&f, 1 << 20).unwrap().data
    );
    let short = error(&f[..f.len() - 1]);
    assert_eq!(short, "invalid model: tensor q runs past the end of the file");
  }

  /// No byte of a corrupted header panics or reads past the file.
  #[test]
  fn survives_any_corrupted_byte() {
    let f = sample();
    for i in 0..super::parse(&f, f.len() as u64).unwrap().data {
      for x in [0x01, 0x80, 0xff] {
        let mut bad = f.clone();
        bad[i] ^= x;
        if let Ok(g) = parse(bad) {
          for key in g.meta.keys() {
            let _ =
              (g.value(key).is_ok(), g.array::<&str>(key).is_ok(), g.array::<i32>(key).is_ok());
          }
          for (name, t) in &g.tensors {
            if let Ok(t) = g.tensor(name, &t.dims.clone()) {
              t.to_f32().unwrap();
            }
          }
        }
      }
    }
  }

  #[test]
  fn rejects_corrupt_counts_and_lengths() {
    let f = sample();
    let set = |at: usize, v: u64| {
      let mut f = f.clone();
      f[at..at + 8].copy_from_slice(&v.to_le_bytes());
      error(&f)
    };
    assert!(set(16, u64::MAX).contains("more than"), "keys");
    assert!(set(8, 1 << 40).contains("more than"), "tensors");
    // The first key's length, and the first array's count (`a.tokens` after `a.n`'s 19 bytes).
    assert!(set(24, u64::MAX).contains("runs past the end"), "{}", set(24, u64::MAX));
    let count = 24 + 19 + 8 + 8 + 4 + 4;
    assert_eq!(f[count], 2);
    assert!(set(count, u64::MAX).contains("strings runs past"), "{}", set(count, u64::MAX));
    let count = f.windows(11).position(|w| w == b"a.durations").unwrap() + 11 + 4 + 4;
    assert!(set(count, u64::MAX / 2).contains("runs past the end"));
    assert!(set(count, 1 << 62).contains("runs past the end"));

    // `w`'s dims, its offset, and the type of `q`.
    let w = infos(&f);
    assert!(set(w + 9 + 4, u64::MAX).contains("corrupt tensor info"), "{}", set(w + 13, u64::MAX));
    assert!(set(w + 9 + 4, 1 << 40).contains("runs past the end"));
    assert!(set(w + 9 + 4 + 16 + 4, 7).contains("not a multiple of the alignment"));
    assert!(set(w + 9 + 4 + 16 + 4, 1 << 20).contains("runs past the end"));
    let mut n_dims = f.clone();
    n_dims[w + 9] = 5;
    assert!(error(&n_dims).contains("5 dimensions"));
  }

  #[test]
  fn rejects_corrupt_structure() {
    let tensor = |b: Builder| b.raw("w", &[32], 0, vec![0; 128]);
    let mut nested = Builder::default();
    let out = nested.key("a", 9);
    out.extend(9u32.to_le_bytes());
    out.extend(1u64.to_le_bytes());
    assert_eq!(error(&nested.build()), "invalid model: arrays of arrays are not supported");
    let mut unknown = Builder::default();
    unknown.key("a", 13).push(0);
    assert_eq!(error(&unknown.build()), "invalid model: unknown GGUF value type 13");
    let twice = Builder::default().u32("a", 1).u32("a", 2).build();
    assert_eq!(error(&twice), "invalid model: metadata key a twice");
    let twice = tensor(tensor(Builder::default())).build();
    assert_eq!(error(&twice), "invalid model: tensor w twice");
    for align in [0, 3, 1 << 20] {
      let f = tensor(Builder::default().u32("general.alignment", align)).build();
      assert!(error(&f).contains("not a power of two"), "{align}");
    }
    // Q8_0 rows of whole 32-weight blocks only.
    let q8 = Builder::default().raw("q", &[33], 8, vec![0; 64]).build();
    assert!(error(&q8).contains("corrupt tensor info"), "{}", error(&q8));
    let dims = Builder::default().raw("w", &[1 << 32, 1 << 32, 1 << 32], 0, Vec::new()).build();
    assert!(error(&dims).contains("corrupt tensor info"));
    // Q8_0 bytes past `usize`: n / 32 · 34 wraps to 16 unchecked.
    let q8 = Builder::default().raw("q", &[17361641481138401536], 8, Vec::new()).build();
    assert!(error(&q8).contains("corrupt tensor info"), "{}", error(&q8));
    // A tensor without dims, or with an empty one, which loaders would index or divide by.
    for dims in [&[][..], &[0], &[32, 0]] {
      let f = Builder::default().raw("w", dims, 0, Vec::new()).build();
      assert_eq!(error(&f), format!("invalid model: tensor w: shape {dims:?}"));
    }
    let mut version = sample();
    version[4] = 2;
    assert_eq!(error(&version), "invalid model: unsupported GGUF version 2");
    assert_eq!(error(b"GGUG\x03\0\0\0"), "invalid model: not a GGUF file");
  }

  /// A header of more than `MAX_HEADER` fails before it is read; a type wavo doesn't read fails
  /// only when its tensor is.
  #[test]
  fn limits_and_other_types() {
    let mut f = Builder::default().str("a", "").build();
    let at = 24 + 8 + 1 + 4;
    f[at..at + 8].copy_from_slice(&(100u64 << 20).to_le_bytes());
    match super::parse(&f, 1 << 30) {
      Err(Parse::Bad(e)) => assert!(e.to_string().contains("over 64 MiB"), "{e}"),
      _ => panic!("parsed"),
    }

    let f = Builder::default().raw("k", &[256], 10, vec![0; 84]).tensor("w", &[2]).build();
    let g = parse(f).unwrap();
    let e = g.tensor("k", &[256]).err().unwrap().to_string();
    assert_eq!(
      e,
      "invalid model: tensor k is Q2_K: wavo reads F32, F16, BF16, Q8_0, Q5_0, Q4_0, Q4_1, Q5_1, Q4_K, Q5_K and Q6_K"
    );
    assert!(g.tensor("w", &[2]).is_ok());
  }

  /// A header of 3 MiB and a tensor of 2 floats, after the architecture.
  fn long() -> Vec<u8> {
    let long = "x".repeat(3 << 20);
    let f = Builder::default().str("general.architecture", "gigaam").str("a", &long).raw(
      "w",
      &[2],
      0,
      [1.5f32, -2.0].iter().flat_map(|x| x.to_le_bytes()).collect(),
    );
    f.build()
  }

  /// `open` reads past its first MiB when the header is longer, and rejects empty or truncated
  /// files cleanly without looping.
  #[test]
  fn long_headers() {
    let path = std::env::temp_dir().join(format!("wavo-{}-long.gguf", std::process::id()));
    std::fs::write(&path, long()).unwrap();
    let g = Gguf::open(&path).unwrap();
    assert_eq!(g.get::<&str>("a").unwrap().len(), 3 << 20);
    assert_eq!(g.tensor("w", &[2]).unwrap().to_f32().unwrap(), [1.5, -2.0]);
    #[cfg(feature = "hub")]
    assert_eq!(g.without_data().tensor("w", &[2]).unwrap().to_f32().unwrap(), [0.0, 0.0]);

    for bytes in [&[][..], &b"GGUF\x03\0\0\0"[..]] {
      std::fs::write(&path, bytes).unwrap();
      assert!(Gguf::open(&path).is_err());
    }
    // `without_data` took `g` above when the hub feature is on, closing its file already.
    #[cfg(not(feature = "hub"))]
    drop(g);
    std::fs::remove_file(&path).unwrap();
  }

  /// `peek` finds a key in a part of a header, and a header alone reads its tensors as zeros.
  #[cfg(feature = "hub")]
  #[test]
  fn headers_alone() {
    let f = long();
    let len = f.len() as u64;
    assert_eq!(peek(&f[..200], len, "general.architecture").as_deref(), Some("gigaam"));
    assert_eq!(peek(&f[..200], len, "a"), None);
    let mut n = FIRST;
    let g = loop {
      match Gguf::from_head(&f[..n], len) {
        Ok(g) => break g,
        Err(Parse::Short(need)) => (need > n).then(|| n = need).unwrap(),
        Err(Parse::Bad(e)) => panic!("{e}"),
      }
    };
    let w = g.tensor("w", &[2]).unwrap();
    assert!(!w.has_data());
    assert_eq!(w.to_f32().unwrap(), [0.0, 0.0]);
    let mut called = false;
    w.read(8, |_, _| called = true).unwrap();
    assert!(!called);
  }
}
