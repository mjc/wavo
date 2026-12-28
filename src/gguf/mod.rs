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
  q4_0_packed, q4_1_packed, q4_codes, q4k_codes, q4k_group_dm, q4k_packed, q4k_packed_gpu,
  q4k_q5k_scales, q5_1_packed, q5_codes, q5_packed, q5k_codes, q5k_packed_gpu, q6k_codes,
  q6k_packed_gpu, q6k_scales, scale_min_k4,
};
#[cfg(test)]
use blocks::{q4k_dm_bytes, q5k_scales, q6k_packed};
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

  /// Duplicates the underlying file descriptor so a reader can outlive [`Gguf`].
  fn try_clone(&self) -> std::io::Result<Self> {
    #[cfg(any(unix, windows))]
    {
      Ok(Self { file: self.file.try_clone()? })
    }
    #[cfg(not(any(unix, windows)))]
    {
      let file = self.file.lock().unwrap_or_else(|e| e.into_inner());
      Ok(Self { file: std::sync::Mutex::new(file.try_clone()?) })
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

  /// Returns a positioned reader for row-aligned 2D file-backed tensors, letting callers decode
  /// individual rows on demand without keeping the tensor resident in anonymous RAM.
  pub(crate) fn row_file(&self) -> Result<Option<TensorFile>> {
    let Some(file) = &self.gguf.file else { return Ok(None) };
    let [width, rows] = self.dims else { return Ok(None) };
    let layout = self.ty.layout();
    if *width == 0 || *rows == 0 || !width.is_multiple_of(layout.elems) {
      return Ok(None);
    }
    let row_bytes = (width / layout.elems) * layout.bytes;
    Ok(Some(TensorFile {
      file: file.try_clone()?,
      ty: self.ty,
      width: *width,
      rows: *rows,
      row_bytes,
      start: self.start as u64,
    }))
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

/// Owned positioned reader over a 2D row-aligned file-backed tensor.
pub(crate) struct TensorFile {
  file: Source,
  ty: Type,
  width: usize,
  rows: usize,
  row_bytes: usize,
  start: u64,
}

impl TensorFile {
  /// Reads and decodes row `row` into `out[..width]`, reusing `raw` as the read buffer.
  pub(crate) fn row_into(&self, row: usize, raw: &mut Vec<u8>, out: &mut [f32]) -> Result<()> {
    if row >= self.rows {
      bail!("tensor row {row} out of bounds ({})", self.rows);
    }
    if out.len() < self.width {
      bail!("tensor row output has {} floats, needs {}", out.len(), self.width);
    }
    raw.resize(self.row_bytes, 0);
    let offset = (row as u64)
      .checked_mul(self.row_bytes as u64)
      .and_then(|o| self.start.checked_add(o))
      .ok_or_else(|| Error::Model("tensor row offset overflows u64".into()))?;
    self.file.read_at(raw, offset)?;
    let layout = self.ty.layout();
    let decode = self.ty.decode();
    for (block, values) in
      raw.chunks_exact(layout.bytes).zip(out[..self.width].chunks_exact_mut(layout.elems))
    {
      decode(block, values);
    }
    Ok(())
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
pub(crate) mod tests;
