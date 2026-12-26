// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Opt-in, best-effort persistence for Vulkan [`wgpu::PipelineCache`] blobs.
//!
//! `wgpu 30.0.2` supports `Features::PIPELINE_CACHE` only on Vulkan; on other backends (or when
//! the adapter lacks the feature or `WAVO_PIPELINE_CACHE` is unset/`0`) everything degrades to
//! `None` without panicking or writing to disk.
//!
//! Security: cached pipeline blobs are treated as trusted locally produced driver data. Do not
//! point `WAVO_PIPELINE_CACHE` at a directory writable by untrusted users or inside a repository.

use std::ffi::OsStr;
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Bump whenever `wavo`'s pipeline cache filename schema or validation policy changes.
///
/// Vulkan driver cache headers handle device/driver compatibility; shader changes alone do not
/// make reuse unsafe because drivers key cached pipelines by SPIR-V and compilation options.
pub(super) const SCHEMA_VERSION: u32 = 1;

/// Upper bound on cached pipeline blob size for both reads and writes (256 MiB).
const MAX_CACHE_BYTES: u64 = 256 << 20;

/// Maximum retries when allocating a unique sibling temp file via `create_new(true)`.
const MAX_TMP_ATTEMPTS: usize = 64;

/// Process-local monotonic counter combined with PID so concurrent writes never share a temp path.
static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(0);

/// Deterministic 64-bit FNV-1a hash used for cache keys and unchanged-blob detection.
const fn fnv1a_64(bytes: &[u8]) -> u64 {
  let mut h = 0xcbf2_9ce4_8422_2325u64;
  let mut i = 0;
  while i < bytes.len() {
    h ^= bytes[i] as u64;
    h = h.wrapping_mul(0x0100_0000_01b3);
    i += 1;
  }
  h
}

/// Fast length + FNV-1a digest used to skip redundant writes when cache bytes are unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BlobDigest {
  len: usize,
  hash: u64,
}

impl BlobDigest {
  const fn of(bytes: &[u8]) -> Self {
    Self { len: bytes.len(), hash: fnv1a_64(bytes) }
  }
}

/// Mixes `wavo` version, [`SCHEMA_VERSION`], and adapter backend/vendor/device/driver strings into
/// a filesystem-safe cache filename stem.
///
/// Returns `None` on non-Vulkan backends because `wgpu 30.0.2` only persists Vulkan caches.
pub(super) fn cache_key(info: &wgpu::AdapterInfo) -> Option<String> {
  if info.backend != wgpu::Backend::Vulkan {
    return None;
  }
  let mut h = 0xcbf2_9ce4_8422_2325u64;
  let mut feed = |bytes: &[u8]| {
    for &b in bytes {
      h ^= u64::from(b);
      h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h ^= 0xff;
    h = h.wrapping_mul(0x0100_0000_01b3);
  };
  feed(env!("CARGO_PKG_VERSION").as_bytes());
  feed(&SCHEMA_VERSION.to_le_bytes());
  feed(info.driver.trim().as_bytes());
  feed(info.driver_info.trim().as_bytes());
  Some(format!("vulkan-{:04x}-{:04x}-v{SCHEMA_VERSION}-{h:016x}.bin", info.vendor, info.device))
}

/// Resolves the pipeline cache directory from `WAVO_PIPELINE_CACHE`.
///
/// - Unset, empty, `"0"`, or `"false"`: disabled (`None`).
/// - `"1"` or `"true"`: `<platform cache>/wavo/pipelines`.
/// - Any other value: treated as an explicit directory path.
pub(super) fn resolve_cache_dir(env_val: Option<&OsStr>) -> Option<PathBuf> {
  let val = env_val?;
  if val.is_empty() {
    return None;
  }
  if let Some(s) = val.to_str() {
    match s.trim() {
      "" | "0" | "false" => return None,
      "1" | "true" => return platform_cache_dir(),
      path => return Some(PathBuf::from(path)),
    }
  }
  Some(PathBuf::from(val))
}

fn platform_cache_dir() -> Option<PathBuf> {
  #[cfg(target_os = "macos")]
  {
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Caches/wavo/pipelines"))
  }
  #[cfg(windows)]
  {
    std::env::var_os("LOCALAPPDATA")
      .or_else(|| std::env::var_os("APPDATA"))
      .map(|d| PathBuf::from(d).join("wavo").join("pipelines"))
  }
  #[cfg(not(any(target_os = "macos", windows)))]
  {
    std::env::var_os("XDG_CACHE_HOME")
      .filter(|v| !v.is_empty())
      .map(PathBuf::from)
      .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
      .map(|d| d.join("wavo/pipelines"))
  }
}

/// Reads cached pipeline bytes through a single opened file handle if it is a regular file,
/// non-empty, and fits within [`MAX_CACHE_BYTES`].
pub(super) fn load_bytes(path: &Path) -> Option<Vec<u8>> {
  load_bytes_bounded(path, MAX_CACHE_BYTES)
}

fn load_bytes_bounded(path: &Path, max_bytes: u64) -> Option<Vec<u8>> {
  let file = File::open(path).ok()?;
  let meta = file.metadata().ok()?;
  if !meta.is_file() || meta.len() == 0 || meta.len() > max_bytes {
    return None;
  }
  let mut bytes = Vec::new();
  file.take(max_bytes.saturating_add(1)).read_to_end(&mut bytes).ok()?;
  if bytes.is_empty() || bytes.len() as u64 > max_bytes {
    return None;
  }
  Some(bytes)
}

/// Allocates a unique sibling temporary file using `create_new(true)` and a monotonic counter.
fn create_unique_tmp(path: &Path) -> std::io::Result<(PathBuf, File)> {
  let pid = std::process::id();
  let mut last_err = None;
  for _ in 0..MAX_TMP_ATTEMPTS {
    let seq = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp-{pid}-{seq}"));
    match OpenOptions::new().write(true).create_new(true).open(&tmp) {
      Ok(file) => return Ok((tmp, file)),
      Err(e) if e.kind() == ErrorKind::AlreadyExists => last_err = Some(e),
      Err(e) => return Err(e),
    }
  }
  Err(last_err.unwrap_or_else(|| {
    std::io::Error::new(ErrorKind::AlreadyExists, "could not allocate unique temp cache file")
  }))
}

/// Writes `data` to `path` via a unique sibling temporary file and atomic rename, enforcing
/// [`MAX_CACHE_BYTES`].
#[cfg(test)]
fn save_bytes_atomic(path: &Path, data: &[u8]) -> std::io::Result<()> {
  save_bytes_atomic_bounded(path, data, MAX_CACHE_BYTES)
}

fn save_bytes_atomic_bounded(path: &Path, data: &[u8], max_bytes: u64) -> std::io::Result<()> {
  if data.len() as u64 > max_bytes {
    return Err(std::io::Error::new(
      ErrorKind::InvalidInput,
      format!("pipeline cache blob exceeds {max_bytes} bytes"),
    ));
  }
  let parent = path.parent().ok_or_else(|| {
    std::io::Error::new(ErrorKind::InvalidInput, "pipeline cache path has no parent")
  })?;
  std::fs::create_dir_all(parent)?;
  let (tmp, mut file) = create_unique_tmp(path)?;
  if let Err(e) = file.write_all(data).and_then(|()| file.flush()) {
    drop(file);
    let _ = std::fs::remove_file(&tmp);
    return Err(e);
  }
  drop(file);
  if let Err(e) = std::fs::rename(&tmp, path) {
    let _ = std::fs::remove_file(&tmp);
    return Err(e);
  }
  Ok(())
}

/// Writes `data` only when non-empty, within `max_bytes`, and different from `loaded`.
fn persist_if_changed(
  path: &Path,
  loaded: &mut Option<BlobDigest>,
  data: &[u8],
  max_bytes: u64,
) -> std::io::Result<bool> {
  if data.is_empty() || data.len() as u64 > max_bytes {
    return Ok(false);
  }
  let digest = BlobDigest::of(data);
  if *loaded == Some(digest) {
    return Ok(false);
  }
  save_bytes_atomic_bounded(path, data, max_bytes)?;
  *loaded = Some(digest);
  Ok(true)
}

/// Active driver-level pipeline cache and optional backing file path.
pub(super) struct PipelineCacheHandle {
  cache: wgpu::PipelineCache,
  path: Option<PathBuf>,
  loaded: Option<BlobDigest>,
}

impl PipelineCacheHandle {
  /// Opens a [`wgpu::PipelineCache`] when `device` has `Features::PIPELINE_CACHE` enabled.
  ///
  /// When `dir` and [`cache_key`] both yield a path, existing bytes are loaded as a hint with
  /// `fallback: true`, so corrupt or stale files degrade cleanly to an empty cache.
  pub(super) fn open(
    device: &wgpu::Device,
    info: &wgpu::AdapterInfo,
    dir: Option<&Path>,
  ) -> Option<Self> {
    if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
      return None;
    }
    let path = dir.zip(cache_key(info)).map(|(d, k)| d.join(k));
    let data = path.as_deref().and_then(load_bytes);
    let loaded = data.as_deref().map(BlobDigest::of);
    // SAFETY: `fallback: true` allows wgpu-core to discard corrupt, stale, or mismatched blobs
    // and initialize an empty cache instead of failing.
    let cache = unsafe {
      device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
        label: Some("wavo"),
        data: data.as_deref(),
        fallback: true,
      })
    };
    Some(Self { cache, path, loaded })
  }

  pub(super) fn get(&self) -> &wgpu::PipelineCache {
    &self.cache
  }

  /// Persists the driver's cache blob atomically when backed by a file path, non-empty, within
  /// [`MAX_CACHE_BYTES`], and changed since load.
  pub(super) fn save(&mut self) -> std::io::Result<bool> {
    let Some(path) = self.path.as_deref() else {
      return Ok(false);
    };
    let Some(data) = self.cache.get_data() else {
      return Ok(false);
    };
    persist_if_changed(path, &mut self.loaded, &data, MAX_CACHE_BYTES)
  }
}

impl Drop for PipelineCacheHandle {
  fn drop(&mut self) {
    let _ = self.save();
  }
}

#[cfg(test)]
mod tests {
  use std::time::{Duration, SystemTime};

  use super::*;

  fn temp_dir(name: &str) -> PathBuf {
    let seq = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
    let dir =
      std::env::temp_dir().join(format!("wavo-pipe-cache-{name}-{}-{seq}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
  }

  fn vulkan_info(vendor: u32, device: u32, driver: &str, driver_info: &str) -> wgpu::AdapterInfo {
    wgpu::AdapterInfo {
      vendor,
      device,
      driver: driver.into(),
      driver_info: driver_info.into(),
      ..wgpu::AdapterInfo::new(wgpu::DeviceType::IntegratedGpu, wgpu::Backend::Vulkan)
    }
  }

  #[test]
  fn cache_key_varies_by_adapter_and_driver() {
    let base = vulkan_info(0x1002, 0x15bf, "radv", "Mesa 25.0");
    let k1 = cache_key(&base).expect("vulkan key");
    assert_eq!(k1, cache_key(&base).unwrap());
    assert!(k1.starts_with(&format!("vulkan-1002-15bf-v{SCHEMA_VERSION}-")));
    assert!(k1.ends_with(".bin"));
    assert_ne!(k1, cache_key(&vulkan_info(0x1002, 0x15bf, "radv", "Mesa 25.1")).unwrap());
    assert_ne!(k1, cache_key(&vulkan_info(0x10de, 0x28e0, "NVIDIA", "560")).unwrap());

    let metal = wgpu::AdapterInfo::new(wgpu::DeviceType::IntegratedGpu, wgpu::Backend::Metal);
    assert!(cache_key(&metal).is_none());
  }

  #[test]
  fn resolve_cache_dir_is_opt_in() {
    assert!(resolve_cache_dir(None).is_none());
    assert!(resolve_cache_dir(Some(OsStr::new(""))).is_none());
    assert!(resolve_cache_dir(Some(OsStr::new("0"))).is_none());
    assert!(resolve_cache_dir(Some(OsStr::new("false"))).is_none());
    assert_eq!(
      resolve_cache_dir(Some(OsStr::new("/tmp/custom-wavo-cache"))),
      Some(PathBuf::from("/tmp/custom-wavo-cache"))
    );
    assert!(
      resolve_cache_dir(Some(OsStr::new("1")))
        .is_none_or(|p| p.ends_with("wavo/pipelines") || p.ends_with("wavo\\pipelines"))
    );
  }

  #[test]
  fn load_and_save_atomic_roundtrip_and_corrupt_fallback() {
    let dir = temp_dir("roundtrip");
    let path = dir.join("nested/cache.bin");

    assert!(load_bytes(&path).is_none());
    save_bytes_atomic(&path, b"").expect("write empty");
    assert!(load_bytes(&path).is_none(), "empty cache file is ignored");

    save_bytes_atomic(&path, b"blob-v1").expect("write v1");
    assert_eq!(load_bytes(&path).as_deref(), Some(b"blob-v1".as_slice()));

    save_bytes_atomic(&path, b"blob-v2").expect("overwrite v2");
    assert_eq!(load_bytes(&path).as_deref(), Some(b"blob-v2".as_slice()));
    let leftovers: Vec<_> = std::fs::read_dir(path.parent().unwrap())
      .unwrap()
      .filter_map(|e| e.ok())
      .filter(|e| e.file_name().to_string_lossy().contains(".tmp-"))
      .collect();
    assert!(leftovers.is_empty(), "temp files must be cleaned up: {leftovers:?}");

    // Directory path is rejected cleanly without panicking.
    assert!(load_bytes(&dir).is_none());

    // Arbitrary corrupt bytes load as-is (wgpu `fallback: true` discards them safely).
    save_bytes_atomic(&path, b"\xde\xad\xbe\xef").expect("write corrupt bytes");
    assert_eq!(load_bytes(&path).as_deref(), Some(b"\xde\xad\xbe\xef".as_slice()));

    let _ = std::fs::remove_dir_all(&dir);
  }

  #[test]
  fn oversized_read_and_write_are_rejected() {
    let dir = temp_dir("oversized");
    let path = dir.join("cache.bin");

    save_bytes_atomic_bounded(&path, b"1234", 4).expect("exact limit write succeeds");
    assert_eq!(load_bytes_bounded(&path, 4).as_deref(), Some(b"1234".as_slice()));
    assert!(load_bytes_bounded(&path, 3).is_none(), "read past limit returns None");

    let err = save_bytes_atomic_bounded(&path, b"12345", 4).expect_err("oversized write fails");
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
    assert_eq!(
      load_bytes_bounded(&path, 16).as_deref(),
      Some(b"1234".as_slice()),
      "rejected write leaves existing file intact"
    );

    let mut loaded = Some(BlobDigest::of(b"1234"));
    assert!(!persist_if_changed(&path, &mut loaded, b"12345", 4).unwrap());
    assert_eq!(load_bytes_bounded(&path, 16).as_deref(), Some(b"1234".as_slice()));

    let _ = std::fs::remove_dir_all(&dir);
  }

  #[test]
  fn concurrent_temp_files_never_collide() {
    let dir = temp_dir("concurrent");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("cache.bin");

    let mut handles = Vec::new();
    for _ in 0..8 {
      let p = path.clone();
      handles.push(std::thread::spawn(move || {
        let mut created = Vec::new();
        for _ in 0..16 {
          let (tmp, _file) = create_unique_tmp(&p).expect("unique temp file");
          created.push(tmp);
        }
        created
      }));
    }
    let mut paths: Vec<PathBuf> =
      handles.into_iter().flat_map(|h| h.join().expect("worker succeeded")).collect();
    let total = paths.len();
    paths.sort();
    paths.dedup();
    assert_eq!(paths.len(), total, "every created temp file must be distinct");

    for tmp in paths {
      let _ = std::fs::remove_file(tmp);
    }
    let _ = std::fs::remove_dir_all(&dir);
  }

  #[test]
  fn unchanged_bytes_skip_rewrite() {
    let dir = temp_dir("unchanged");
    let path = dir.join("cache.bin");

    let mut loaded = None;
    assert!(persist_if_changed(&path, &mut loaded, b"blob-v1", MAX_CACHE_BYTES).unwrap());
    assert_eq!(loaded, Some(BlobDigest::of(b"blob-v1")));

    // Backdate mtime so a skipped write is unmistakably preserved.
    let old = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    File::options().write(true).open(&path).unwrap().set_modified(old).unwrap();
    let before = std::fs::metadata(&path).unwrap().modified().unwrap();

    assert!(!persist_if_changed(&path, &mut loaded, b"blob-v1", MAX_CACHE_BYTES).unwrap());
    assert_eq!(std::fs::metadata(&path).unwrap().modified().unwrap(), before);

    // Empty output never overwrites a populated cache.
    assert!(!persist_if_changed(&path, &mut loaded, b"", MAX_CACHE_BYTES).unwrap());
    assert_eq!(std::fs::metadata(&path).unwrap().modified().unwrap(), before);
    assert_eq!(load_bytes(&path).as_deref(), Some(b"blob-v1".as_slice()));

    // Changed output writes and advances the digest.
    assert!(persist_if_changed(&path, &mut loaded, b"blob-v2", MAX_CACHE_BYTES).unwrap());
    assert_eq!(loaded, Some(BlobDigest::of(b"blob-v2")));
    assert_eq!(load_bytes(&path).as_deref(), Some(b"blob-v2".as_slice()));
    assert!(!persist_if_changed(&path, &mut loaded, b"blob-v2", MAX_CACHE_BYTES).unwrap());

    let _ = std::fs::remove_dir_all(&dir);
  }

  #[test]
  fn open_returns_none_without_pipeline_cache_feature() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
      backends: wgpu::Backends::NOOP,
      backend_options: wgpu::BackendOptions {
        noop: wgpu::NoopBackendOptions {
          enable: true,
          features: Some(wgpu::Features::IMMEDIATES),
          ..Default::default()
        },
        ..Default::default()
      },
      ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter =
      pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        .expect("noop adapter");
    let (device, _queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
      required_features: wgpu::Features::IMMEDIATES,
      ..Default::default()
    }))
    .expect("noop device");
    let info = vulkan_info(0x1002, 0x15bf, "radv", "Mesa 25.0");
    assert!(PipelineCacheHandle::open(&device, &info, None).is_none());
  }
}
