// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use wavo::Backend;
use wavo::hub::{Hub, ModelInfo};

use super::{Server, not_downloaded};
use crate::http::{Res, fail};
use crate::models;

pub(super) struct Loaded {
  pub(super) info: &'static ModelInfo,
  pub(super) model: wavo::Model,
  /// Whether it times tokens, not segments only: see `models::timed`.
  pub(super) timed: bool,
}

/// A loaded model and when a request last took it (or `free_entry` last saw one using it).
pub(super) struct Entry<T> {
  pub(super) item: Arc<T>,
  used: Instant,
}

impl<T> Entry<T> {
  fn new(item: Arc<T>) -> Self {
    Self { item, used: Instant::now() }
  }

  fn touch(&mut self) {
    self.used = Instant::now();
  }
}

/// An idle-evictable slot holding at most one loaded model instance.
pub(super) struct Slot<T> {
  pub(super) name: Cow<'static, str>,
  inner: Mutex<Option<Entry<T>>>,
}

/// Returns already-freed interior heap pages to the OS after model load on glibc Linux.
/// Does not evict loaded models or caches.
pub(super) fn trim_heap() {
  #[cfg(all(target_os = "linux", target_env = "gnu"))]
  {
    unsafe extern "C" {
      fn malloc_trim(pad: usize) -> std::ffi::c_int;
    }
    // SAFETY: standard glibc call with no pointer arguments.
    unsafe {
      malloc_trim(0);
    }
  }
}

impl<T> Slot<T> {
  pub(super) fn new(name: impl Into<Cow<'static, str>>, item: Option<Arc<T>>) -> Self {
    Self { name: name.into(), inner: Mutex::new(item.map(Entry::new)) }
  }

  pub(super) fn get_or_load(&self, load: impl FnOnce() -> Res<Arc<T>>) -> Res<Arc<T>> {
    let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(entry) = &mut *guard {
      entry.touch();
      return Ok(entry.item.clone());
    }

    let item = load()?;
    trim_heap();
    guard.replace(Entry::new(item.clone()));
    Ok(item)
  }

  pub(super) fn clear(&self) {
    *self.inner.lock().unwrap_or_else(PoisonError::into_inner) = None;
  }

  pub(super) fn free_idle(&self, after: Duration) {
    let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
    free_entry(&mut guard, &self.name, after);
  }

  pub(super) fn loaded_name(&self) -> Option<&str> {
    self.inner.try_lock().ok()?.as_ref().map(|_| self.name.as_ref())
  }
}

/// A model given on the command line, its file, its GGUF's `general.languages`, and its slot.
pub(super) struct Given {
  pub(super) info: &'static ModelInfo,
  pub(super) path: PathBuf,
  pub(super) langs: Vec<String>,
  pub(super) slot: Slot<Loaded>,
}

/// The models loaded on request: the last one asked for stays loaded (with `--unload-after`, until
/// it is idle that long), the others only while requests use them.
pub(super) struct Extra<T> {
  pub(super) last: Option<Entry<T>>,
  pub(super) used: Vec<Weak<T>>,
}

impl<T> Extra<T> {
  /// The model `is` picks among the loaded ones, else the one `load` loads, which becomes the
  /// last; the previous last one's memory goes once its requests finish.
  pub(super) fn get(
    &mut self,
    is: impl Fn(&T) -> bool,
    load: impl FnOnce() -> Res<Arc<T>>,
  ) -> Res<Arc<T>> {
    self.used.retain(|x| x.strong_count() > 0);
    let loaded = match self.used.iter().filter_map(Weak::upgrade).find(|x| is(x)) {
      Some(loaded) => loaded,
      None => {
        self.last = None;
        let loaded = load()?;
        trim_heap();
        self.used.push(Arc::downgrade(&loaded));
        loaded
      }
    };
    self.last = Some(Entry::new(loaded.clone()));
    Ok(loaded)
  }
}

pub(super) fn load(info: &'static ModelInfo, path: &Path, on: Backend) -> Result<Arc<Loaded>> {
  let (model, timed) = (crate::load(path, on)?, models::timed(path));
  trim_heap();
  Ok(Arc::new(Loaded { info, model, timed }))
}

/// The diarization model at `path`, on the GPU `on` names also when the speech models run on the
/// Neural Engine, as in `wavo run --diarize`.
pub(super) fn load_diarizer(path: &Path, on: Backend) -> Result<wavo::Diarizer> {
  let on = if on == Backend::NeuralEngine { Backend::Gpu } else { on };
  wavo::Diarizer::load_with(path, on).with_context(|| format!("loading {}", path.display()))
}

pub(super) fn load_cached<T>(name: &str, load: impl FnOnce(&Path) -> Result<T>) -> Res<Arc<T>> {
  let path = Hub::new().find(name).ok_or_else(|| not_downloaded(name))?;
  load(&path).map(Arc::new).map_err(|e| fail(500, format!("{e:#}")))
}

/// Frees the model in `slot` when no request holds it and none used it for `after`.
pub(super) fn free_entry<T>(slot: &mut Option<Entry<T>>, name: &str, after: Duration) {
  let Some(entry) = slot.as_mut() else { return };
  if Arc::strong_count(&entry.item) > 1 {
    return entry.touch(); // a request uses it
  }

  let idle = entry.used.elapsed();
  if idle >= after {
    eprintln!("freed {name}: no requests for {} s", idle.as_secs());
    *slot = None;
  }
}

pub(super) fn load_translator_in(
  slot: &Slot<wavo::Translator>,
  name: &str,
  backend: Backend,
) -> Res<Arc<wavo::Translator>> {
  slot.get_or_load(|| {
    let path = match Hub::new().resolve(name) {
      Ok(p) => p,
      Err(_) => return Err(not_downloaded(name)),
    };
    crate::load_translator(&path, backend).map(Arc::new).map_err(|e| fail(500, format!("{e:#}")))
  })
}

/// Display name reported in `/health` and `"separation.model"` (basename only, never full path).
pub(super) fn separator_display_name(path: &Path) -> String {
  path
    .file_name()
    .and_then(|n| n.to_str())
    .filter(|n| !n.is_empty())
    .unwrap_or("dbs-tiger")
    .to_string()
}

/// Rejects `separate=true` when the server was not started with `--separator PATH`.
pub(super) fn ensure_separator_configured(path: Option<&Path>) -> Res<()> {
  if path.is_none() {
    return Err(fail(
      400,
      "soundtrack separation is not configured: start wavo serve with --separator PATH",
    ));
  }
  Ok(())
}

/// Display name reported in `/health` and alignment responses (basename only, never full path).
pub(super) fn aligner_display_name(path: &Path) -> String {
  path
    .file_name()
    .and_then(|n| n.to_str())
    .filter(|n| !n.is_empty())
    .unwrap_or("qwen3-forced-aligner")
    .to_string()
}

/// Rejects alignment requests when the server was not started with `--aligner PATH`.
pub(super) fn ensure_aligner_configured(path: Option<&Path>) -> Res<()> {
  if path.is_none() {
    return Err(fail(
      503,
      "forced alignment is not configured: start wavo serve with --aligner PATH",
    ));
  }
  Ok(())
}

/// Validates `--aligner PATH` at startup: must be an existing file with architecture
/// `qwen3_forced_aligner`.
pub(super) fn validate_aligner_path(path: &Path) -> Result<()> {
  let display = path.display();
  let meta = match std::fs::metadata(path) {
    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
      bail!("--aligner {display}: no such file")
    }
    meta => meta.with_context(|| format!("--aligner {display}"))?,
  };
  if !meta.is_file() {
    bail!("--aligner {display}: not a file");
  }
  match models::architecture(path).as_deref() {
    Some(wavo::_ALIGNER_ARCH) => Ok(()),
    Some(arch) => {
      bail!("--aligner {display}: expected a qwen3_forced_aligner model, got {arch:?}")
    }
    None => bail!("--aligner {display}: not a qwen3_forced_aligner GGUF model"),
  }
}

/// Validates `--separator PATH` at startup: must be an existing file with role `Separation`.
pub(super) fn validate_separator_path(path: &Path) -> Result<()> {
  let display = path.display();
  let meta = match std::fs::metadata(path) {
    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
      bail!("--separator {display}: no such file")
    }
    meta => meta.with_context(|| format!("--separator {display}"))?,
  };
  if !meta.is_file() {
    bail!("--separator {display}: not a file");
  }
  if models::role(path) != models::ModelRole::Separation {
    match models::architecture(path) {
      Some(arch) => {
        bail!("--separator {display}: expected a dbs_tiger separation model, got {arch:?}")
      }
      None => bail!("--separator {display}: not a dbs_tiger separation GGUF model"),
    }
  }
  Ok(())
}

impl Server {
  /// Loads `m`, using a CLI-given slot when present, else the on-demand cache. 404 when not
  /// downloaded.
  pub(super) fn pick_info(&self, m: &'static ModelInfo, name: &str) -> Res<Arc<Loaded>> {
    // The model itself, a custom one at its commit as a link may name another revision of its
    // file, or the one listed under that id.
    if let Some(i) = self.models.iter().position(|x| x.info == m || x.info.name == name) {
      return self.given(i);
    }

    let mut extra = self.extra.lock().unwrap_or_else(PoisonError::into_inner);
    extra.get(|x| x.info == m, || self.fetch(m, name))
  }

  /// The `i`th model given on the command line, loaded again from its file when it was freed.
  pub(super) fn given(&self, i: usize) -> Res<Arc<Loaded>> {
    let g = &self.models[i];
    g.slot.get_or_load(|| {
      let name = g.info.name;
      if !g.path.is_file() {
        return Err(not_downloaded(name));
      }
      load(g.info, &g.path, self.backend).map_err(|e| fail(500, format!("{e:#}")))
    })
  }

  /// The diarization model, loaded again from the cache when it isn't; 404 when it is not
  /// downloaded.
  pub(super) fn speakers(&self) -> Res<Arc<wavo::Diarizer>> {
    self.speakers.get_or_load(|| load_cached(crate::DIARIZER, |p| load_diarizer(p, self.backend)))
  }

  /// When `enabled`, loads the voice activity detector from the cache on demand; 404 when it is
  /// not downloaded.
  pub(super) fn vad(&self, enabled: bool) -> Res<Option<Arc<wavo::Vad>>> {
    if !enabled {
      return Ok(None);
    }
    self
      .detector
      .get_or_load(|| load_cached(crate::DETECTOR, |p| crate::load_vad(p, self.backend)))
      .map(Some)
  }

  /// The speaker-embedding model, loaded from the cache when freed; 404 when not downloaded.
  pub(super) fn clusterer(&self) -> Res<Arc<wavo::SpeakerEmbedder>> {
    self
      .clusterer
      .get_or_load(|| load_cached(crate::CLUSTERER, |p| crate::load_clusterer(p, self.backend)))
  }

  /// Loads the translation model on demand; 404 when it is not downloaded.
  pub(super) fn translator(&self) -> Res<Arc<wavo::Translator>> {
    load_translator_in(&self.translator, &self.translate_model, self.backend)
  }

  /// Rejects `separate=true` early when the server was not started with `--separator PATH`.
  pub(super) fn ensure_separator_configured(&self) -> Res<()> {
    ensure_separator_configured(self.separator_path.as_deref())
  }

  /// Loads the configured soundtrack separator lazily; 400 when `--separator` was not provided.
  pub(super) fn separator(&self) -> Res<Arc<wavo::Separator>> {
    ensure_separator_configured(self.separator_path.as_deref())?;
    let path = self.separator_path.as_deref().expect("checked above");
    self.separator.get_or_load(|| {
      crate::load_separator(path, self.backend)
        .map(Arc::new)
        .map_err(|e| fail(500, format!("{e:#}")))
    })
  }

  /// Rejects alignment requests early when the server was not started with `--aligner PATH`.
  pub(super) fn ensure_aligner_configured(&self) -> Res<()> {
    ensure_aligner_configured(self.aligner_path.as_deref())
  }

  /// Loads the configured forced aligner lazily; 503 when `--aligner` was not provided.
  pub(super) fn aligner(&self) -> Res<Arc<wavo::Aligner>> {
    ensure_aligner_configured(self.aligner_path.as_deref())?;
    let path = self.aligner_path.as_deref().expect("checked above");
    self.aligner.get_or_load(|| {
      crate::load_aligner(path, self.backend).map(Arc::new).map_err(|e| fail(500, format!("{e:#}")))
    })
  }

  /// Loads a downloaded model from the cache by the `name` a request gave, which `Hub::find` takes
  /// to the file of `m`, a link's at its commit; 404 for one not downloaded.
  pub(super) fn fetch(&self, m: &'static ModelInfo, name: &str) -> Res<Arc<Loaded>> {
    let path = Hub::new().find(name).ok_or_else(|| not_downloaded(name))?;
    load(m, &path, self.backend).map_err(|e| fail(500, format!("{e:#}")))
  }
}
