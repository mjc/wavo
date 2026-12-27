// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! A host may reserve its discrete GPU while a child of a configured cgroup is populated.
//! Only the serving process needs to know the path. No launcher API or process scan.
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};
use std::{fs, io};

use anyhow::{Context, Result};
use wavo::{Backend, DeviceKind};

use super::Server;

const QUIET: Duration = Duration::from_secs(60);

pub(super) struct Reservation {
  root: PathBuf,
  preferred: Backend,
  fallback: Backend,
  release_at: Option<Instant>,
}

impl Reservation {
  pub(super) fn configured(on: Backend) -> Result<Option<Self>> {
    if !cfg!(target_os = "linux") || !matches!(on, Backend::Auto | Backend::Gpu) {
      return Ok(None);
    }
    let Some(root) = std::env::var_os("WAVO_GPU_RESERVATION_DIR").filter(|v| !v.is_empty()) else {
      return Ok(None);
    };
    let devices = wavo::first_gpus().context("listing GPUs for reservations")?;
    let find = |kind| devices.iter().position(|d| d.kind == kind).map(Backend::GpuAt);
    let (Some(preferred), Some(fallback)) =
      (find(DeviceKind::DiscreteGpu), find(DeviceKind::IntegratedGpu))
    else {
      return Ok(None);
    };
    Ok(Some(Self { root: root.into(), preferred, fallback, release_at: None }))
  }

  pub(super) fn target(&mut self) -> Backend {
    // Losing access is not evidence that a game ended.
    let busy = populated(&self.root).unwrap_or(true);
    self.choose(busy, Instant::now())
  }

  fn choose(&mut self, busy: bool, now: Instant) -> Backend {
    if busy {
      self.release_at = Some(now + QUIET);
    }
    match self.release_at {
      Some(deadline) if now < deadline => self.fallback,
      _ => self.preferred,
    }
  }

  /// The listener stays open even while scoped connection threads drain. A rendezvous
  /// channel keeps the backlog in the kernel and wakes the policy on idle servers too.
  pub(super) fn run(
    mut self,
    listener: TcpListener,
    mut server: Server,
    unload: Option<Duration>,
  ) -> Result<()> {
    let (tx, rx) = mpsc::sync_channel(0);
    std::thread::Builder::new().name("accept".into()).spawn(move || {
      for stream in listener.incoming() {
        if tx.send(stream).is_err() {
          break;
        }
      }
    })?;
    let mut pending = None;
    let mut disconnected = false;
    loop {
      server.serve_connections(unload, || {
        loop {
          if self.target() != server.backend {
            return None;
          }
          if let Some(stream) = pending.take() {
            return Some(stream);
          }
          match rx.recv_timeout(Duration::from_secs(1)) {
            Ok(stream) => pending = Some(stream),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
              disconnected = true;
              return None;
            }
          }
        }
      });
      anyhow::ensure!(!disconnected, "listener stopped");
      // A reconnect while a long upload was finishing can cancel a return to the dGPU.
      let next = self.target();
      if next != server.backend {
        server.move_to(next)?;
      }
    }
  }
}

fn populated(root: &Path) -> io::Result<bool> {
  let entries = match fs::read_dir(root) {
    Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
    other => other?,
  };
  for entry in entries {
    let entry = entry?;
    if !entry.file_type()?.is_dir() {
      continue;
    }
    match fs::read_to_string(entry.path().join("cgroup.events")) {
      Ok(s) if s.lines().any(|line| line == "populated 1") => return Ok(true),
      Ok(_) => {}
      Err(e) if e.kind() == io::ErrorKind::NotFound => {}
      Err(e) => return Err(e),
    }
  }
  Ok(false)
}

impl Server {
  /// No clients can acquire an old slot once the previous scope has joined.
  fn move_to(&mut self, on: Backend) -> Result<()> {
    eprintln!("switching GPU from {}", self.device);
    for g in &mut self.models {
      g.slot.clear();
    }
    self.extra = std::sync::Mutex::new(super::Extra { last: None, used: Vec::new() });
    self.speakers.clear();
    self.detector.clear();
    self.clusterer.clear();
    self.translator.clear();
    self.separator.clear();
    self.aligner.clear();
    self.backend = on;
    for i in 0..self.models.len() {
      let model = self.given(i).map_err(|e| anyhow::anyhow!(e.message))?;
      if i == 0 {
        self.device = model.model.device().clone();
      }
    }
    eprintln!("serving on {}", self.device);
    Ok(())
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn session_reserves_immediately_and_reconnect_restarts_grace() {
    let mut policy = Reservation {
      root: PathBuf::new(),
      preferred: Backend::GpuAt(1),
      fallback: Backend::GpuAt(0),
      release_at: None,
    };
    let start = Instant::now();
    let at = |s| start + Duration::from_secs(s);
    assert_eq!(policy.choose(false, start), Backend::GpuAt(1));
    assert_eq!(policy.choose(true, start), Backend::GpuAt(0));
    assert_eq!(policy.choose(false, at(59)), Backend::GpuAt(0));
    assert_eq!(policy.choose(true, at(59)), Backend::GpuAt(0));
    assert_eq!(policy.choose(false, at(118)), Backend::GpuAt(0));
    assert_eq!(policy.choose(false, at(119)), Backend::GpuAt(1));
  }

  #[test]
  fn only_populated_children_reserve() {
    let root = std::env::temp_dir().join(format!("wavo-reservation-{}", std::process::id()));
    let child = root.join("session");
    fs::create_dir_all(&child).unwrap();
    fs::write(root.join("cgroup.events"), "populated 1\n").unwrap();
    assert!(!populated(&root).unwrap());
    fs::write(child.join("cgroup.events"), "populated 1\nfrozen 0\n").unwrap();
    assert!(populated(&root).unwrap());
    fs::write(child.join("cgroup.events"), "populated 0\nfrozen 0\n").unwrap();
    assert!(!populated(&root).unwrap());
    fs::remove_dir_all(&root).unwrap();
    assert!(!populated(&root).unwrap());
  }
}
