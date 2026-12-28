// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! A host may reserve its discrete GPU while a child of a configured cgroup is populated.
//! Hosts can exclude launcher executables without excluding the games they start.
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
  ignored: Vec<PathBuf>,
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
    let ignored = std::env::var_os("WAVO_GPU_RESERVATION_IGNORE")
      .map(|names| std::env::split_paths(&names).filter(|p| !p.as_os_str().is_empty()).collect())
      .unwrap_or_default();
    Ok(Some(Self { root: root.into(), ignored, preferred, fallback, release_at: None }))
  }

  pub(super) fn target(&mut self) -> Backend {
    // Losing access is not evidence that a game ended.
    let busy = reserved(&self.root, &self.ignored).unwrap_or(true);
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

fn reserved(root: &Path, ignored: &[PathBuf]) -> io::Result<bool> {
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
      Ok(s) if s.lines().any(|line| line == "populated 1") => {
        if ignored.is_empty() || has_workload(&entry.path(), ignored)? {
          return Ok(true);
        }
      }
      Ok(_) => {}
      Err(e) if e.kind() == io::ErrorKind::NotFound => {}
      Err(e) => return Err(e),
    }
  }
  Ok(false)
}

/// Only inspect members of this session. cgroup.procs lists direct members, so an
/// ignored launcher in one scope must not hide a game in a nested scope.
fn has_workload(session: &Path, ignored: &[PathBuf]) -> io::Result<bool> {
  let mut groups = vec![session.to_owned()];
  let mut saw_launcher = false;
  while let Some(group) = groups.pop() {
    for pid in fs::read_to_string(group.join("cgroup.procs"))?.lines() {
      let pid = pid.parse::<u32>().map_err(io::Error::other)?;
      let exe = match fs::read_link(format!("/proc/{pid}/exe")) {
        Ok(exe) => exe,
        Err(e) if e.kind() == io::ErrorKind::NotFound => continue, // exited during enumeration
        Err(e) => return Err(e),
      };
      if !ignored.iter().any(|name| Some(name.as_os_str()) == exe.file_name()) {
        return Ok(true);
      }
      saw_launcher = true;
    }
    for entry in fs::read_dir(group)? {
      let entry = entry?;
      if entry.file_type()?.is_dir() {
        groups.push(entry.path());
      }
    }
  }
  // A populated session with no visible members is not known to be idle.
  Ok(!saw_launcher)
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
      ignored: Vec::new(),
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
    assert!(!reserved(&root, &[]).unwrap());
    fs::write(child.join("cgroup.events"), "populated 1\nfrozen 0\n").unwrap();
    assert!(reserved(&root, &[]).unwrap());
    fs::write(child.join("cgroup.events"), "populated 0\nfrozen 0\n").unwrap();
    assert!(!reserved(&root, &[]).unwrap());
    fs::remove_dir_all(&root).unwrap();
    assert!(!reserved(&root, &[]).unwrap());
  }

  #[cfg(target_os = "linux")]
  #[test]
  fn launcher_exemption_is_exact_and_scoped_to_individual_processes() {
    let pid = std::process::id();
    let root = std::env::temp_dir().join(format!("wavo-launcher-{pid}"));
    let session = root.join("session");
    let nested = session.join("game.scope");
    fs::create_dir_all(&nested).unwrap();
    fs::write(session.join("cgroup.events"), "populated 1\n").unwrap();
    fs::write(session.join("cgroup.procs"), format!("{pid}\n")).unwrap();
    fs::write(nested.join("cgroup.procs"), "").unwrap();
    let exe = std::env::current_exe().unwrap();
    let ignored = [PathBuf::from(exe.file_name().unwrap())];
    assert!(!reserved(&root, &ignored).unwrap());
    assert!(reserved(&root, &["wavo".into()]).unwrap());
    fs::write(session.join("cgroup.procs"), "").unwrap();
    assert!(reserved(&root, &ignored).unwrap());
    fs::write(nested.join("cgroup.procs"), format!("{pid}\n")).unwrap();
    assert!(!reserved(&root, &ignored).unwrap());
    assert!(reserved(&root, &["launcher".into()]).unwrap());
    fs::remove_file(nested.join("cgroup.procs")).unwrap();
    assert!(reserved(&root, &ignored).is_err());
    fs::remove_dir_all(&root).unwrap();
  }
}
