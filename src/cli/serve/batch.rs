// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, mpsc};

use wavo::hub::ModelInfo;

use super::options::{ResponseFormat, Speakers, Window};
use super::reply::{Report, reply};
use super::slots::Loaded;
use super::transcribe::transcribe_error;
use super::{Reply, TEXT};
use crate::audio;
use crate::http::{Fail, Res, fail};

/// The most short requests one batch runs.
pub(super) const SHORT_BATCH: usize = 4;
/// The longest audio, in samples at 16 kHz, that batches: longer clips hold the lane too long.
pub(super) const SHORT_MAX: usize = 30 * 16_000;
/// How far apart, in samples at 16 kHz, two requests' lengths may be to batch: 2 s.
pub(super) const SHORT_SPREAD: usize = 2 * 16_000;

/// A request's work in a [`ShortBatcher`]: it runs in the batch numbered by its argument.
type Task = Box<dyn FnOnce(usize) -> Res<Reply> + Send>;

/// Options that must match for two queued short clips to run in one GPU batch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BatchKey {
  pub(super) language: Option<String>,
  pub(super) hotwords: Vec<String>,
}

/// A single-window clip eligible for multi-input GPU batching (`_transcribe_batch`).
pub(super) struct ClipJob {
  pub(super) model: Arc<Loaded>,
  pub(super) pcm: Vec<f32>,
  pub(super) options: wavo::Options,
  pub(super) format: ResponseFormat,
  pub(super) diarize: bool,
  pub(super) channel_selection: Option<audio::ChannelSelection>,
}

/// Work queued inside a [`ShortBatcher`]: a generic request closure, or a batchable short clip.
pub(super) enum JobWork {
  Task(Task),
  Clip(Box<ClipJob>),
}

/// A request waiting in a [`ShortBatcher`]'s lane.
pub(super) struct ShortJob {
  /// The model it runs, which batching groups by: its whole identity, not just its name.
  /// `None` marks an exclusive non-catalog task (such as forced alignment) that never batches.
  pub(super) model: Option<&'static ModelInfo>,
  /// Compatibility key for multi-input GPU batching (`None` for single-request tasks).
  pub(super) key: Option<BatchKey>,
  /// Its audio length in samples, which batching groups by.
  pub(super) samples: usize,
  pub(super) work: JobWork,
  /// Where its reply goes.
  pub(super) done: mpsc::SyncSender<Res<Reply>>,
}

/// The lane of a [`ShortBatcher`].
#[derive(Default)]
pub(super) struct Lane {
  /// Whether a request or the worker holds the lane.
  pub(super) running: bool,
  /// The requests waiting, oldest first.
  pub(super) queue: VecDeque<ShortJob>,
}

/// Opt-in short-clip batching (`WAVO_BATCH_SHORT`): groups queued requests of the same model,
/// similar length, and compatible options. A request that finds the lane free runs at once, so a
/// lone clip never waits for a partner; queued requests are grouped by a worker thread, never on
/// the thread whose reply is already due. Compatible short MOSS clips run together in one GPU wave
/// via `_transcribe_batch`; other models still run one at a time on the lane thread.
pub(super) struct ShortBatcher {
  pub(super) enabled: bool,
  pub(super) lane: Mutex<Lane>,
  /// The number of batches run, given to each request's task.
  batches: AtomicUsize,
}

impl ShortBatcher {
  pub(super) fn new(enabled: bool) -> Self {
    Self { enabled, lane: Mutex::new(Lane::default()), batches: AtomicUsize::new(0) }
  }

  /// Runs `task` at once when the lane is free, else queues it and waits for the batch that
  /// takes it. Off, or for audio past `SHORT_MAX`, it runs on the caller's thread, as before.
  pub(super) fn run(
    self: &Arc<Self>,
    model: &'static ModelInfo,
    samples: usize,
    task: impl FnOnce(usize) -> Res<Reply> + Send + 'static,
  ) -> Res<Reply> {
    if !self.enabled || samples > SHORT_MAX {
      let id = self.batches.fetch_add(1, Ordering::Relaxed);
      return call(task, id);
    }
    self.enqueue_or_run(Some(model), None, samples, JobWork::Task(Box::new(task)))
  }

  /// Runs `task` on the lane as [`Self::run`] does, returning its value after the lane is
  /// released so CPU-only post-processing can execute outside the lane.
  pub(super) fn run_value<T: Send + 'static>(
    self: &Arc<Self>,
    model: &'static ModelInfo,
    samples: usize,
    task: impl FnOnce(usize) -> Res<T> + Send + 'static,
  ) -> Res<T> {
    let out = Arc::new(Mutex::new(None));
    let slot = Arc::clone(&out);
    let _ = self.run(model, samples, move |id| {
      let res = task(id);
      *slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(res);
      Ok(Reply { content_type: TEXT, body: String::new(), note: String::new() })
    })?;
    out
      .lock()
      .unwrap_or_else(PoisonError::into_inner)
      .take()
      .unwrap_or_else(|| Err(fail(500, "wavo panicked")))
  }

  /// Runs a non-catalog task alone on the lane when batching is enabled (never grouped with
  /// speech clips), or directly on the caller's thread when batching is disabled.
  pub(super) fn run_exclusive_value<T: Send + 'static>(
    self: &Arc<Self>,
    samples: usize,
    task: impl FnOnce() -> Res<T> + Send + 'static,
  ) -> Res<T> {
    let out = Arc::new(Mutex::new(None));
    let slot = Arc::clone(&out);
    let work = JobWork::Task(Box::new(move |_| {
      let res = task();
      *slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(res);
      Ok(Reply { content_type: TEXT, body: String::new(), note: String::new() })
    }));
    let _ = if !self.enabled {
      match work {
        JobWork::Task(t) => call(t, self.batches.fetch_add(1, Ordering::Relaxed)),
        JobWork::Clip(_) => unreachable!("exclusive task is always JobWork::Task"),
      }
    } else {
      self.enqueue_or_run(None, None, samples, work)
    }?;
    out
      .lock()
      .unwrap_or_else(PoisonError::into_inner)
      .take()
      .unwrap_or_else(|| Err(fail(500, "wavo panicked")))
  }

  /// Runs a batchable single-window clip immediately when the lane is free, else queues it so
  /// compatible clips run together in one `_transcribe_batch` call.
  pub(super) fn run_clip(self: &Arc<Self>, clip: ClipJob) -> Res<Reply> {
    let samples = clip.pcm.len();
    if !self.enabled || samples > SHORT_MAX {
      let _id = self.batches.fetch_add(1, Ordering::Relaxed);
      return run_single_clip(clip);
    }
    let model = clip.model.info;
    let key = Some(BatchKey {
      language: clip.options.language.clone(),
      hotwords: clip.options.hotwords.clone(),
    });
    self.enqueue_or_run(Some(model), key, samples, JobWork::Clip(Box::new(clip)))
  }

  fn enqueue_or_run(
    self: &Arc<Self>,
    model: Option<&'static ModelInfo>,
    key: Option<BatchKey>,
    samples: usize,
    work: JobWork,
  ) -> Res<Reply> {
    let mut lane = self.lane.lock().unwrap_or_else(PoisonError::into_inner);
    if !lane.running && lane.queue.is_empty() {
      lane.running = true;
      drop(lane);
      let id = self.batches.fetch_add(1, Ordering::Relaxed);
      let reply = match work {
        JobWork::Task(task) => call(task, id),
        JobWork::Clip(clip) => run_single_clip(*clip),
      };
      self.finish(); // hands the queue to the worker, never runs it here
      return reply;
    }

    let (done, reply) = mpsc::sync_channel(1);
    lane.queue.push_back(ShortJob { model, key, samples, work, done });
    drop(lane);
    reply.recv().unwrap_or_else(|_| Err(fail(500, "the batch running it is gone")))
  }

  /// Frees the lane and starts the worker for the requests that queued behind it.
  fn finish(self: &Arc<Self>) {
    let mut lane = self.lane.lock().unwrap_or_else(PoisonError::into_inner);
    if lane.queue.is_empty() {
      lane.running = false;
      return;
    }
    drop(lane);
    let batcher = Arc::clone(self);
    let thread = std::thread::Builder::new().name("wavo-batch".into());
    if let Err(e) = thread.spawn(move || batcher.work()) {
      let msg = format!("starting the batch worker: {e}");
      self.fail_queued(503, &msg);
    }
  }

  /// Releases the lane and wakes every queued request with an error.
  fn fail_queued(&self, status: u16, msg: &str) {
    let mut lane = self.lane.lock().unwrap_or_else(PoisonError::into_inner);
    let pending = std::mem::take(&mut lane.queue);
    lane.running = false;
    drop(lane);
    for job in pending {
      let _ = job.done.send(Err(fail(status, msg.to_string())));
    }
  }

  /// Runs the queued requests, one batch at a time, until none are left.
  pub(super) fn work(self: Arc<Self>) {
    let mut guard = WorkerGuard { batcher: &self, active: true };
    loop {
      let batch = {
        let mut lane = self.lane.lock().unwrap_or_else(PoisonError::into_inner);
        let batch = take_batch(&mut lane.queue);
        if batch.is_empty() {
          lane.running = false;
          guard.active = false;
          return;
        }
        lane.running = true;
        batch
      };
      let id = self.batches.fetch_add(1, Ordering::Relaxed);
      if batch.iter().all(|job| matches!(job.work, JobWork::Clip(_))) {
        let clips = batch
          .into_iter()
          .map(|job| match job.work {
            JobWork::Clip(clip) => (*clip, job.done),
            JobWork::Task(_) => unreachable!("checked all clips"),
          })
          .collect();
        run_group(clips, run_single_clip, run_batch_clips);
      } else {
        for ShortJob { work, done, .. } in batch {
          let reply = match work {
            JobWork::Task(task) => call(task, id),
            JobWork::Clip(clip) => run_single_clip(*clip),
          };
          let _ = done.send(reply); // the request may be gone
        }
      }
    }
  }
}

/// Releases the lane and fails queued callers if the batch worker unwinds unexpectedly.
pub(super) struct WorkerGuard<'a> {
  pub(super) batcher: &'a ShortBatcher,
  pub(super) active: bool,
}

impl Drop for WorkerGuard<'_> {
  fn drop(&mut self) {
    if self.active {
      self.batcher.fail_queued(500, "the batch worker panicked");
    }
  }
}

/// Dispatches a homogeneous group: one item uses `run_single`, two or more call `run_batch` once
/// and deliver each reply to its sender.
pub(super) fn run_group<T>(
  mut group: Vec<(T, mpsc::SyncSender<Res<Reply>>)>,
  run_single: impl FnOnce(T) -> Res<Reply>,
  run_batch: impl FnOnce(&[T]) -> Vec<Res<Reply>>,
) {
  if group.len() == 1 {
    let (item, done) = group.pop().expect("len is 1");
    let _ = done.send(run_single(item));
    return;
  }
  let (items, senders): (Vec<T>, Vec<_>) = group.into_iter().unzip();
  let replies = run_batch(&items);
  for (done, reply) in senders.into_iter().zip(replies) {
    let _ = done.send(reply); // the request may be gone
  }
}

fn run_single_clip(clip: ClipJob) -> Res<Reply> {
  run_single_clip_ref(&clip)
}

fn run_single_clip_ref(clip: &ClipJob) -> Res<Reply> {
  let speakers = if clip.diarize { Speakers::Native { cluster: None } } else { Speakers::None };
  catch_unwind(AssertUnwindSafe(|| {
    reply(
      &clip.model,
      &clip.pcm,
      &clip.options,
      Window::Auto,
      clip.format,
      &speakers,
      clip.channel_selection.as_ref(),
    )
  }))
  .unwrap_or_else(|panic| {
    super::restart_after_device_loss(&*panic);
    Err(fail(500, "wavo panicked"))
  })
}

/// Runs a batch of compatible clips in one `_transcribe_batch` call. Silent clips and per-clip
/// preparation errors stay isolated in the returned `Vec<Result<Transcript>>`; each reply
/// formatter is guarded against panics independently.
fn run_batch_clips(batch: &[ClipJob]) -> Vec<Res<Reply>> {
  let Some(first) = batch.first() else { return Vec::new() };
  let clips: Vec<&[f32]> = batch.iter().map(|c| c.pcm.as_slice()).collect();
  let transcripts =
    catch_unwind(AssertUnwindSafe(|| first.model.model._transcribe_batch(&clips, &first.options)));
  match transcripts {
    Ok(Ok(list)) if list.len() == batch.len() => batch
      .iter()
      .zip(list)
      .map(|(job, res)| {
        let t = res.map_err(transcribe_error)?;
        catch_unwind(AssertUnwindSafe(|| {
          Report {
            diarize: job.diarize,
            channel_selection: job.channel_selection.as_ref(),
            ..Report::new(&job.model, t, &[0], (job.pcm.len() / 16) as u32, &job.options)
          }
          .render(job.format)
        }))
        .map_err(|panic| {
          super::restart_after_device_loss(&*panic);
          fail(500, "wavo panicked")
        })
      })
      .collect(),
    Ok(Ok(list)) => {
      let msg = format!("batch returned {} transcripts for {} clips", list.len(), batch.len());
      (0..batch.len()).map(|_| Err(fail(500, msg.clone()))).collect()
    }
    Ok(Err(e)) => {
      let err = transcribe_error(e);
      if err.status == 400 {
        batch.iter().map(run_single_clip_ref).collect()
      } else {
        (0..batch.len())
          .map(|_| Err(Fail { status: err.status, message: err.message.clone() }))
          .collect()
      }
    }
    Err(panic) => {
      super::restart_after_device_loss(&*panic);
      (0..batch.len()).map(|_| Err(fail(500, "wavo panicked"))).collect()
    }
  }
}

/// Runs a request's `task` for batch `id`, turning a panic into a 500 as the connection does.
fn call(task: impl FnOnce(usize) -> Res<Reply>, id: usize) -> Res<Reply> {
  catch_unwind(AssertUnwindSafe(|| task(id))).unwrap_or_else(|panic| {
    super::restart_after_device_loss(&*panic);
    Err(fail(500, "wavo panicked"))
  })
}

/// Whether `WAVO_BATCH_SHORT`'s value turns batching on: only `1`, `true` or `yes`, any case.
pub(super) fn batch_short(value: Option<&str>) -> bool {
  let Some(value) = value else { return false };
  matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")
}

/// Takes the oldest queued request and the ones after it of the same model and a similar length,
/// up to `SHORT_BATCH`; long audio runs alone.
pub(super) fn take_batch(queue: &mut VecDeque<ShortJob>) -> Vec<ShortJob> {
  let Some(first) = queue.pop_front() else { return Vec::new() };
  let mut batch = vec![first];
  if batch[0].model.is_none() || batch[0].samples > SHORT_MAX {
    return batch;
  }
  let model = batch[0].model;
  let (mut min_samples, mut max_samples) = (batch[0].samples, batch[0].samples);
  let mut i = 0;
  while i < queue.len() && batch.len() < SHORT_BATCH {
    let job = &queue[i];
    let next_min = min_samples.min(job.samples);
    let next_max = max_samples.max(job.samples);
    let fits = job.model == model
      && job.key == batch[0].key
      && job.samples <= SHORT_MAX
      && next_max - next_min <= SHORT_SPREAD;
    if fits {
      min_samples = next_min;
      max_samples = next_max;
      batch.push(queue.remove(i).expect("i is in the queue"));
    } else {
      i += 1;
    }
  }
  batch
}
