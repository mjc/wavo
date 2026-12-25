// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Gemma 4 text decoder for translation models (`gemma4` GGUF): alternating sliding-window and
//! full attention (with proportional RoPE on the full layers), shared K/V for the last layers,
//! per-layer input embeddings (PLE), GeGLU feed-forward blocks and a softcapped LM head.

mod batch;
mod config;
mod cpu;
mod gpu;
mod prompt;

/// The GGUF architecture name this module reads.
pub(crate) const ARCH: &str = "gemma4";

#[cfg(test)]
use batch::{KvCopySpec, LaneRun, copy_kv_prefix, schedule_fill};
pub(crate) use config::Config;
#[cfg(test)]
use config::MAX_HEAD;
pub(crate) use cpu::CpuModel;
#[cfg(test)]
use cpu::{KvCache, LayerKv};
pub(crate) use gpu::{GpuBuffers, GpuCache, GpuModel};
pub(crate) use prompt::{Tokenizer, format_prompt};
#[cfg(test)]
use prompt::{decode_piece, softcap, system_prompt, user_prompt};

#[cfg(test)]
use super::FormattedPrompt;
#[cfg(test)]
use super::pretok::DecodePiece;
#[cfg(test)]
use crate::gpu::{Gpu, Groups};
#[cfg(test)]
use crate::lanes::LaneScheduler;

#[cfg(test)]
mod tests;
