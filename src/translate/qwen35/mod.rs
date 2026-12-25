// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Qwen3.5 hybrid decoder (`Index-Translate-2B` et al.): interleaved Gated DeltaNet recurrent
//! layers and gated full-attention layers with partial NeoX RoPE (`head_dim = 256`,
//! `rope_dim = 64`), skipping trailing MTP (`nextn_predict_layers`) blocks.

mod batch;
mod config;
mod cpu;
mod gpu;

pub(crate) use config::{Config, qwen35_pieces};
pub(crate) use cpu::CpuModel;
#[cfg(test)]
use cpu::{
  cpu_conv_silu, cpu_gdn_prep, cpu_gdn_recur, cpu_head_norm_partial_rope, cpu_norm_gated, sigmoid,
};
pub(crate) use gpu::GpuModel;
#[cfg(test)]
use gpu::{batch_lanes, cap_lanes_for_binding, decode_ahead};
#[cfg(test)]
use half::f16;

#[cfg(test)]
use super::lanes;
#[cfg(test)]
use crate::cpu::ops::softmax_row;
#[cfg(test)]
use crate::cpu::{f16_to_f32, f32_to_f16};
#[cfg(test)]
use crate::gpu::{Buffer, Gpu, attend_len};
#[cfg(test)]
use crate::lanes::{ActiveLane, LaneMask};

#[cfg(test)]
#[path = "../qwen35_tests.rs"]
mod tests;
