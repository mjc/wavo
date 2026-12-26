// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Entry points for the CPU-only shader checks.

mod noop;
mod unit;
mod validate;

pub(crate) use noop::{
  kernel_op_tiers_and_slots_on_noop, noop_tier_plans_construct_cleanly, shader_error_locations,
};
pub(crate) use unit::{
  kernel_frag_dedup_packed_and_interface, metal_sources_share_helpers_without_duplicates,
};
pub(crate) use validate::{
  assembled_shaders_validate_and_translate_all_backends, dump_kernel_stats,
  gemm_and_gemm_fast_bodies_share_no_duplicate_helpers, naga_reflection_matches_interfaces,
  portable_sources_contain_no_subgroup_ops_or_tanh,
  reductions_barrier_before_reusing_workgroup_memory, spirv_stats_within_bounds, wgsl_sections,
};
