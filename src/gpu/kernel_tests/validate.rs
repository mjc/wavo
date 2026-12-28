// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Naga validation, translation, reflection and resource limits.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use naga::back::{hlsl, msl, pipeline_constants, spv};
use naga::valid::{Capabilities as Caps, ModuleInfo, ValidationFlags, Validator};

fn top_level_fns(src: &str) -> Vec<&str> {
  let mut names = Vec::new();
  for line in src.lines() {
    let line = line.trim_start();
    if let Some(rest) = line.strip_prefix("fn ")
      && let Some(end) = rest.find('(')
    {
      names.push(rest[..end].trim());
    }
  }
  names
}

fn assert_naga_valid(
  def: &crate::gpu::kernel::Def,
  src: &str,
  caps: Caps,
) -> (naga::Module, ModuleInfo) {
  let label = def.name;
  let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| {
    panic!(
      "naga parse failed:\n{}",
      def.diagnostic(e.location(src).map(Into::into), e.emit_to_string(src))
    )
  });
  let mut validator = Validator::new(ValidationFlags::all(), caps);
  let info = validator.validate(&module).unwrap_or_else(|e| {
    panic!(
      "naga validation failed:\n{}",
      def.diagnostic(e.location(src).map(Into::into), e.emit_to_string(src))
    )
  });
  let gctx = module.to_ctx();
  for (_, g) in module.global_variables.iter() {
    if g.space == naga::AddressSpace::Immediate {
      let bytes = module.types[g.ty].inner.size(gctx);
      assert!(bytes <= 32, "{label}: immediate struct is {bytes} B (> max_immediate_size 32 B)");
    }
  }
  (module, info)
}

fn workgroup_bytes(module: &naga::Module) -> u32 {
  let gctx = module.to_ctx();
  module
    .global_variables
    .iter()
    .filter(|(_, g)| g.space == naga::AddressSpace::WorkGroup)
    .map(|(_, g)| module.types[g.ty].inner.size(gctx))
    .sum()
}

fn hlsl_shader_model(caps: Caps) -> hlsl::ShaderModel {
  if caps.contains(Caps::SHADER_FLOAT16) {
    hlsl::ShaderModel::V6_2
  } else if caps.contains(Caps::SUBGROUP) {
    hlsl::ShaderModel::V6_0
  } else {
    hlsl::ShaderModel::V5_0
  }
}

fn panic_text(payload: &(dyn std::any::Any + Send)) -> &str {
  payload
    .downcast_ref::<String>()
    .map(String::as_str)
    .or_else(|| payload.downcast_ref::<&str>().copied())
    .unwrap_or("<non-string panic>")
}

fn unchecked_bounds() -> naga::proc::BoundsCheckPolicies {
  use naga::proc::BoundsCheckPolicy::Unchecked;
  naga::proc::BoundsCheckPolicies {
    index: Unchecked,
    buffer: Unchecked,
    image_load: Unchecked,
    binding_array: Unchecked,
  }
}

fn build_binding_maps(
  module: &naga::Module,
) -> (spv::BindingMap, msl::BindingMap, hlsl::BindingMap, bool) {
  let mut spv_map = spv::BindingMap::default();
  let mut msl_map = msl::BindingMap::default();
  let mut hlsl_map = hlsl::BindingMap::default();
  let mut has_immediates = false;
  for (_, g) in module.global_variables.iter() {
    match g.space {
      naga::AddressSpace::Immediate => has_immediates = true,
      naga::AddressSpace::Storage { access } => {
        if let Some(rb) = g.binding {
          spv_map.insert(
            rb,
            spv::BindingInfo {
              descriptor_set: rb.group,
              binding: rb.binding,
              binding_array_size: None,
            },
          );
          msl_map.insert(
            rb,
            msl::BindTarget {
              buffer: Some(rb.binding as u8),
              mutable: access.contains(naga::StorageAccess::STORE),
              ..msl::BindTarget::default()
            },
          );
          hlsl_map.insert(
            rb,
            hlsl::BindTarget {
              space: rb.group as u8,
              register: rb.binding,
              binding_array_size: None,
              dynamic_storage_buffer_offsets_index: None,
              restrict_indexing: false,
            },
          );
        }
      }
      _ => {}
    }
  }
  (spv_map, msl_map, hlsl_map, has_immediates)
}

fn prod_spv_options(binding_map: spv::BindingMap) -> spv::Options<'static> {
  spv::Options {
    lang_version: (1, 3),
    fake_missing_bindings: false,
    binding_map,
    bounds_check_policies: unchecked_bounds(),
    zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
    force_loop_bounding: false,
    ..spv::Options::default()
  }
}

fn count_spv_functions(label: &str, words: &[u32]) -> usize {
  let mut idx = 5usize; // skip 5-word SPIR-V header
  let mut fns = 0usize;
  while idx < words.len() {
    let hdr = words[idx];
    let op = hdr & 0xffff;
    let wc = (hdr >> 16) as usize;
    assert!(wc >= 1 && idx + wc <= words.len(), "{label}: malformed SPIR-V word stream");
    if op == 54 {
      fns += 1;
    }
    idx += wc;
  }
  fns
}

fn check_entry_point_names<E: std::fmt::Display>(
  backend: &str,
  label: &str,
  module: &naga::Module,
  entry_point_names: &[Result<String, E>],
  errors: &mut Vec<String>,
) {
  if entry_point_names.is_empty() || entry_point_names.len() != module.entry_points.len() {
    errors.push(format!(
      "{label}: {backend} entry point count mismatch: got={}, expected={}",
      entry_point_names.len(),
      module.entry_points.len()
    ));
    return;
  }
  for (idx, res) in entry_point_names.iter().enumerate() {
    let ep_name = &module.entry_points[idx].name;
    match res {
      Ok(name) if !name.is_empty() => {}
      Ok(_) => errors.push(format!("{label}: {backend} entry point {idx} ({ep_name}) empty name")),
      Err(e) => {
        errors.push(format!("{label}: {backend} entry point {idx} ({ep_name}) failed: {e}"));
      }
    }
  }
}

fn translate_all_backends(
  label: &str,
  module: &naga::Module,
  info: &ModuleInfo,
  caps: Caps,
  overrides: &[(&str, f64)],
  errors: &mut Vec<String>,
) -> (naga::Module, ModuleInfo, Option<(usize, usize)>) {
  let constants: naga::back::PipelineConstants =
    overrides.iter().map(|&(k, v)| (k.to_string(), v)).collect();
  let (module, _) = pipeline_constants::process_overrides(module, info, None, &constants)
    .unwrap_or_else(|e| panic!("{label}: override processing failed: {e}"));
  let mut module = module.into_owned();
  naga::compact::compact(&mut module, naga::compact::KeepUnused::No);
  let info = Validator::new(ValidationFlags::all(), caps)
    .validate(&module)
    .unwrap_or_else(|e| panic!("{label}: post-compact validation failed: {e}"));

  let (spv_map, msl_map, hlsl_map, has_immediates) = build_binding_maps(&module);
  let spv_opts = prod_spv_options(spv_map);
  let spv_stats = if label.starts_with("attention_fast") {
    // `naga` 30.0.2's SPIR-V writer panics on Metal-only `attention_fast`'s `coopStoreT` access
    // chain (`Expression [...] is not cached!`). Keep validating it here so a `naga` upgrade
    // flags when the workaround can be removed, and still run MSL/HLSL below.
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      spv::write_vec(&module, &info, &spv_opts, None)
    }));
    match res {
      Err(payload) => {
        if !panic_text(&*payload).contains("is not cached!") {
          errors.push(format!("{label}: unexpected SPIR-V panic: {}", panic_text(&*payload)));
        }
      }
      Ok(other) => {
        errors.push(format!("{label}: naga SPIR-V bug fixed (got {other:?}); remove exception"));
      }
    }
    None
  } else {
    match spv::write_vec(&module, &info, &spv_opts, None) {
      Ok(words) => Some((words.len(), count_spv_functions(label, &words))),
      Err(e) => {
        errors.push(format!("{label}: SPIR-V translation failed: {e}"));
        None
      }
    }
  };

  let mut per_entry_point_map = msl::EntryPointResourceMap::new();
  for ep in &module.entry_points {
    per_entry_point_map.insert(
      ep.name.clone(),
      msl::EntryPointResources {
        resources: msl_map.clone(),
        immediates_buffer: has_immediates.then_some(30),
        sizes_buffer: Some(29),
      },
    );
  }
  let msl_opts = msl::Options {
    lang_version: (2, 4),
    per_entry_point_map,
    fake_missing_bindings: false,
    bounds_check_policies: unchecked_bounds(),
    zero_initialize_workgroup_memory: false,
    force_loop_bounding: false,
    ..msl::Options::default()
  };
  match msl::write_string(&module, &info, &msl_opts, &msl::PipelineOptions::default()) {
    Ok((_, msl_info)) => {
      check_entry_point_names("MSL", label, &module, &msl_info.entry_point_names, errors);
    }
    Err(e) => errors.push(format!("{label}: MSL translation failed: {e}")),
  }

  let hlsl_opts = hlsl::Options {
    shader_model: hlsl_shader_model(caps),
    binding_map: hlsl_map,
    fake_missing_bindings: false,
    immediates_target: has_immediates.then_some(hlsl::BindTarget {
      space: 0,
      register: 0,
      binding_array_size: None,
      dynamic_storage_buffer_offsets_index: None,
      restrict_indexing: false,
    }),
    zero_initialize_workgroup_memory: false,
    restrict_indexing: false,
    force_loop_bounding: false,
    ..hlsl::Options::default()
  };
  let mut hlsl_out = String::new();
  let hlsl_res = hlsl::Writer::new(&mut hlsl_out, &hlsl_opts, &hlsl::PipelineOptions::default())
    .write(&module, &info, None);
  if caps.contains(Caps::COOPERATIVE_MATRIX) {
    if !matches!(hlsl_res, Err(hlsl::Error::Unimplemented(ref msg)) if msg.contains("CooperativeMatrix"))
    {
      errors
        .push(format!("{label}: expected HLSL CooperativeMatrix unimplemented, got {hlsl_res:?}"));
    }
  } else {
    match hlsl_res {
      Ok(hlsl_info) => {
        check_entry_point_names("HLSL", label, &module, &hlsl_info.entry_point_names, errors);
      }
      Err(e) => errors.push(format!("{label}: HLSL translation failed: {e}")),
    }
  }
  (module, info, spv_stats)
}

fn is_subgroup_builtin(b: &Option<naga::Binding>) -> bool {
  matches!(
    b,
    Some(naga::Binding::BuiltIn(
      naga::BuiltIn::NumSubgroups
        | naga::BuiltIn::SubgroupId
        | naga::BuiltIn::SubgroupSize
        | naga::BuiltIn::SubgroupInvocationId
    ))
  )
}

/// Walks `module`'s IR returning `(uses_any_subgroup_feature, uses_subgroup_barrier)`.
fn ir_subgroup_usage(module: &naga::Module) -> (bool, bool) {
  let mut any = false;
  let mut sg_barrier = false;
  let check_ty_members = |module: &naga::Module, ty: naga::Handle<naga::Type>, any: &mut bool| {
    if let naga::TypeInner::Struct { ref members, .. } = module.types[ty].inner {
      for m in members {
        if is_subgroup_builtin(&m.binding) {
          *any = true;
        }
      }
    }
  };
  let mut scan_fn = |f: &naga::Function| {
    for arg in &f.arguments {
      if is_subgroup_builtin(&arg.binding) {
        any = true;
      }
      check_ty_members(module, arg.ty, &mut any);
    }
    for (_, expr) in f.expressions.iter() {
      if matches!(
        expr,
        naga::Expression::SubgroupBallotResult | naga::Expression::SubgroupOperationResult { .. }
      ) {
        any = true;
      }
    }
    fn scan_block(block: &naga::Block, any: &mut bool, sg_barrier: &mut bool) {
      for stmt in block.iter() {
        match stmt {
          naga::Statement::SubgroupBallot { .. }
          | naga::Statement::SubgroupGather { .. }
          | naga::Statement::SubgroupCollectiveOperation { .. } => *any = true,
          naga::Statement::ControlBarrier(b) | naga::Statement::MemoryBarrier(b) => {
            if b.contains(naga::Barrier::SUB_GROUP) {
              *any = true;
              *sg_barrier = true;
            }
          }
          naga::Statement::Block(b) => scan_block(b, any, sg_barrier),
          naga::Statement::If { accept, reject, .. } => {
            scan_block(accept, any, sg_barrier);
            scan_block(reject, any, sg_barrier);
          }
          naga::Statement::Switch { cases, .. } => {
            for c in cases {
              scan_block(&c.body, any, sg_barrier);
            }
          }
          naga::Statement::Loop { body, continuing, .. } => {
            scan_block(body, any, sg_barrier);
            scan_block(continuing, any, sg_barrier);
          }
          _ => {}
        }
      }
    }
    scan_block(&f.body, &mut any, &mut sg_barrier);
  };
  for (_, f) in module.functions.iter() {
    scan_fn(f);
  }
  for ep in &module.entry_points {
    scan_fn(&ep.function);
  }
  (any, sg_barrier)
}

fn stmt_touches_workgroup_write(
  module: &naga::Module,
  func: &naga::Function,
  expr_h: naga::Handle<naga::Expression>,
) -> bool {
  let mut cur = expr_h;
  loop {
    match func.expressions[cur] {
      naga::Expression::GlobalVariable(g) => {
        return module.global_variables[g].space == naga::AddressSpace::WorkGroup;
      }
      naga::Expression::Access { base, .. } | naga::Expression::AccessIndex { base, .. } => {
        cur = base;
      }
      _ => return false,
    }
  }
}

/// Checks reduction helper functions in `module`: every `Return` after a `WorkGroup` store must
/// have executed a `ControlBarrier(WORK_GROUP)` since the last `WorkGroup` store on that path.
fn ir_check_reduction_barriers(label: &str, module: &naga::Module) {
  const REDUCTION_FNS: &[&str] =
    &["group_sum", "sum64", "max64", "reduce128", "reduce", "max32", "reduce256_pair"];
  fn check_block(
    label: &str,
    fn_name: &str,
    module: &naga::Module,
    func: &naga::Function,
    block: &naga::Block,
    mut dirty: bool,
  ) -> bool {
    for stmt in block.iter() {
      match stmt {
        naga::Statement::Store { pointer, .. } => {
          if stmt_touches_workgroup_write(module, func, *pointer) {
            dirty = true;
          }
        }
        naga::Statement::ControlBarrier(b) if b.contains(naga::Barrier::WORK_GROUP) => {
          dirty = false;
        }
        naga::Statement::Return { .. } => {
          assert!(
            !dirty,
            "{label}: reduction fn `{fn_name}` returns after a workgroup write without workgroupBarrier()"
          );
        }
        naga::Statement::Block(b) => {
          dirty = check_block(label, fn_name, module, func, b, dirty);
        }
        naga::Statement::If { accept, reject, .. } => {
          let d1 = check_block(label, fn_name, module, func, accept, dirty);
          let d2 = check_block(label, fn_name, module, func, reject, dirty);
          dirty = d1 || d2;
        }
        naga::Statement::Loop { body, continuing, .. } => {
          let d1 = check_block(label, fn_name, module, func, body, dirty);
          let d2 = check_block(label, fn_name, module, func, continuing, d1);
          dirty = d2;
        }
        naga::Statement::Switch { cases, .. } => {
          let mut out = false;
          for c in cases {
            out |= check_block(label, fn_name, module, func, &c.body, dirty);
          }
          dirty = out;
        }
        _ => {}
      }
    }
    dirty
  }
  for (_, f) in module.functions.iter() {
    let name = f.name.as_deref().unwrap_or("");
    if REDUCTION_FNS.contains(&name) {
      let _ = check_block(label, name, module, f, &f.body, false);
    }
  }
}

/// Existing portable kernels whose workgroup-uniform early `return` precedes a later
/// `workgroupBarrier()` (directly or via a helper call, validated uniform by Naga
/// `CONTROL_FLOW_UNIFORMITY`). Keep this list exact so no new barrier-after-return hazard enters.
const ALLOWED_UNIFORM_BARRIER_AFTER_RETURN: &[(&str, &str, &str)] = &[];

/// Existing kernels with intentional dynamic indexing into `AddressSpace::Function` arrays
/// (potential register-spill sites tracked explicitly so no new kernel adds one silently).
const ALLOWED_DYNAMIC_FN_ARRAYS: &[(&str, &str, &str)] = &[
  ("attention_fast", "main", "l"),
  ("attention_fast", "main", "m"),
  ("flash_f16_w32", "main", "sv"),
  ("flash_f16_w64", "main", "sv"),
  ("flash_portable", "main", "k"),
  ("q35_conv_silu", "main", "st"),
  ("relative_f16", "main", "k"),
  ("relative_f16", "main", "out"),
  ("relative_f16", "main", "out1"),
  ("relative_portable", "main", "out"),
  ("relative_portable", "main", "out1"),
  ("values", "main", "acc"),
];

fn fn_has_workgroup_barrier(
  module: &naga::Module,
  handle: naga::Handle<naga::Function>,
  cache: &mut BTreeMap<naga::Handle<naga::Function>, bool>,
  visiting: &mut BTreeSet<naga::Handle<naga::Function>>,
) -> bool {
  if let Some(&cached) = cache.get(&handle) {
    return cached;
  }
  if !visiting.insert(handle) {
    return false;
  }
  fn block_has_barrier(
    module: &naga::Module,
    block: &naga::Block,
    cache: &mut BTreeMap<naga::Handle<naga::Function>, bool>,
    visiting: &mut BTreeSet<naga::Handle<naga::Function>>,
  ) -> bool {
    for stmt in block.iter() {
      let hit = match stmt {
        naga::Statement::ControlBarrier(b) => b.contains(naga::Barrier::WORK_GROUP),
        naga::Statement::Call { function, .. } => {
          fn_has_workgroup_barrier(module, *function, cache, visiting)
        }
        naga::Statement::Block(b) => block_has_barrier(module, b, cache, visiting),
        naga::Statement::If { accept, reject, .. } => {
          block_has_barrier(module, accept, cache, visiting)
            || block_has_barrier(module, reject, cache, visiting)
        }
        naga::Statement::Switch { cases, .. } => {
          cases.iter().any(|c| block_has_barrier(module, &c.body, cache, visiting))
        }
        naga::Statement::Loop { body, continuing, .. } => {
          block_has_barrier(module, body, cache, visiting)
            || block_has_barrier(module, continuing, cache, visiting)
        }
        _ => false,
      };
      if hit {
        return true;
      }
    }
    false
  }
  let res = block_has_barrier(module, &module.functions[handle].body, cache, visiting);
  visiting.remove(&handle);
  cache.insert(handle, res);
  res
}

/// Checks portable (SM 5.0 / FXC) kernels for `ControlBarrier(WORK_GROUP)` — direct or via a
/// helper call — appearing after a conditional `Return` in the same function/loop. Distinguishes
/// multiple sites inside one function by ordinal (`barrier#N` or `call:<callee>#N`).
fn ir_check_portable_barriers_after_return(
  kernel: &'static str,
  module: &naga::Module,
  findings: &mut BTreeSet<(&'static str, String, String)>,
) {
  let mut barrier_cache = BTreeMap::new();
  let mut visiting = BTreeSet::new();
  let mut fn_barrier_map = BTreeMap::new();
  for (handle, _) in module.functions.iter() {
    let has = fn_has_workgroup_barrier(module, handle, &mut barrier_cache, &mut visiting);
    fn_barrier_map.insert(handle, has);
  }
  struct Ctx<'a> {
    kernel: &'static str,
    fn_name: &'a str,
    module: &'a naga::Module,
    has_barrier: &'a BTreeMap<naga::Handle<naga::Function>, bool>,
    findings: &'a mut BTreeSet<(&'static str, String, String)>,
  }
  fn check(
    ctx: &mut Ctx<'_>,
    block: &naga::Block,
    mut saw_cond_return: bool,
    site: &mut u32,
  ) -> bool {
    for stmt in block.iter() {
      match stmt {
        naga::Statement::ControlBarrier(b) if b.contains(naga::Barrier::WORK_GROUP) => {
          let idx = *site;
          *site += 1;
          if saw_cond_return {
            ctx.findings.insert((ctx.kernel, ctx.fn_name.to_owned(), format!("barrier#{idx}")));
          }
        }
        naga::Statement::Call { function, .. } => {
          if ctx.has_barrier.get(function).copied().unwrap_or(false) {
            let idx = *site;
            *site += 1;
            if saw_cond_return {
              let callee = ctx.module.functions[*function].name.as_deref().unwrap_or("<anon>");
              ctx.findings.insert((
                ctx.kernel,
                ctx.fn_name.to_owned(),
                format!("call:{callee}#{idx}"),
              ));
            }
          }
        }
        naga::Statement::If { accept, reject, .. } => {
          let r1 = check(ctx, accept, saw_cond_return, site);
          let r2 = check(ctx, reject, saw_cond_return, site);
          saw_cond_return |= r1 || r2;
        }
        naga::Statement::Switch { cases, .. } => {
          let mut any_ret = false;
          for c in cases {
            any_ret |= check(ctx, &c.body, saw_cond_return, site);
          }
          saw_cond_return |= any_ret;
        }
        naga::Statement::Loop { body, continuing, .. } => {
          let loop_site_start = *site;
          let r1 = check(ctx, body, saw_cond_return, site);
          let r2 = check(ctx, continuing, saw_cond_return || r1, site);
          if !saw_cond_return && (r1 || r2) {
            // A conditional return inside a loop can skip barriers on subsequent iterations.
            let mut replay = loop_site_start;
            let _ = check(ctx, body, true, &mut replay);
            let _ = check(ctx, continuing, true, &mut replay);
          }
          saw_cond_return |= r1 || r2;
        }
        naga::Statement::Block(b) => {
          saw_cond_return = check(ctx, b, saw_cond_return, site);
        }
        naga::Statement::Return { .. } => saw_cond_return = true,
        _ => {}
      }
    }
    saw_cond_return
  }
  for (_, f) in module.functions.iter() {
    let mut ctx = Ctx {
      kernel,
      fn_name: f.name.as_deref().unwrap_or("<anon>"),
      module,
      has_barrier: &fn_barrier_map,
      findings,
    };
    let mut site = 0u32;
    let _ = check(&mut ctx, &f.body, false, &mut site);
  }
  for ep in &module.entry_points {
    let mut ctx = Ctx { kernel, fn_name: &ep.name, module, has_barrier: &fn_barrier_map, findings };
    let mut site = 0u32;
    let _ = check(&mut ctx, &ep.function.body, false, &mut site);
  }
}

/// Returns `(fn_name, local_var_name)` for any dynamic index (`Expression::Access`) into a
/// `LocalVariable` (`AddressSpace::Function`) array.
fn ir_dynamic_function_array_indices(module: &naga::Module) -> Vec<(String, String)> {
  fn is_const_index(func: &naga::Function, idx: naga::Handle<naga::Expression>) -> bool {
    matches!(func.expressions[idx], naga::Expression::Literal(_) | naga::Expression::Constant(_))
  }
  fn root_local_array(
    module: &naga::Module,
    func: &naga::Function,
    mut expr: naga::Handle<naga::Expression>,
  ) -> Option<String> {
    loop {
      match func.expressions[expr] {
        naga::Expression::LocalVariable(lv) => {
          let var = &func.local_variables[lv];
          if matches!(module.types[var.ty].inner, naga::TypeInner::Array { .. }) {
            return Some(var.name.clone().unwrap_or_else(|| "<unnamed>".into()));
          }
          return None;
        }
        naga::Expression::Access { base, .. } | naga::Expression::AccessIndex { base, .. } => {
          expr = base;
        }
        _ => return None,
      }
    }
  }
  let mut found = BTreeSet::new();
  let mut scan = |f: &naga::Function| {
    let fname = f.name.clone().unwrap_or_else(|| "<entry>".into());
    for (_, expr) in f.expressions.iter() {
      if let naga::Expression::Access { base, index } = *expr
        && !is_const_index(f, index)
        && let Some(var_name) = root_local_array(module, f, base)
      {
        found.insert((fname.clone(), var_name));
      }
    }
  };
  for (_, f) in module.functions.iter() {
    scan(f);
  }
  for ep in &module.entry_points {
    scan(&ep.function);
  }
  found.into_iter().collect()
}

struct KernelVariantStat {
  label: String,
  caps: String,
  wg: u32,
  lds: u32,
  spv: Option<(usize, usize)>,
}

struct ValidationSuite {
  translate_errors: Vec<String>,
  subgroup_errors: Vec<String>,
  lds_errors: Vec<String>,
  barrier_hazards: Vec<(&'static str, String, String)>,
  dyn_fn_arrays: Vec<(&'static str, String, String)>,
  reflection_issues: Vec<String>,
  variant_stats: Vec<KernelVariantStat>,
}

fn check_elem_min_bytes(
  label: &str,
  slot: u32,
  var_name: &str,
  declared: &crate::gpu::kernel::Binding,
  actual_bytes: u64,
  issues: &mut Vec<String>,
) {
  match crate::gpu::kernel::elem_bytes(declared.elem) {
    Some(min_bytes) if min_bytes < actual_bytes => issues.push(format!(
      "{label}: @binding({slot}) `{var_name}` min_binding_size={min_bytes} B < WGSL elem size {actual_bytes} B"
    )),
    Some(_) => {}
    None => issues.push(format!(
      "{label}: @binding({slot}) `{}` has unknown elem_bytes for `{}`",
      declared.name, declared.elem
    )),
  }
}

fn check_min_binding_sizes(
  label: &str,
  def: &crate::gpu::kernel::Def,
  module: &naga::Module,
  info: &ModuleInfo,
  issues: &mut Vec<String>,
) {
  let Some(ep_info) = (!module.entry_points.is_empty()).then(|| info.get_entry_point(0)) else {
    return;
  };
  let gctx = module.to_ctx();
  for (handle, g) in module.global_variables.iter() {
    let naga::AddressSpace::Storage { .. } = g.space else { continue };
    if ep_info[handle].is_empty() {
      continue;
    }
    let Some(rb) = g.binding else { continue };
    let Some(declared) = def.binds.get(rb.binding as usize) else { continue };
    let actual_bytes = match module.types[g.ty].inner {
      naga::TypeInner::Array { base, .. } => u64::from(module.types[base].inner.size(gctx)),
      ref other => u64::from(other.size(gctx)),
    };
    check_elem_min_bytes(
      label,
      rb.binding,
      g.name.as_deref().unwrap_or("?"),
      declared,
      actual_bytes,
      issues,
    );
  }
}

fn reflect_def_interface(
  def: &crate::gpu::kernel::Def,
  module: &naga::Module,
  info: &ModuleInfo,
  issues: &mut Vec<String>,
) {
  let ep_info = info.get_entry_point(0);
  let gctx = module.to_ctx();

  // 1. Storage bindings: group 0, indices 0..def.binds.len(), access, exact live-view type,
  //    min_binding_size >= WGSL element byte size, and live usage.
  let mut storage: BTreeMap<u32, Vec<_>> = BTreeMap::new();
  let mut imm = None;
  for (handle, g) in module.global_variables.iter() {
    match g.space {
      naga::AddressSpace::Storage { access } => {
        let rb = g.binding.unwrap_or_else(|| panic!("{}: storage var missing binding", def.name));
        assert_eq!(rb.group, 0, "{}: expected @group(0), got {}", def.name, rb.group);
        storage.entry(rb.binding).or_default().push((handle, g, access));
      }
      naga::AddressSpace::Immediate => {
        assert!(imm.replace((handle, g)).is_none(), "{}: multiple immediate globals", def.name);
      }
      _ => {}
    }
  }

  if storage.len() != def.binds.len() {
    issues.push(format!(
      "{}: binding slot count mismatch: reflected={} declared={}",
      def.name,
      storage.len(),
      def.binds.len()
    ));
  }
  for (i, b) in def.binds.iter().enumerate() {
    let slot = i as u32;
    let alias_expect = expected_binding_alias(def.name, slot);
    let Some(entries) = storage.get(&slot) else {
      issues.push(format!("{}: missing @binding({i}) (`{}`)", def.name, b.name));
      continue;
    };
    let used: Vec<_> = entries.iter().filter(|(h, _, _)| !ep_info[*h].is_empty()).collect();
    if used.len() > 1 {
      let names: Vec<_> = used.iter().map(|(_, g, _)| g.name.as_deref().unwrap_or("?")).collect();
      issues.push(format!("{}: multiple live vars at @binding({i}): {names:?}", def.name));
    }
    let unused_names: BTreeSet<&str> = entries
      .iter()
      .filter(|(h, _, _)| ep_info[*h].is_empty())
      .map(|(_, g, _)| g.name.as_deref().unwrap_or("?"))
      .collect();
    let &(handle, g, access) = used.first().copied().unwrap_or(&entries[0]);
    let live_name = g.name.as_deref().unwrap_or("?");
    if !access_matches(access, b.access) {
      issues.push(format!(
        "{}: @binding({i}) `{}` access mismatch: reflected={access:?} declared={}",
        def.name, b.name, b.access
      ));
    }
    let (elem, actual_bytes) = match module.types[g.ty].inner {
      naga::TypeInner::Array { base, .. } => {
        (wgsl_type_name(module, base), u64::from(module.types[base].inner.size(gctx)))
      }
      ref other => (format!("{other:?}"), u64::from(other.size(gctx))),
    };
    check_elem_min_bytes(def.name, slot, live_name, b, actual_bytes, issues);
    if entries.len() > 1 {
      if let Some(expect) = alias_expect {
        if live_name != expect.live_name || elem != expect.live_elem {
          issues.push(format!(
            "{}: @binding({i}) aliased live view mismatch: got `{live_name}: {elem}`, expected `{}: {}`",
            def.name, expect.live_name, expect.live_elem
          ));
        }
        let want_unused: BTreeSet<&str> = [expect.unused_name].into_iter().collect();
        if unused_names != want_unused {
          issues.push(format!(
            "{}: @binding({i}) aliased unused vars mismatch: got {unused_names:?}, expected {want_unused:?}",
            def.name
          ));
        }
      } else {
        let names: Vec<_> =
          entries.iter().map(|(_, g, _)| g.name.as_deref().unwrap_or("?")).collect();
        issues.push(format!("{}: unexpected aliased @binding({i}): {names:?}", def.name));
      }
    } else {
      if let Some(expect) = alias_expect {
        issues.push(format!(
          "{}: @binding({i}) stale alias expectation for `{}: {}` (only `{live_name}: {elem}` declared)",
          def.name, expect.live_name, expect.live_elem
        ));
      }
      if elem != b.elem {
        issues.push(format!(
          "{}: @binding({i}) `{}` elem mismatch: reflected={elem} declared={}",
          def.name, b.name, b.elem
        ));
      }
    }
    if ep_info[handle].is_empty() {
      issues.push(format!("{}: unused @binding({i}) `{}`", def.name, b.name));
    }
  }

  // 2. Immediate `Params`: field count, names, byte offsets, types, and usage.
  if def.params.is_empty() {
    if imm.is_some() {
      issues.push(format!("{}: unexpected immediate global for no_params", def.name));
    }
  } else if let Some((imm_handle, g)) = imm {
    let size = module.types[g.ty].inner.size(gctx);
    let want_size = (def.params.len() * 4) as u32;
    if size != want_size {
      issues
        .push(format!("{}: Params size mismatch: reflected={size} declared={want_size}", def.name));
    }
    let naga::TypeInner::Struct { ref members, .. } = module.types[g.ty].inner else {
      issues.push(format!("{}: immediate global is not a struct", def.name));
      return;
    };
    if members.len() != def.params.len() {
      issues.push(format!(
        "{}: Params field count mismatch: reflected={} declared={}",
        def.name,
        members.len(),
        def.params.len()
      ));
    }
    let (used, dynamic) = collect_used_param_fields(module, imm_handle, def.params.len());
    for (i, f) in def.params.iter().enumerate() {
      let Some(m) = members.get(i) else { continue };
      if m.name.as_deref() != Some(f.name) {
        issues.push(format!(
          "{}: Params[{i}] name mismatch: reflected={:?} declared={}",
          def.name, m.name, f.name
        ));
      }
      let want_off = (i * 4) as u32;
      if m.offset != want_off {
        issues.push(format!(
          "{}: Params[{i}] `{}` offset mismatch: reflected={} expected={want_off}",
          def.name, f.name, m.offset
        ));
      }
      let ty = wgsl_type_name(module, m.ty);
      if ty != f.wgsl {
        issues.push(format!(
          "{}: Params[{i}] `{}` type mismatch: reflected={ty} declared={}",
          def.name, f.name, f.wgsl
        ));
      }
      if !dynamic && !used[i] && !is_allowed_unused_param(def.name, f.name) {
        issues.push(format!("{}: unused Params[{i}] `{}`", def.name, f.name));
      }
    }
  } else {
    issues.push(format!("{}: missing immediate global for {} params", def.name, def.params.len()));
  }
}

/// Parses, reflects, specializes, compacts, validates, translates, and audits every `Def` and
/// every variant `0..def.variants` exactly once per test process.
fn validation_suite() -> &'static ValidationSuite {
  static SUITE: OnceLock<ValidationSuite> = OnceLock::new();
  SUITE.get_or_init(|| {
    let mut translate_errors = Vec::new();
    let mut subgroup_errors = Vec::new();
    let mut lds_errors = Vec::new();
    let mut barrier_hazards = BTreeSet::new();
    let mut dyn_fn_arrays = BTreeSet::new();
    let mut reflection_issues = Vec::new();
    let mut variant_stats = Vec::new();

    for def in crate::gpu::kernels::ALL {
      let src = def.wgsl();
      let caps = def.needs.to_naga();
      let (base_module, base_info) = assert_naga_valid(def, &src, caps);
      reflect_def_interface(def, &base_module, &base_info, &mut reflection_issues);

      for variant in 0..def.variants {
        let mut ov = Vec::new();
        if def.variants > 1 {
          (def.constants)(variant, &mut ov);
        }
        let label = if def.variants == 1 {
          def.name.to_string()
        } else {
          format!("{}[v={variant}]", def.name)
        };
        let (module, info, spv) = translate_all_backends(
          &label,
          &base_module,
          &base_info,
          caps,
          &ov,
          &mut translate_errors,
        );
        check_min_binding_sizes(&label, def, &module, &info, &mut reflection_issues);

        // IR subgroup & barrier audits.
        let (has_sg, has_sg_barrier) = ir_subgroup_usage(&module);
        if !def.needs.has(crate::gpu::kernel::Caps::SUBGROUP) {
          if has_sg || has_sg_barrier {
            subgroup_errors.push(format!("{label}: non-subgroup kernel uses subgroup ops/barrier"));
          }
          if def.needs == crate::gpu::kernel::Caps::PORTABLE {
            ir_check_portable_barriers_after_return(def.name, &module, &mut barrier_hazards);
          }
        } else if !def.needs.has(crate::gpu::kernel::Caps::COOP) && has_sg_barrier {
          subgroup_errors
            .push(format!("{label}: non-coop subgroup kernel must not emit Barrier::SUB_GROUP"));
        }
        ir_check_reduction_barriers(&label, &module);

        for item in ir_dynamic_function_array_indices(&module) {
          dyn_fn_arrays.insert((def.name, item.0, item.1));
        }

        // All-kernel / all-variant LDS budgets.
        let lds = workgroup_bytes(&module);
        if lds > 32768 {
          lds_errors.push(format!("{label}: workgroup storage {lds} B exceeds 32 KiB"));
        }
        let exact_lds = match def.name {
          "flash_portable" => Some(crate::gpu::kernels::attention::FLASH_LDS),
          "relative_portable" => Some(crate::gpu::kernels::attention::RELATIVE_LDS),
          "relative_16k" => Some(crate::gpu::kernels::attention::RELATIVE_16K_LDS),
          "flash_sg" => Some(crate::gpu::kernels::attention::FLASH_SG_LDS),
          "relative_f16" => Some(crate::gpu::kernels::attention::RELATIVE_F16_LDS),
          "flash_coop8" => Some(crate::gpu::kernels::attention::FLASH_COOP8_LDS),
          "flash_f16_w32" | "flash_f16_w64" => Some(crate::gpu::kernels::attention::FLASH_F16_LDS),
          "attention_fast" => Some(crate::gpu::kernels::attention::ATTENTION_FAST_LDS),
          "gemm_f16_16k_q8" | "gemm_f16_16k_f16" | "gemm_f16_16k_f32" => Some(2052),
          "gemm_f16_16k_exact_q8" | "gemm_f16_16k_exact_f16" | "gemm_f16_16k_exact_f32" => Some(4),
          _ => None,
        };
        if let Some(want) = exact_lds
          && lds != want
        {
          lds_errors.push(format!("{label}: LDS constant drifted: got={lds}, expected={want}"));
        }
        if def.name == "flash_causal" && lds > 8192 {
          lds_errors.push(format!("{label}: exceeds flash_causal 8 KiB floor ({lds} B)"));
        }
        if (def.name == "relative_16k"
          || def.name.starts_with("gemm_f16_16k_")
          || (def.name == "gemm_wide" && variant % 4 == 3))
          && lds > 16384
        {
          lds_errors.push(format!("{label}: compact variant exceeds 16 KiB ({lds} B)"));
        }

        variant_stats.push(KernelVariantStat {
          label,
          caps: format!("{:?}", def.needs),
          wg: def.wg,
          lds,
          spv,
        });
      }
    }

    ValidationSuite {
      translate_errors,
      subgroup_errors,
      lds_errors,
      barrier_hazards: barrier_hazards.into_iter().collect(),
      dyn_fn_arrays: dyn_fn_arrays.into_iter().collect(),
      reflection_issues,
      variant_stats,
    }
  })
}

pub(crate) fn assembled_shaders_validate_and_translate_all_backends() {
  assert_eq!(crate::gpu::kernels::ALL.len(), 184, "kernels::ALL count drifted");
  let suite = validation_suite();
  assert!(
    suite.translate_errors.is_empty(),
    "backend translation failed:\n  {}",
    suite.translate_errors.join("\n  ")
  );
  assert!(
    suite.subgroup_errors.is_empty(),
    "subgroup IR audit failed:\n  {}",
    suite.subgroup_errors.join("\n  ")
  );
  assert!(
    suite.lds_errors.is_empty(),
    "LDS budget audit failed:\n  {}",
    suite.lds_errors.join("\n  ")
  );
  let got_barriers: Vec<(&str, &str, &str)> =
    suite.barrier_hazards.iter().map(|(k, f, s)| (*k, f.as_str(), s.as_str())).collect();
  assert_eq!(
    got_barriers, ALLOWED_UNIFORM_BARRIER_AFTER_RETURN,
    "portable barrier-after-return set drifted"
  );
  let got_dyn: Vec<(&str, &str, &str)> =
    suite.dyn_fn_arrays.iter().map(|(k, f, v)| (*k, f.as_str(), v.as_str())).collect();
  assert_eq!(
    got_dyn, ALLOWED_DYNAMIC_FN_ARRAYS,
    "dynamic AddressSpace::Function array set drifted"
  );
}

pub(crate) fn gemm_and_gemm_fast_bodies_share_no_duplicate_helpers() {
  use crate::gpu::kernel::Kernel;
  use crate::gpu::kernels::gemm::{GemmFastM8PackedKernel, GemmKernel};
  let a: BTreeSet<&str> = top_level_fns(GemmKernel::DEF.body.text).into_iter().collect();
  let b: BTreeSet<&str> =
    top_level_fns(GemmFastM8PackedKernel::DEF.body.text).into_iter().collect();
  let overlap: Vec<&str> = a.intersection(&b).copied().collect();
  assert_eq!(overlap, vec!["main"], "unexpected duplicated helpers: {overlap:?}");
}

pub(crate) fn reductions_barrier_before_reusing_workgroup_memory() {
  use crate::gpu::kernels::gemm::{GEMM_GROUP_SUM, GEMM_GROUP_SUM_SG, GEMM_SUM64, GEMM_SUM64_SG};
  use crate::gpu::kernels::{MAX64, MAX64_SG, REDUCE_WG, REDUCE_WG_SG};
  let subgroup_ops = ["subgroupAdd(", "subgroupMax(", "subgroupShuffleXor(", "subgroupShuffle("];
  for (label, src) in [
    ("gemm_group_sum", GEMM_GROUP_SUM.src.text),
    ("gemm_sum64", GEMM_SUM64.src.text),
    ("max64", MAX64.src.text),
    ("reduce_wg", REDUCE_WG.src.text),
    ("q3b_max32", crate::gpu::kernels::qwen3_batch::Q3B_MAX32.src.text),
    ("q3b_reduce256_pair", crate::gpu::kernels::qwen3_batch::Q3B_REDUCE256_PAIR.src.text),
  ] {
    assert!(
      src.contains("workgroupBarrier();\n  return r;"),
      "portable {label} missing trailing barrier before return:\n{src}"
    );
    for op in subgroup_ops {
      assert!(!src.contains(op), "portable {label} contains subgroup op `{op}`");
    }
  }
  let narrow = GEMM_GROUP_SUM_SG.src.text;
  assert!(!narrow.contains("red["), "group_sum_sg must use zero LDS: {narrow}");
  assert!(!narrow.contains("workgroupBarrier()"), "group_sum_sg must use zero barriers: {narrow}");
  assert!(!narrow.contains("subgroupAdd(1u)"), "group_sum_sg must not query wave width: {narrow}");
  assert!(GEMM_GROUP_SUM_SG.uses.is_empty(), "group_sum_sg must not pull RED256");
  for (label, src) in [("gemm_sum64_sg", GEMM_SUM64_SG.src.text), ("max64_sg", MAX64_SG.src.text)] {
    assert!(!src.contains("red["), "{label} must use red8 (32 B), not red (1024 B):\n{src}");
    assert!(src.contains("red8["), "{label} missing 32 B fallback:\n{src}");
    assert!(
      src.contains("if (width >= 64u) {\n    return r;"),
      "{label} must skip barrier on width >= 64:\n{src}"
    );
    assert!(src.contains("workgroupBarrier();\n  return t;"), "{label}:\n{src}");
  }
  assert!(
    REDUCE_WG_SG.src.text.contains("if (width >= WG) {\n    workgroupBarrier();\n    return r;"),
    "reduce_wg_sg missing fast-path barrier:\n{}",
    REDUCE_WG_SG.src.text
  );
  assert!(
    REDUCE_WG_SG.src.text.contains("workgroupBarrier();\n  return t;"),
    "reduce_wg_sg:\n{}",
    REDUCE_WG_SG.src.text
  );
  let pair = crate::gpu::kernels::qwen3_batch::Q3B_REDUCE256_PAIR_SG.src.text;
  assert!(
    pair.contains("if (width >= 256u) {\n    workgroupBarrier();\n    return vec2(r0, r1);"),
    "{pair}"
  );
  assert!(pair.contains("workgroupBarrier();\n  return vec2(t0, t1);"), "{pair}");
}

pub(crate) fn portable_sources_contain_no_subgroup_ops_or_tanh() {
  // Subgroup ops and `enable f16;` are enforced in IR by `validation_suite()` for every
  // non-SUBGROUP kernel; this check keeps the FXC SM 5.0 `tanh(` hazard out of portable WGSL.
  let has_tanh_call = |src: &str| {
    src.lines().any(|line| {
      let code = line.split("//").next().unwrap_or("");
      code.match_indices("tanh(").any(|(i, _)| {
        !code
          .as_bytes()
          .get(i.wrapping_sub(1))
          .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
      })
    })
  };
  for def in crate::gpu::kernels::ALL {
    if def.needs == crate::gpu::kernel::Caps::PORTABLE {
      let src = def.wgsl();
      assert!(!has_tanh_call(&src), "portable kernel {} contains FXC-unsafe `tanh(`", def.name);
    }
  }
}

fn wgsl_scalar_name(scalar: naga::Scalar) -> String {
  match (scalar.kind, scalar.width) {
    (naga::ScalarKind::Float, 2) => "f16".into(),
    (naga::ScalarKind::Float, 4) => "f32".into(),
    (naga::ScalarKind::Uint, 4) => "u32".into(),
    (naga::ScalarKind::Sint, 4) => "i32".into(),
    (k, w) => format!("{k:?}{}", w * 8),
  }
}

fn wgsl_type_name(module: &naga::Module, ty: naga::Handle<naga::Type>) -> String {
  match module.types[ty].inner {
    naga::TypeInner::Scalar(s) => wgsl_scalar_name(s),
    naga::TypeInner::Vector { size, scalar } => {
      format!("vec{}<{}>", size as u8, wgsl_scalar_name(scalar))
    }
    naga::TypeInner::Atomic(s) => format!("atomic<{}>", wgsl_scalar_name(s)),
    ref other => format!("{other:?}"),
  }
}

fn access_matches(access: naga::StorageAccess, declared: &str) -> bool {
  match declared {
    "read" => !access.contains(naga::StorageAccess::STORE),
    "read_write" => access.contains(naga::StorageAccess::STORE),
    _ => false,
  }
}

fn collect_used_param_fields(
  module: &naga::Module,
  imm_handle: naga::Handle<naga::GlobalVariable>,
  field_count: usize,
) -> (Vec<bool>, bool) {
  let mut used = vec![false; field_count];
  let mut dynamic = false;
  let mut scan = |func: &naga::Function| {
    for (_, expr) in func.expressions.iter() {
      match *expr {
        naga::Expression::AccessIndex { base, index } => {
          if matches!(func.expressions[base], naga::Expression::GlobalVariable(h) if h == imm_handle)
            && let Some(slot) = used.get_mut(index as usize)
          {
            *slot = true;
          }
        }
        naga::Expression::Access { base, .. } => {
          if matches!(func.expressions[base], naga::Expression::GlobalVariable(h) if h == imm_handle)
          {
            dynamic = true;
          }
        }
        _ => {}
      }
    }
    // Check if the whole Params struct is loaded/passed by value.
    for (_, expr) in func.expressions.iter() {
      if let naga::Expression::Load { pointer } = *expr
        && matches!(func.expressions[pointer], naga::Expression::GlobalVariable(h) if h == imm_handle)
      {
        dynamic = true;
      }
    }
  };
  for (_, f) in module.functions.iter() {
    scan(f);
  }
  for ep in &module.entry_points {
    scan(&ep.function);
  }
  (used, dynamic)
}

struct BindingAliasExpectation {
  live_name: &'static str,
  live_elem: &'static str,
  unused_name: &'static str,
}

/// Exact per-(kernel, slot) live-view contracts for WGSL `@binding(N)` aliases in the shared
/// `Gemm`/`Embed` ABI. Each entry requires one specific live variable/type and one specific
/// unused variable name, ensuring no unintended alias or narrower `min_binding_size` slips in.
fn expected_binding_alias(kernel: &str, slot: u32) -> Option<BindingAliasExpectation> {
  match (kernel, slot) {
    // Scalar `a: f32` (4 B) over `a4: vec4<f32>` (16 B).
    ("gemm64" | "embed", 0) => {
      Some(BindingAliasExpectation { live_name: "a", live_elem: "f32", unused_name: "a4" })
    }
    // Scalar `bias: f32` (4 B) over `norm_w4: vec4<f32>` (16 B) on kernels pulling
    // `GEMM_BIND_BIAS`.
    (
      "gemm"
      | "gemm_wide"
      | "gemm64"
      | "gemv"
      | "gemv_sg"
      | "gemv_wide"
      | "gemv_wide_sg"
      | "gemv_k"
      | "gemv_k_sg"
      | "gemv_b8"
      | "gemv_b8_sg"
      | "embed"
      | "gemm_fast_m8_packed"
      | "gemm_fast_m8_f16"
      | "gemm_fast_m16_w32_packed"
      | "gemm_fast_m16_w32_f16"
      | "gemm_fast_m16_w64_packed"
      | "gemm_fast_m16_w64_f16",
      1,
    ) => {
      Some(BindingAliasExpectation { live_name: "bias", live_elem: "f32", unused_name: "norm_w4" })
    }
    // Native `wf16: vec4<f16>` (8 B) over `w2: vec2<u32>` (8 B).
    ("gemm_fast_m8_f16" | "gemm_fast_m16_w32_f16" | "gemm_fast_m16_w64_f16", 3) => {
      Some(BindingAliasExpectation { live_name: "wf16", live_elem: "vec4<f16>", unused_name: "w2" })
    }
    // Scalar `w: u32` (4 B) over `w2: vec2<u32>` (8 B).
    (
      "gemm"
      | "gemm_wide"
      | "gemm64"
      | "gemv"
      | "gemv_sg"
      | "gemv_wide"
      | "gemv_wide_sg"
      | "gemv_k"
      | "gemv_k_sg"
      | "gemv_wide_rms"
      | "gemv_wide_rms_sg"
      | "gemv_wide_rms_swiglu"
      | "gemv_wide_rms_swiglu_sg"
      | "embed"
      | "gemm_fast_m8_packed"
      | "gemm_fast_m16_w32_packed"
      | "gemm_fast_m16_w64_packed",
      3,
    ) => Some(BindingAliasExpectation { live_name: "w", live_elem: "u32", unused_name: "w2" }),
    _ => None,
  }
}

/// Intentional unused `Params` fields: either consumed only on the CPU by `Kernel::grid(p)`,
/// fixed in a specialized variant, or shared across paired kernels via `params: Base`.
fn is_allowed_unused_param(kernel: &str, field: &str) -> bool {
  // Grid-only dimensions read by `Kernel::grid(p)` on the CPU.
  if matches!(
    (kernel, field),
    ("softmax", "heads")
      | ("layer_norm" | "layer_norm_sg", "t")
      | ("rotary", "rows")
      | ("depthwise" | "first_depthwise", "rows")
      | ("flatten", "t")
      | ("zap_dw2d", "t")
      | ("q3b_pack_q8_at" | "q3b_pack_q8_at_sg", "rows")
      | ("tiger_avg_pool5_h" | "tiger_avg_pool_add_h", "other_len")
      | ("tiger_scatter_ctx", "other_len")
  ) {
    return true;
  }
  // Shared `Gemm` ABI across `gemm*`, `gemv*`, and `embed`.
  if (kernel.starts_with("gemm") || kernel.starts_with("gemv") || kernel == "embed")
    && matches!(field, "m" | "n" | "mode" | "alpha" | "dual" | "offset" | "src_k")
  {
    return (kernel.starts_with("gemm") && field == "offset")
      || (kernel.starts_with("gemv") && matches!(field, "m" | "n" | "mode" | "dual"))
      || (kernel == "embed" && matches!(field, "mode" | "alpha" | "dual"))
      || (field == "src_k"
        && matches!(
          kernel,
          "gemv_k"
            | "gemv_k_sg"
            | "gemm_fast_m8_f16"
            | "gemm_fast_m16_w32_f16"
            | "gemm_fast_m16_w64_f16"
        ));
  }
  // Shared attention/combine/variant ABIs.
  matches!(
    (kernel, field),
    ("argmax_part", "out_idx")
      | ("relative_portable" | "relative_16k", "v_stride" | "v_offset")
      | ("g3_combine", "scale" | "cols" | "group" | "stride" | "window")
      | ("g4_attend_rows_pos" | "g4_attend_rows_pos_sg", "pos")
      | ("zap_rms_norm_row" | "zap_rms_norm_row_sg", "copy")
      | ("decode_combine" | "decode_combine_sg", "scale" | "cols" | "group" | "stride" | "kv_off")
      | ("q35_combine_gated" | "q35_combine_gated_sg", "scale" | "cols" | "group" | "lane")
      | ("q35_combine_gated_b" | "q35_combine_gated_b_sg", "scale" | "cols" | "group" | "lane_map")
      | ("q3b_combine" | "q3b_combine_sg", "scale" | "cols" | "group" | "stride" | "lane_map")
      | ("causal_conv_glu_p1", "scale")
      | ("causal_conv_glu_p2", "t" | "kernel")
      | ("rel_attn_stream_sg", "head_dim")
  )
}

pub(crate) fn naga_reflection_matches_interfaces() {
  let issues = &validation_suite().reflection_issues;
  if !issues.is_empty() {
    panic!("naga reflection audit found {} issues:\n  {}", issues.len(), issues.join("\n  "));
  }
}

pub(crate) fn spirv_stats_within_bounds() {
  for stat in &validation_suite().variant_stats {
    assert!(
      stat.wg > 0 && stat.wg <= 1024 && stat.wg.is_power_of_two(),
      "{}: unexpected workgroup size {}",
      stat.label,
      stat.wg
    );
    assert!(
      stat.lds <= 32768,
      "{}: workgroup storage {} B exceeds 32 KiB bound",
      stat.label,
      stat.lds
    );
    if let Some((words, fns)) = stat.spv {
      assert!(words > 0 && words <= 16384, "{}: SPIR-V words {words} out of bound", stat.label);
      assert!(fns > 0, "{}: SPIR-V has no OpFunction entries", stat.label);
    }
  }
}

pub(crate) fn dump_kernel_stats() {
  let mut rows: Vec<_> = validation_suite().variant_stats.iter().collect();
  rows.sort_by_key(|r| std::cmp::Reverse(r.spv.map_or(0, |(w, _)| w)));
  println!(
    "{:<36} {:<10} {:>4} {:>9} {:>9} {:>7}",
    "name", "caps", "wg", "lds_bytes", "spv_words", "spv_fns"
  );
  for r in rows {
    match r.spv {
      Some((words, fns)) => {
        println!("{:<36} {:<10} {:>4} {:>9} {:>9} {:>7}", r.label, r.caps, r.wg, r.lds, words, fns);
      }
      None => println!(
        "{:<36} {:<10} {:>4} {:>9} {:>9} {:>7}",
        r.label, r.caps, r.wg, r.lds, "n/a", "n/a"
      ),
    }
  }
}

pub(crate) fn wgsl_sections() {
  use crate::gpu::kernel::{Frag, Source};
  super::unit::section_boundaries();
  type Sections = BTreeSet<(String, String)>;
  fn visit(used: &mut Sections, source: Source, deps: &[&Frag]) {
    if let Some(key) = source.section {
      used.insert((key.path.into(), key.name.into()));
    }
    for frag in deps {
      visit(used, frag.src, frag.uses);
    }
  }
  let mut used = Sections::new();
  for def in crate::gpu::kernels::ALL {
    visit(&mut used, def.body, def.uses);
  }

  let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu");
  let mut dirs = vec![root.clone()];
  while let Some(dir) = dirs.pop() {
    for entry in std::fs::read_dir(dir).unwrap() {
      let path = entry.unwrap().path();
      if path.is_dir() {
        dirs.push(path);
      } else if path.extension().is_some_and(|ext| ext == "wgsl") {
        let file = path.strip_prefix(&root).unwrap().to_str().unwrap().replace('\\', "/");
        let src = std::fs::read_to_string(path).unwrap();
        let mut names = BTreeSet::new();
        for name in src.lines().filter_map(|line| line.strip_prefix("// @section ")) {
          assert!(names.insert(name), "duplicate {file} section {name}");
          assert!(used.remove(&(file.clone(), name.into())), "unused {file} section {name}");
        }
        assert!(!names.is_empty(), "no sections in {file}");
      }
    }
  }
  assert!(used.is_empty(), "missing sections {used:?}");
}
