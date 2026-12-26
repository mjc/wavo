// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Compile-time section selection and assembly of WGSL modules.

use std::fmt::Write as _;

use super::kernel::{Caps, Def};

/// Select a whole section at compile time. Scan past its end to catch duplicate names.
/// Keep indentation on the first line and whitespace inside the section.
pub(super) const fn wgsl_section(src: &'static str, name: &'static str) -> (&'static str, usize) {
  const MARKER: &[u8] = b"// @section ";
  let bytes = src.as_bytes();
  let mut line_number = 0;
  let mut first_line = 0;
  let mut offset = 0;
  let mut found = false;
  let mut inside = false;
  let mut start = 0;
  let mut end = 0;
  while offset < bytes.len() {
    line_number += 1;
    let line = offset;
    while offset < bytes.len() && bytes[offset] != b'\n' {
      offset += 1;
    }
    let stop = if offset > line && bytes[offset - 1] == b'\r' { offset - 1 } else { offset };
    let mut i = 0;
    while i < MARKER.len() && line + i < stop && bytes[line + i] == MARKER[i] {
      i += 1;
    }
    if i == MARKER.len() {
      let at = line + i;
      inside = stop - at == name.len();
      let mut j = 0;
      while inside && j < name.len() {
        inside = bytes[at + j] == name.as_bytes()[j];
        j += 1;
      }
      if inside {
        assert!(!found, "duplicate WGSL section");
        found = true;
      }
    } else if inside {
      let mut first = line;
      while first < stop && bytes[first].is_ascii_whitespace() {
        first += 1;
      }
      if first == stop {
        offset += 1;
        continue;
      }
      if end == 0 {
        start = line;
        first_line = line_number;
      }
      end = stop;
    }
    offset += 1;
  }
  assert!(found, "missing WGSL section");
  // Both offsets fall on line boundaries, so these are UTF-8 boundaries too.
  (src.split_at(end).0.split_at(start).1, first_line)
}

#[derive(Clone, Copy)]
pub(super) struct Section {
  pub path: &'static str,
  pub name: &'static str,
  first_line: usize,
}

/// Retain the original per-file license line in assembled shaders, including cache keys.
/// Inline fragments (packed accessors, aliases, etc.) have no file header.
#[derive(Clone, Copy)]
pub(super) struct Source {
  pub text: &'static str,
  header: &'static str,
  pub section: Option<Section>,
}

impl Source {
  pub const fn inline(text: &'static str) -> Self {
    Self { text, header: "", section: None }
  }

  pub const fn section(src: &'static str, path: &'static str, name: &'static str) -> Self {
    let (text, first_line) = wgsl_section(src, name);
    let mut end = 0;
    while src.as_bytes()[end] != b'\n' {
      end += 1;
    }
    Self {
      text,
      header: src.split_at(end + 1).0,
      section: Some(Section { path, name, first_line }),
    }
  }

  fn append(&self, out: &mut String, visit: &mut impl FnMut(usize, &Source)) {
    out.push_str(self.header);
    visit(out.len(), self);
    out.push_str(self.text);
    if !self.text.ends_with('\n') {
      out.push('\n');
    }
  }
}

macro_rules! section {
  ($file:literal, $name:literal) => {
    const {
      crate::gpu::kernel::Source::section(
        include_str!(concat!("../", $file, ".wgsl")),
        concat!($file, ".wgsl"),
        $name,
      )
    }
  };
}
pub(super) use section;

/// A WGSL fragment and the fragments it depends on. Stored as a `static`, so its address is its
/// identity during deduplicated DAG assembly.
pub(super) struct Frag {
  pub src: Source,
  pub uses: &'static [&'static Frag],
}

impl Def {
  /// Assembles the full WGSL module: required `enable` directives, `WG`, generated `Params`
  /// and `@binding` declarations, each transitively used [`Frag`] once in dependency order, and
  /// the kernel body.
  pub fn wgsl(&self) -> String {
    self.assemble(|_, _| {})
  }

  // Replay assembly only on failure. Byte offsets refer to the exact assembled WGSL, including
  // generated bindings, repeated license lines, and deduplicated dependencies.
  #[cold]
  pub fn diagnostic(&self, location: Option<wgpu::SourceLocation>, message: String) -> String {
    let mut origin = self.name.to_owned();
    if let Some(loc) = location {
      self.assemble(|start, src| {
        let offset = loc.offset as usize;
        if let Some(section) = src.section
          && (start..start + src.text.len()).contains(&offset)
        {
          let prefix = &src.text.as_bytes()[..offset - start];
          let line = section.first_line + prefix.iter().filter(|&&b| b == b'\n').count();
          let _ = write!(
            origin,
            " at src/gpu/{}:{line}:{} [{}]",
            section.path, loc.line_position, section.name
          );
        }
      });
    }
    format!("{origin}: {message}")
  }

  fn assemble(&self, mut on_source: impl FnMut(usize, &Source)) -> String {
    fn visit(frag: &'static Frag, seen: &mut Vec<&'static Frag>) {
      if seen.iter().any(|&s| std::ptr::eq(s, frag)) {
        return;
      }
      for &dep in frag.uses {
        visit(dep, seen);
      }
      seen.push(frag);
    }

    let mut frags = Vec::new();
    for &frag in self.uses {
      visit(frag, &mut frags);
    }

    let frag_bytes: usize = frags.iter().map(|f| f.src.header.len() + f.src.text.len() + 2).sum();
    let mut s = String::with_capacity(1024 + self.body.text.len() + frag_bytes);
    if self.needs.has(Caps::F16) {
      s += "enable f16;\n";
    }
    if self.needs.has(Caps::COOP) {
      s += "enable wgpu_cooperative_matrix;\n";
    }
    let _ = writeln!(s, "const WG: u32 = {}u;\n", self.wg);
    if !self.params.is_empty() {
      s += "struct Params {\n";
      for f in self.params {
        let _ = writeln!(s, "  {}: {},", f.name, f.wgsl);
      }
      s += "}\n\nvar<immediate> p: Params;\n\n";
    }
    for (i, b) in self.binds.iter().enumerate() {
      let _ = writeln!(
        s,
        "@group(0) @binding({i}) var<storage, {}> {}: array<{}>;",
        b.access, b.name, b.elem
      );
    }
    s.push('\n');
    for frag in frags {
      frag.src.append(&mut s, &mut on_source);
      s.push('\n');
    }
    self.body.append(&mut s, &mut on_source);
    s
  }
}
