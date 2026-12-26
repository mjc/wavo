# GPU kernel declarations and probes

- [x] Group WGSL by family and resolve named sections at compile time. Compare all 179
      assembled shaders with the original sources and check for unused sections.
- [x] Declare single-use interfaces alongside their kernels, generate the pipeline holders
      and import kernel types from their families.
- [x] Separate the bind-group cache, device information, weight uploads, Metal compilation
      and startup probes from the GPU recorder.
- [x] Share the probe result and rejection handling across fast convolution and attention.
- [x] Split shader translation, noop dispatch and declaration tests. Keep them in the
      device-free test run.
- [ ] Verify model fixtures on the affected hardware and kernel tiers before merging.
