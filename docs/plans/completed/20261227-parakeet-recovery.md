# Recover skipped speech in Parakeet Ultra

Done: 2026-12-27, PR #199

- [x] Guard stalled token cycles and adapt the log-mel floor to each chunk.
- [x] Expose sentence and repetition retries through one opt-in Rust, CLI and HTTP setting.
- [x] Verify defaults, request validation, real audio and CPU and GPU fixtures.

## Result

On a Radeon 760M, enabling recovery changed 2 of 201 Parakeet Ultra Q8
transcripts. One regained a 15-word sentence. The other recovered eight
of 16 repetitions. Both clips informed the retry rules. All 18 CPU and
GPU fixture tests for the affected model families passed unchanged.
