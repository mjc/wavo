# Guard weak and non-simultaneous target extraction

Done: 2026-12-27, PR #198

- [x] Reject weak target matches whose restored energy drops over 10 dB below the mixed region.
- [x] Require runtime overlap-frame energy without long interior quiet valleys before separation.
- [x] Stratify near-silent pre-normalization sources as scored abstention controls in an in-repo eval helper.
- [x] Benchmark baseline and updated builds on frozen mixtures, AMI interruptions, and fresh clips.

## Result

On 156 frozen mixtures, the guard reduced wrong output selections from
three to one. It avoided two severe losses and skipped one useful recovery.
Median SI-SDR gain with fallback stayed at 10.58 dB.
