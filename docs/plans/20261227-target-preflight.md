# Guard weak and non-simultaneous target extraction

- [x] Reject weak target matches whose restored energy drops over 10 dB below the mixed region.
- [x] Require runtime overlap-frame energy without long interior quiet valleys before separation.
- [x] Stratify near-silent pre-normalization sources as scored abstention controls in an in-repo eval helper.
- [x] Benchmark baseline and updated builds on frozen mixtures, AMI interruptions, and fresh clips.
