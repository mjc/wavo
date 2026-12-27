# Select a transcript for a short interruption

- [x] Decode the mix and the guarded target estimate over the same samples.
- [x] Score both token sequences on each separated voice with the Parakeet TDT forward algorithm.
- [x] Keep the original words on extraction failure, a tie, missing evidence or equivalent wording.
- [x] Strip the reference words before decoding and verify both candidates against the frozen baseline.
- [x] Automate edit counts, target matches, competing words, paired uncertainty and runtime in `scripts/target-transcript-eval.py`.
- [x] Run the selector on the frozen cases and on later audio from the same meetings.
- [x] Check formatting, lints, unit tests, smoke models and the server.
