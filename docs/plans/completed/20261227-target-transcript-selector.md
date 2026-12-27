# Select a transcript for a short interruption

Retired 2026-12-27. The benchmark is available at commit `70c4b949`.

- [x] Decode the mix and the guarded target estimate over the same samples.
- [x] Score both token sequences on each separated voice with the Parakeet TDT forward algorithm.
- [x] Keep the original words on extraction failure, a tie, missing evidence or equivalent wording.
- [x] Strip the reference words before decoding and verify both candidates against the frozen baseline.
- [x] Automate edit counts, target matches, competing words, paired uncertainty and runtime in the offline replay.
- [x] Run the selector on the frozen cases and on later audio from the same meetings.
- [x] Check formatting, lints, unit tests, smoke models and the server.

## Result

On 585 held-out interruptions, the selector raised word errors from 790 to 797
compared with guarded extraction. Seven cases got worse and none improved.
Scoring the 162 disagreements took another 11.09s on an RX 5700 XT.
We kept guarded extraction and removed the selector.
