# Extract short overlapping turns

Done: 2026-12-27, PR #198

- [x] Convert pinned two-speaker weights and verify CPU waveform separation.
- [x] Select a voice from diarized interruptions and abstain on ambiguous input.
- [x] Measure reconstruction on controlled mixtures and word recovery on AMI meetings.

## Result

The initial extractor returned audio for 51 of 142 AMI interruptions.
With the original mix as fallback, Parakeet v3 made 213 word edits against
236 target words, down from 223 on the mix alone.
