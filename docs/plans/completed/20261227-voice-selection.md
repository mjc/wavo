# Select the interrupted voice

Done: 2026-12-27, PR #198

- [x] Restore the two output levels and polarities from their shared mixture.
- [x] Reject conflicting matches using clean speech from the other speaker.
- [x] Compare both Rust builds on controlled mixtures and AMI interruptions.

## Result

On 156 controlled mixtures, restoring levels and checking the other voice
reduced abstentions from 59 to 26. On the same 142 AMI interruptions used
for development, word edits fell from 213 to 189 against 236 target words.
