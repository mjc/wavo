# Recover speaker changes in timed transcripts

Done: 2026-12-27, PR #198

- [x] Split merged utterances at aligned words when the voice changes.
- [x] Transcribe uncovered speech with context and reject duplicates.
- [x] Preserve rapid and overlapping replies without assigning unsupported words.
- [x] Compare speaker changes, short replies, word errors and elapsed time on the original AMI recordings and a separate set.

## Result

On 45 minutes of held-out dialogue from the same nine meetings, counting
interruption markers raised speaker-change F1 from 75.60% to 77.47%. Matched
changes rose from 254 to 282 of 346 and unmatched predictions rose from 72
to 100. Text boundaries alone scored 75.78%. Across all 150 minutes, word
edits went from 3,576 to 3,577 over 19,891 words.
