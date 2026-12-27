# Optional speaker recovery for MOSS

Done: 2026-12-27, PR #198

- [x] Parse and validate the request on both transcription routes.
- [x] Recover missed handoffs and overlapping replies on bounded audio windows.
- [x] Check ordinary and opted-in requests with the local models.

## Result

Omitting recovery and setting it to false produced identical JSON on a
28-second AMI clip. On a 100-second excerpt, recovery added one reply to
17 segments. The rolling upload test also covered 5.1 center-channel audio.
