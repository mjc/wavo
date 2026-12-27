# Optional overlap candidates for MOSS

Done: 2026-12-27, PR #198

- [x] Run MultiTalker or DiCoW on overlapping speech using local weights.
- [x] Return candidates separately from the English MOSS transcript on request.
- [x] Verify both models with audio and check the default response.

## Result

On a 28-second AMI excerpt, MultiTalker returned 9 candidates and DiCoW
returned 14. Both preserved the 12 original segments. Silence produced no
candidates. These checks cover the response format and transcript preservation.
