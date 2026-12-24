# MOSS Cross-Scene Speaker Clustering

Done: 2026-12-23, PR #96

Collapse duplicate speaker IDs across scenes on long episodes transcribed with MOSS-Transcribe-Diarize: first with a zero-model episode-level merge over `SpeakerTracker`'s accumulated mel profiles, then with an opt-in pure-Rust `ReDimNet2+` speaker-embedding relinking pass (`Soothsayer-CK/redimnet2-plus`, `redimnet2-plus-F32.gguf`, 54.3 MB, Apache-2.0, pinned commit `387b035792d573e32a44a0666f059bdf888d6b0c`, sha256 `15dcb02da6290b17fdaad51551cd4dfe843ac2659637960d232cf034bbc75331`).

- [x] Make `diarized_json` speaker tags consistent past 26 speakers (`S1`, `S2`, ... instead of switching from `A`–`Z` to `S27`+).
- [x] Add an episode-level conservative agglomerative merge pass in `src/moss/long.rs` over `SpeakerTracker`'s accumulated mel profiles (duration-weighted, keeping single-window MOSS fixtures exact).
- [x] Add pure-Rust `src/redimnet/` speaker-embedding encoder reading `redimnet2-plus-F32.gguf` (mel frontend from bundled `mel.dft`/`mel.bank`, stem, 6 ReDimNet stages, ASTP pooling, L2-normalized 192-d embedding).
- [x] Add episode-level cosine agglomerative clustering over per-track `ReDimNet2+` embeddings to relabel MOSS global speaker IDs across scenes without merging distinct voices.
- [x] Verify exactness of the `ReDimNet2+` port against the reference PyTorch model and multi-speaker real audio (`same = 0.634–0.788`, `diff = -0.094–0.104`, `relink: 4 -> 2`, load `99.9 ms`, 4 s embed `872.3 ms`).
- [x] Add `redimnet2-plus` to `hub::MODELS` and wire an opt-in `--cluster-speakers` flag in `wavo run` and `wavo serve`.
- [x] Measure speaker count reduction, false merges/splits, and latency on 2–3 full 45-minute episodes.

## Result

- **CPU embedding speed (`e0e2921`, Ryzen 5 8600G, AVX-512F, contended with external `ffmpeg` ~8.7 cores):** `redimnet2-plus-F32.gguf` `embed(4s)` `1834.0 ms` → `404.6 ms` (`4.5×` faster), 12-embedding test `21.43 s` → `5.16 s`, `load 179.5 ms`, all 13 speaker cosines unchanged to 4 decimals.
- ***30 Rock* S01E01 ("Pilot", 22:02, 5.1 center channel, Radeon 760M, `--cluster-speakers`):** `78 → 33` speakers (`-58%`), `114.8 s` total (`97.3 s` ASR at `13.6×` RT + `17.5 s` CPU clustering at `224 ms/speaker`, `0` GPU VRAM). Cast pairs on `e6` / `e10`: Jack `0.67–0.76`, Tracy `0.56–0.70`, Kenneth `0.58–0.69`, Pete `0.54–0.72`, Jenna `0.53–0.59`, Liz `0.44–0.72` (6 clean Liz clusters `0.65–0.77` on `e10`). Raising `MIN_EMBED_SAMPLES` from `0.4 s` to `1.0 s` removes the `<1 s` spurious merge (`S28` 0.5 s + `S49` 0.9 s at `+0.439`) without splitting any cast member.
- ***Star Trek: Enterprise* S01E03 ("Fight or Flight", 44:20, 5.1 center channel, Radeon 760M, `--cluster-speakers`):** `61 → 17` speakers (`-72%`), `199.6 s` total (`186.4 s` ASR + `13.2 s` CPU clustering, `13.3×` RT, `0` GPU VRAM): 10 multi-line cast/alien clusters plus 7 single-word `<1.5 s` clips.
- **Serve bug fixed (`42550c7`):** `stream_start` previously ran before trailing `response_format=diarized_json` fields were seen and silently bypassed clustering on long multipart uploads; replaced with `UploadMode::{Stream, Buffer}` and `upload_needs_full_audio`.
