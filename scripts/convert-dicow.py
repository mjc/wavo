#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.3"]
# ///
"""Convert BUT-FIT/DiCoW_v3_3 safetensors into a Wavo DiCoW GGUF (Q8_0, F16, or F32).

Model attribution:
  Source:   https://huggingface.co/BUT-FIT/DiCoW_v3_3
  Revision: c34b64d9a9c5148c65fd355bb188d60343a6b44f
  License:  CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
  Paper:    Polok et al. (2026), "SE-DiCoW: Self-Enrolled Diarization-Conditioned Whisper",
            arXiv:2601.19194

Usage:
    scripts/convert-dicow.py SOURCE OUT [--quant q8_0|f16|f32] [--revision SHA]

SOURCE is a local directory holding model.safetensors, config.json, generation_config.json,
preprocessor_config.json, vocab.json, added_tokens.json, and merges.txt.

On NixOS, set LD_LIBRARY_PATH to include gcc's lib directory for libstdc++.so.6 if numpy fails
to load.

The unused CTC training head (`additional_self_attention_layer`, `subsample_conv1`,
`subsample_conv2`, `lm_head`) is omitted because `generation_config.json` sets `ctc_weight = 0`.
FDDT conditioning tensors (`enc.initial_fddt.*` and `enc.blocks.*.fddt.*`), norms, biases,
convolutions, embeddings positions, and frontend tables stay F32; 2D linear/embedding weights are
written in the requested quantization format (`q8_0` default, or `f16` / `f32`).
"""

import argparse
import hashlib
import json
import math
import mmap
import struct
import sys
from pathlib import Path

import numpy as np

from convert import q8_0

SOURCE_REPO = "BUT-FIT/DiCoW_v3_3"
PINNED_REVISION = "c34b64d9a9c5148c65fd355bb188d60343a6b44f"
LICENSE_ID = "cc-by-4.0"
LICENSE_NAME = "Creative Commons Attribution 4.0 International"
LICENSE_LINK = "https://creativecommons.org/licenses/by/4.0/"
REPO_URL = "https://huggingface.co/BUT-FIT/DiCoW_v3_3"

# GGUF types
UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY = 4, 5, 6, 7, 8, 9
F32, F16, Q8_0 = 0, 1, 8
STNO_ORDER = ("silence", "target", "non_target", "overlap")
IGNORED_PREFIXES = (
    "model.encoder.additional_self_attention_layer.",
    "model.encoder.subsample_conv1.",
    "model.encoder.subsample_conv2.",
    "model.encoder.lm_head.",
)
# Token types matching llama.cpp / transcribe.cpp Whisper GGUFs.
TOKEN_NORMAL, TOKEN_CONTROL = 1, 3


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_u32(key: str, val: int) -> bytes:
    return pack_str(key) + struct.pack("<II", UINT32, int(val))


def kv_f32(key: str, val: float) -> bytes:
    return pack_str(key) + struct.pack("<If", FLOAT32, float(val))


def kv_bool(key: str, val: bool) -> bytes:
    return pack_str(key) + struct.pack("<IB", BOOL, 1 if val else 0)


def kv_str(key: str, val: str) -> bytes:
    return pack_str(key) + struct.pack("<I", STRING) + pack_str(val)


def kv_arr_str(key: str, vals: list[str]) -> bytes:
    body = bytearray(struct.pack("<IIQ", ARRAY, STRING, len(vals)))
    for v in vals:
        body += pack_str(v)
    return pack_str(key) + bytes(body)


def kv_arr_i32(key: str, vals: list[int]) -> bytes:
    body = struct.pack(f"<IIQ{len(vals)}i", ARRAY, INT32, len(vals), *[int(v) for v in vals])
    return pack_str(key) + body


def hz_to_mel_slaney(hz: np.ndarray) -> np.ndarray:
    """Slaney mel scale (matching librosa htk=False / OpenAI Whisper)."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    return np.where(
        hz >= min_log_hz,
        min_log_mel + np.log(np.maximum(hz, 1e-30) / min_log_hz) / logstep,
        hz / f_sp,
    )


def mel_to_hz_slaney(mel: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    return np.where(
        mel >= min_log_mel,
        min_log_hz * np.exp(logstep * (mel - min_log_mel)),
        f_sp * mel,
    )


def whisper_mel_filterbank(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    """Slaney-normalized triangular mel filterbank [n_mels, n_fft // 2 + 1] in F32."""
    n_freqs = n_fft // 2 + 1
    fftfreqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    mel_f = mel_to_hz_slaney(
        np.linspace(
            hz_to_mel_slaney(np.array(0.0)),
            hz_to_mel_slaney(np.array(sr / 2.0)),
            n_mels + 2,
            dtype=np.float64,
        )
    )
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fftfreqs[None, :]
    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


def whisper_hann_window(win_length: int) -> np.ndarray:
    """Periodic Hann window (torch.hann_window(N, periodic=True)) in F32."""
    n = np.arange(win_length, dtype=np.float64)
    return (0.5 * (1.0 - np.cos(2.0 * np.pi * n / win_length))).astype(np.float32)


class SafeTensors:
    def __init__(self, path: Path):
        self._f = open(path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        (hdr_len,) = struct.unpack_from("<Q", self._mm, 0)
        self.header = json.loads(self._mm[8 : 8 + hdr_len])
        self.header.pop("__metadata__", None)
        self._base = 8 + hdr_len

    def keys(self):
        return self.header.keys()

    def get(self, key: str) -> np.ndarray:
        meta = self.header[key]
        dtype = {"F32": "<f4", "F16": "<f2"}[meta["dtype"]]
        start, end = meta["data_offsets"]
        arr = np.frombuffer(self._mm[self._base + start : self._base + end], dtype=dtype)
        return arr.reshape(meta["shape"]).astype(np.float32, copy=False)

    def close(self):
        self._mm.close()
        self._f.close()


def should_keep_f32(name: str, arr: np.ndarray) -> bool:
    if name in ("enc.pos_emb.weight", "dec.pos_emb.weight", "frontend.mel_filterbank", "frontend.window"):
        return True
    if name.endswith((".bias", "_norm.weight", ".final_norm.weight", ".fddt.weight")):
        return True
    if name.startswith("enc.conv."):
        return True
    return arr.ndim != 2 or arr.shape[-1] % 32 != 0


def encode_tensor(name: str, arr: np.ndarray, quant: str) -> tuple[int, bytes]:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if quant == "f32" or should_keep_f32(name, arr):
        return F32, arr.tobytes()
    if quant == "f16":
        return F16, arr.astype("<f2").tobytes()
    return Q8_0, q8_0(arr)


def ggml_ne(shape: tuple[int, ...]) -> tuple[int, ...]:
    # ggml stores dimensions reversed relative to row-major numpy/PyTorch shapes.
    return tuple(int(d) for d in reversed(shape))


def load_vocab_and_merges(source: Path) -> tuple[list[str], list[int], list[str]]:
    vocab = json.loads((source / "vocab.json").read_text(encoding="utf-8"))
    added = json.loads((source / "added_tokens.json").read_text(encoding="utf-8"))
    size = max(max(vocab.values()), max(added.values())) + 1
    tokens = [""] * size
    for tok, idx in vocab.items():
        tokens[idx] = tok
    for tok, idx in added.items():
        tokens[idx] = tok
    # Control tokens span <|endoftext|> (50257) through <|notimestamps|> (50364).
    tok_types = [TOKEN_CONTROL if 50257 <= i <= 50364 else TOKEN_NORMAL for i in range(size)]
    merges = [
        line.strip()
        for line in (source / "merges.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    return tokens, tok_types, merges


def stack_fddt(st: SafeTensors, prefix: str, used: set[str], d_model: int) -> tuple[np.ndarray, np.ndarray]:
    ws, bs = [], []
    for ch in STNO_ORDER:
        wk = f"{prefix}.{ch}_linear.weight"
        bk = f"{prefix}.{ch}_linear.bias"
        used.add(wk)
        used.add(bk)
        w = st.get(wk)
        b = st.get(bk)
        if w.shape != (d_model,) or b.shape != (d_model,):
            raise ValueError(f"{prefix}.{ch}_linear has shapes {w.shape}, {b.shape}; expected ({d_model},)")
        ws.append(w)
        bs.append(b)
    return np.stack(ws, axis=0), np.stack(bs, axis=0)


def convert(source: Path, out: Path, quant: str, revision: str) -> None:
    cfg = json.loads((source / "config.json").read_text(encoding="utf-8"))
    gen = json.loads((source / "generation_config.json").read_text(encoding="utf-8"))
    pre = json.loads((source / "preprocessor_config.json").read_text(encoding="utf-8"))

    if not cfg.get("use_fddt", False):
        raise ValueError("checkpoint config does not enable FDDT")
    if not cfg.get("fddt_is_diagonal", False) or cfg.get("fddt_bias_only", False):
        raise ValueError("only diagonal affine FDDT checkpoints are supported")
    if not all(cfg.get(f"fddt_use_{c}", False) for c in STNO_ORDER):
        raise ValueError("checkpoint must enable all four STNO channels (silence/target/non_target/overlap)")

    d_model = int(cfg["d_model"])
    enc_layers = int(cfg["encoder_layers"])
    dec_layers = int(cfg["decoder_layers"])
    n_mels = int(cfg["num_mel_bins"])
    n_fft = int(pre["n_fft"])
    hop = int(pre["hop_length"])
    sr = int(pre["sampling_rate"])
    n_samples = int(pre["n_samples"])
    nb_max_frames = int(pre["nb_max_frames"])
    max_src = int(cfg["max_source_positions"])
    apply_n = int(cfg.get("apply_fddt_to_n_layers", -1))
    fddt_layers = enc_layers if apply_n == -1 else apply_n
    use_pre_pos = bool(cfg.get("use_pre_pos_fddt", False))

    tokens, tok_types, merges = load_vocab_and_merges(source)
    vocab_size = int(cfg["vocab_size"])
    if len(tokens) != vocab_size:
        raise ValueError(f"vocabulary length {len(tokens)} != config vocab_size {vocab_size}")

    lang_codes = sorted(k[2:-2] for k in gen["lang_to_id"])
    suppress = [int(x) for x in (gen.get("suppress_tokens") or [])]
    begin_suppress = [int(x) for x in (gen.get("begin_suppress_tokens") or [])]

    file_type = {"f32": 0, "f16": 1, "q8_0": 7}[quant]
    kvs = [
        kv_str("general.architecture", "dicow"),
        kv_str("general.name", "DiCoW v3.3"),
        kv_str("general.basename", "dicow"),
        kv_str("general.author", "BUT Speech@FIT"),
        kv_str("general.organization", "BUT-FIT"),
        kv_str("general.license", LICENSE_ID),
        kv_str("general.license.name", LICENSE_NAME),
        kv_str("general.license.link", LICENSE_LINK),
        kv_str("general.repo_url", REPO_URL),
        kv_u32("general.file_type", file_type),
        kv_arr_str("general.languages", lang_codes),
        kv_str("stt.variant", "dicow-v3.3"),
        kv_bool("stt.capability.lang_detect", True),
        kv_bool("stt.capability.translate", False),
        kv_bool("stt.capability.timestamps", True),
        # DiCoW conditioning metadata
        kv_bool("stt.dicow.use_fddt", True),
        kv_bool("stt.dicow.use_pre_pos_fddt", use_pre_pos),
        kv_bool("stt.dicow.fddt_is_diagonal", True),
        kv_bool("stt.dicow.fddt_bias_only", False),
        kv_u32("stt.dicow.fddt_channels", len(STNO_ORDER)),
        kv_u32("stt.dicow.fddt_layers", fddt_layers),
        kv_u32("stt.dicow.frame_rate_hz", sr // (hop * 2)),
        kv_bool("stt.dicow.allow_eos_at_start", True),
        kv_str("stt.dicow.source_repo", SOURCE_REPO),
        kv_str("stt.dicow.source_revision", revision),
        # Whisper backbone metadata
        kv_u32("stt.whisper.encoder.n_layers", enc_layers),
        kv_u32("stt.whisper.encoder.d_model", d_model),
        kv_u32("stt.whisper.encoder.n_heads", int(cfg["encoder_attention_heads"])),
        kv_u32("stt.whisper.encoder.ffn_dim", int(cfg["encoder_ffn_dim"])),
        kv_u32("stt.whisper.encoder.num_mel_bins", n_mels),
        kv_u32("stt.whisper.encoder.max_source_positions", max_src),
        kv_str("stt.whisper.encoder.activation", cfg["activation_function"]),
        kv_u32("stt.whisper.decoder.n_layers", dec_layers),
        kv_u32("stt.whisper.decoder.d_model", d_model),
        kv_u32("stt.whisper.decoder.n_heads", int(cfg["decoder_attention_heads"])),
        kv_u32("stt.whisper.decoder.ffn_dim", int(cfg["decoder_ffn_dim"])),
        kv_u32("stt.whisper.decoder.max_target_positions", int(cfg["max_target_positions"])),
        kv_u32("stt.whisper.decoder.vocab_size", vocab_size),
        kv_str("stt.whisper.decoder.activation", cfg["activation_function"]),
        kv_bool("stt.whisper.decoder.tie_word_embeddings", True),
        kv_bool("stt.whisper.decoder.scale_embedding", bool(cfg.get("scale_embedding", False))),
        kv_u32("stt.whisper.decoder_start_token_id", int(cfg["decoder_start_token_id"])),
        kv_u32("stt.whisper.no_timestamps_token_id", int(gen["no_timestamps_token_id"])),
        kv_u32("stt.whisper.sot_token_id", int(cfg["decoder_start_token_id"])),
        kv_u32("stt.whisper.transcribe_token_id", int(gen["task_to_id"]["transcribe"])),
        kv_u32("stt.whisper.translate_token_id", int(gen["task_to_id"]["translate"])),
        kv_u32("stt.whisper.prev_sot_token_id", int(gen["prev_sot_token_id"])),
    ]
    if suppress:
        kvs.append(kv_arr_i32("stt.whisper.suppress_tokens", suppress))
    if begin_suppress:
        kvs.append(kv_arr_i32("stt.whisper.begin_suppress_tokens", begin_suppress))
    kvs += [
        kv_str("stt.frontend.type", "mel"),
        kv_u32("stt.frontend.num_mels", n_mels),
        kv_u32("stt.frontend.sample_rate", sr),
        kv_u32("stt.frontend.n_fft", n_fft),
        kv_u32("stt.frontend.win_length", n_fft),
        kv_u32("stt.frontend.hop_length", hop),
        kv_str("stt.frontend.window", "hann_periodic"),
        kv_str("stt.frontend.normalize", "whisper_logmel"),
        kv_f32("stt.frontend.dither", float(pre.get("dither", 0.0))),
        kv_f32("stt.frontend.pre_emphasis", 0.0),
        kv_f32("stt.frontend.f_min", 0.0),
        kv_f32("stt.frontend.f_max", float(sr // 2)),
        kv_str("stt.frontend.pad_mode", "reflect"),
        kv_bool("stt.frontend.center", True),
        kv_str("stt.frontend.mel_norm", "slaney"),
        kv_u32("stt.frontend.chunk_length", int(pre["chunk_length"])),
        kv_u32("stt.frontend.n_samples", n_samples),
        kv_u32("stt.frontend.nb_max_frames", nb_max_frames),
        kv_str("tokenizer.ggml.model", "gpt2"),
        kv_str("tokenizer.ggml.pre", "gpt2"),
        kv_u32("tokenizer.ggml.bos_token_id", int(cfg["bos_token_id"])),
        kv_u32("tokenizer.ggml.eos_token_id", int(cfg["eos_token_id"])),
        kv_u32("tokenizer.ggml.padding_token_id", int(cfg["pad_token_id"])),
        kv_bool("tokenizer.ggml.add_bos_token", False),
        kv_arr_str("tokenizer.ggml.tokens", tokens),
        kv_arr_i32("tokenizer.ggml.token_type", tok_types),
        kv_arr_str("tokenizer.ggml.merges", merges),
    ]

    st = SafeTensors(source / "model.safetensors")
    try:
        used: set[str] = set()
        tensors: list[tuple[str, tuple[int, ...], np.ndarray]] = [
            ("frontend.window", (n_fft,), whisper_hann_window(n_fft)),
            ("frontend.mel_filterbank", (n_mels, n_fft // 2 + 1), whisper_mel_filterbank(sr, n_fft, n_mels)),
        ]

        def take(dst: str, src: str):
            used.add(src)
            arr = st.get(src)
            tensors.append((dst, arr.shape, arr))

        take("enc.conv.0.weight", "model.encoder.conv1.weight")
        take("enc.conv.0.bias", "model.encoder.conv1.bias")
        take("enc.conv.1.weight", "model.encoder.conv2.weight")
        take("enc.conv.1.bias", "model.encoder.conv2.bias")
        take("enc.pos_emb.weight", "model.encoder.embed_positions.weight")
        take("enc.final_norm.weight", "model.encoder.layer_norm.weight")
        take("enc.final_norm.bias", "model.encoder.layer_norm.bias")

        if use_pre_pos:
            fw, fb = stack_fddt(st, "model.encoder.initial_fddt", used, d_model)
            tensors.append(("enc.initial_fddt.weight", fw.shape, fw))
            tensors.append(("enc.initial_fddt.bias", fb.shape, fb))

        for i in range(enc_layers):
            sp = f"model.encoder.layers.{i}"
            dp = f"enc.blocks.{i}"
            if i < fddt_layers:
                fw, fb = stack_fddt(st, f"model.encoder.fddts.{i}", used, d_model)
                tensors.append((f"{dp}.fddt.weight", fw.shape, fw))
                tensors.append((f"{dp}.fddt.bias", fb.shape, fb))
            take(f"{dp}.norm_attn.weight", f"{sp}.self_attn_layer_norm.weight")
            take(f"{dp}.norm_attn.bias", f"{sp}.self_attn_layer_norm.bias")
            for proj in ("q", "k", "v", "out"):
                take(f"{dp}.attn.{proj}.weight", f"{sp}.self_attn.{proj}_proj.weight")
                bk = f"{sp}.self_attn.{proj}_proj.bias"
                if bk in st.header:
                    take(f"{dp}.attn.{proj}.bias", bk)
            take(f"{dp}.norm_ffn.weight", f"{sp}.final_layer_norm.weight")
            take(f"{dp}.norm_ffn.bias", f"{sp}.final_layer_norm.bias")
            take(f"{dp}.ffn.fc1.weight", f"{sp}.fc1.weight")
            take(f"{dp}.ffn.fc1.bias", f"{sp}.fc1.bias")
            take(f"{dp}.ffn.fc2.weight", f"{sp}.fc2.weight")
            take(f"{dp}.ffn.fc2.bias", f"{sp}.fc2.bias")

        take("dec.token_embd.weight", "model.decoder.embed_tokens.weight")
        take("dec.pos_emb.weight", "model.decoder.embed_positions.weight")
        take("dec.final_norm.weight", "model.decoder.layer_norm.weight")
        take("dec.final_norm.bias", "model.decoder.layer_norm.bias")

        for i in range(dec_layers):
            sp = f"model.decoder.layers.{i}"
            dp = f"dec.blocks.{i}"
            take(f"{dp}.norm_self.weight", f"{sp}.self_attn_layer_norm.weight")
            take(f"{dp}.norm_self.bias", f"{sp}.self_attn_layer_norm.bias")
            for proj in ("q", "k", "v", "out"):
                take(f"{dp}.self_attn.{proj}.weight", f"{sp}.self_attn.{proj}_proj.weight")
                bk = f"{sp}.self_attn.{proj}_proj.bias"
                if bk in st.header:
                    take(f"{dp}.self_attn.{proj}.bias", bk)
            take(f"{dp}.norm_cross.weight", f"{sp}.encoder_attn_layer_norm.weight")
            take(f"{dp}.norm_cross.bias", f"{sp}.encoder_attn_layer_norm.bias")
            for proj in ("q", "k", "v", "out"):
                take(f"{dp}.cross_attn.{proj}.weight", f"{sp}.encoder_attn.{proj}_proj.weight")
                bk = f"{sp}.encoder_attn.{proj}_proj.bias"
                if bk in st.header:
                    take(f"{dp}.cross_attn.{proj}.bias", bk)
            take(f"{dp}.norm_ffn.weight", f"{sp}.final_layer_norm.weight")
            take(f"{dp}.norm_ffn.bias", f"{sp}.final_layer_norm.bias")
            take(f"{dp}.ffn.fc1.weight", f"{sp}.fc1.weight")
            take(f"{dp}.ffn.fc1.bias", f"{sp}.fc1.bias")
            take(f"{dp}.ffn.fc2.weight", f"{sp}.fc2.weight")
            take(f"{dp}.ffn.fc2.bias", f"{sp}.fc2.bias")

        skipped = sorted(k for k in st.keys() if k not in used and k.startswith(IGNORED_PREFIXES))
        unmapped = sorted(k for k in st.keys() if k not in used and not k.startswith(IGNORED_PREFIXES))
        if unmapped:
            raise ValueError(f"unmapped tensors in safetensors: {unmapped}")

        encoded: list[tuple[str, tuple[int, ...], int, bytes]] = []
        offset = 0
        infos = bytearray()
        for name, shape, arr in tensors:
            kind, blob = encode_tensor(name, arr, quant)
            ne = ggml_ne(shape)
            infos += pack_str(name) + struct.pack(f"<I{len(ne)}qIQ", len(ne), *ne, kind, offset)
            encoded.append((name, shape, kind, blob))
            offset += len(blob) + (-len(blob) % 32)

        header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(encoded), len(kvs)))
        for item in kvs:
            header += item
        header += infos
        header += bytes(-len(header) % 32)

        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        with open(tmp, "wb") as f:
            f.write(header)
            for _, _, _, blob in encoded:
                f.write(blob)
                pad = -len(blob) % 32
                if pad:
                    f.write(bytes(pad))
        tmp.replace(out)

        sha = hashlib.sha256()
        with open(out, "rb") as f:
            while chunk := f.read(1 << 20):
                sha.update(chunk)
        print(f"file: {out}")
        print(f"quant: {quant}")
        print(f"tensors: {len(encoded)} (skipped CTC head: {len(skipped)})")
        print(f"size: {out.stat().st_size}")
        print(f"sha256: {sha.hexdigest()}")
    finally:
        st.close()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path, help="local directory with DiCoW_v3_3 files")
    parser.add_argument("out", type=Path, help="output GGUF path")
    parser.add_argument("--quant", choices=("q8_0", "f16", "f32"), default="q8_0")
    parser.add_argument("--revision", default=PINNED_REVISION)
    args = parser.parse_args()
    convert(args.source, args.out, args.quant, args.revision)


if __name__ == "__main__":
    main()
