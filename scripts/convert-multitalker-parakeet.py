#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.3"]
# ///
"""Convert nvidia/multitalker-parakeet-streaming-0.6b-v1 (.nemo) into a Wavo GGUF.

Model attribution & license:
  Source:   https://huggingface.co/nvidia/multitalker-parakeet-streaming-0.6b-v1
  Revision: 8749fc71fd6e2d88ef230159bbf2aea69b524ee1
  File:     multitalker-parakeet-streaming-0.6b-v1.nemo (2,489,825,280 bytes)
  SHA-256:  afaefe89829e201a0ee22c67a715eb5a467bd06c0704cc1579fbfb370fb5be73
  License:  NVIDIA Open Model License (Last Modified: October 24, 2025)
            https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/
  Terms:    Commercially usable; derivative models allowed; NVIDIA claims no ownership of outputs;
            redistributions of the model must include a copy of the license agreement and a Notice
            text file reading "Licensed by NVIDIA Corporation under the NVIDIA Open Model License";
            subject to NVIDIA Trustworthy AI terms; no warranty; indemnity applies.

Usage:
    scripts/convert-multitalker-parakeet.py SOURCE OUT [--quant q8_0|f16|f32] [--revision SHA]

SOURCE is either the downloaded `.nemo` tar archive or an extracted directory containing
`model_config.yaml`, `model_weights.ckpt`, and the `*_tokenizer.vocab` file.

On NixOS, set LD_LIBRARY_PATH to include gcc's lib directory for libstdc++.so.6 if numpy fails
to load.

Tensor layout matches Wavo's canonical Parakeet names (`enc.*`, `pred.*`, `joint.*`), plus
transcribe.cpp's speaker-kernel names (`enc.spk_kernel.0.{0,3}.{weight,bias}` and
`enc.bg_spk_kernel.0.{0,3}.{weight,bias}`). Note that NeMo stores the causal depthwise conv
module's LayerNorm under `conv.batch_norm.{weight,bias}` (no running stats) when
`conv_norm_type: layer_norm`, which this script maps to `enc.blocks.{i}.conv.ln.{weight,bias}`.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import math
import pickle
import struct
import tarfile
import zipfile
from pathlib import Path

import numpy as np

from convert import q8_0

SOURCE_REPO = "nvidia/multitalker-parakeet-streaming-0.6b-v1"
PINNED_REVISION = "8749fc71fd6e2d88ef230159bbf2aea69b524ee1"
PINNED_SHA256 = "afaefe89829e201a0ee22c67a715eb5a467bd06c0704cc1579fbfb370fb5be73"
LICENSE_ID = "other"
LICENSE_NAME = "nvidia-open-model-license"
LICENSE_LINK = (
    "https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/"
)
NOTICE_TEXT = "Licensed by NVIDIA Corporation under the NVIDIA Open Model License"

# GGUF types
UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY = 4, 5, 6, 7, 8, 9
F32, F16, Q8_0 = 0, 1, 8
TOKEN_NORMAL, TOKEN_UNKNOWN = 1, 2

DTYPE_MAP = {
    "FloatStorage": np.float32,
    "HalfStorage": np.float16,
    "DoubleStorage": np.float64,
}


class _Storage:
    def __init__(self, stype: str, key: str, location: str, numel: int):
        self.stype = stype
        self.key = key
        self.location = location
        self.numel = int(numel)


class _TensorDesc:
    def __init__(self, storage: _Storage, offset: int, size: tuple[int, ...], stride: tuple[int, ...]):
        self.storage = storage
        self.offset = int(offset)
        self.size = tuple(int(s) for s in size)
        self.stride = tuple(int(s) for s in stride)


class _CkptUnpickler(pickle.Unpickler):
    """Restricted unpickler accepting only PyTorch tensor metadata (no arbitrary code execution)."""

    def find_class(self, module: str, name: str):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return lambda storage, offset, size, stride, _rg, _hooks, _meta=None: _TensorDesc(
                storage, offset, size, stride
            )
        if module == "torch" and name in DTYPE_MAP:
            return name
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        raise pickle.UnpicklingError(f"disallowed pickle global: {module}.{name}")

    def persistent_load(self, pid):
        if not isinstance(pid, tuple) or len(pid) != 5 or pid[0] != "storage":
            raise pickle.UnpicklingError(f"unexpected persistent_load id: {pid!r}")
        _, stype, key, location, numel = pid
        if stype not in DTYPE_MAP:
            raise pickle.UnpicklingError(f"unsupported storage type: {stype!r}")
        return _Storage(stype, key, location, numel)


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_u32(key: str, val: int) -> bytes:
    return pack_str(key) + struct.pack("<II", UINT32, int(val))


def kv_i32(key: str, val: int) -> bytes:
    return pack_str(key) + struct.pack("<Ii", INT32, int(val))


def kv_f32(key: str, val: float) -> bytes:
    return pack_str(key) + struct.pack("<If", FLOAT32, float(val))


def kv_bool(key: str, val: bool) -> bytes:
    return pack_str(key) + struct.pack("<IB", BOOL, 1 if val else 0)


def kv_str(key: str, val: str) -> bytes:
    return pack_str(key) + struct.pack("<I", STRING) + pack_str(val)


def kv_arr_i32(key: str, vals: list[int]) -> bytes:
    body = struct.pack(f"<IIQ{len(vals)}i", ARRAY, INT32, len(vals), *(int(v) for v in vals))
    return pack_str(key) + body


def kv_arr_f32(key: str, vals: list[float]) -> bytes:
    body = struct.pack(f"<IIQ{len(vals)}f", ARRAY, FLOAT32, len(vals), *(float(v) for v in vals))
    return pack_str(key) + body


def kv_arr_str(key: str, vals: list[str]) -> bytes:
    body = bytearray(struct.pack("<IIQ", ARRAY, STRING, len(vals)))
    for v in vals:
        body += pack_str(v)
    return pack_str(key) + bytes(body)


def _scalar(raw: str):
    s = raw.strip()
    if (s.startswith("'") and s.endswith("'")) or (s.startswith('"') and s.endswith('"')):
        return s[1:-1]
    if s in ("null", "~", "None"):
        return None
    if s == "true":
        return True
    if s == "false":
        return False
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def parse_simple_yaml(text: str) -> dict:
    """Minimal indented YAML parser supporting the subset used by NeMo model_config.yaml."""
    root: dict = {}
    # Stack holds (indent, container, parent_dict, parent_key)
    stack: list[tuple[int, object]] = [(-1, root)]
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        i += 1
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        if stripped.startswith("- "):
            while len(stack) > 1 and (
                indent < stack[-1][0]
                or (indent == stack[-1][0] and not isinstance(stack[-1][1], list))
            ):
                stack.pop()
            parent = stack[-1][1]
            if not isinstance(parent, list):
                raise ValueError(f"unexpected YAML list item at line {i}: {line!r}")
            item = stripped[2:].strip()
            if item.startswith("- "):
                sub = [_scalar(item[2:])]
                parent.append(sub)
                stack.append((indent + 2, sub))
            else:
                parent.append(_scalar(item))
            continue
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if ":" not in stripped:
            raise ValueError(f"unexpected YAML line {i}: {line!r}")
        key, rest = stripped.split(":", 1)
        key = key.strip()
        rest = rest.strip()
        if not isinstance(parent, dict):
            raise ValueError(f"unexpected YAML mapping entry at line {i}: {line!r}")
        if rest == "":
            # Peek next non-empty line to determine dict vs list
            container: object = {}
            for nxt in lines[i:]:
                ns = nxt.strip()
                if not ns or ns.startswith("#"):
                    continue
                if ns.startswith("- "):
                    container = []
                break
            parent[key] = container
            stack.append((indent, container))
        else:
            parent[key] = _scalar(rest)
    return root


def _read_tensor(zf: zipfile.ZipFile, prefix: str, desc: _TensorDesc) -> np.ndarray:
    dtype = np.dtype(DTYPE_MAP[desc.storage.stype]).newbyteorder("<")
    data = zf.read(f"{prefix}data/{desc.storage.key}")
    storage = np.frombuffer(data, dtype=dtype)
    if storage.size != desc.storage.numel:
        raise ValueError(
            f"storage {desc.storage.key} has {storage.size} elems, expected {desc.storage.numel}"
        )
    count = math.prod(desc.size) if desc.size else 1
    expected_stride = []
    acc = 1
    for dim in reversed(desc.size):
        expected_stride.append(acc)
        acc *= dim
    expected_stride.reverse()
    contiguous = all(d <= 1 or s == e for d, s, e in zip(desc.size, desc.stride, expected_stride))
    if not contiguous:
        raise ValueError(f"non-contiguous tensor {desc.storage.key}: size={desc.size} stride={desc.stride}")
    end = desc.offset + count
    if desc.offset < 0 or end > storage.size:
        raise ValueError(f"tensor slice [{desc.offset}:{end}] out of bounds for {storage.size}")
    return storage[desc.offset : end].reshape(desc.size).astype(np.float32, copy=False)


def slaney_filterbank_wavo(sr: int = 16000, n_fft: int = 512, n_mels: int = 128) -> np.ndarray:
    """Matches src/parakeet/frontend.rs::slaney_filterbank()."""
    fsp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / fsp
    log_step = math.log(6.4) / 27.0

    def hz_to_mel(hz: float) -> float:
        return hz / fsp if hz < min_log_hz else min_log_mel + math.log(hz / min_log_hz) / log_step

    def mel_to_hz(mel: float) -> float:
        return mel * fsp if mel < min_log_mel else min_log_hz * math.exp(log_step * (mel - min_log_mel))

    mel_max = hz_to_mel(8000.0)
    hz = [mel_to_hz(mel_max * m / (n_mels + 1)) for m in range(n_mels + 2)]
    bins = n_fft // 2 + 1
    out = np.zeros((n_mels, bins), dtype=np.float32)
    for m in range(n_mels):
        enorm = 2.0 / (hz[m + 2] - hz[m])
        for k in range(bins):
            f = sr * k / n_fft
            lower = (f - hz[m]) / (hz[m + 1] - hz[m])
            upper = (hz[m + 2] - f) / (hz[m + 2] - hz[m + 1])
            out[m, k] = max(0.0, min(lower, upper)) * enorm
    return out


def wavo_hann_window(win_length: int = 400) -> np.ndarray:
    """Matches src/parakeet/frontend.rs symmetric Hann window."""
    k = np.arange(win_length, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * k / (win_length - 1))).astype(np.float32)


def ggml_ne(shape: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(reversed(shape))


def should_keep_f32(name: str, shape: tuple[int, ...]) -> bool:
    if len(shape) < 2:
        return True
    if name.startswith("enc.pre_encode.conv."):
        return True
    if ".conv.depthwise." in name or ".pos_bias_" in name:
        return True
    if ".norm_" in name or ".conv.ln." in name:
        return True
    return False


def encode_tensor(name: str, arr: np.ndarray, quant: str) -> tuple[int, bytes]:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if quant == "f32" or should_keep_f32(name, arr.shape):
        return F32, arr.astype("<f4", copy=False).tobytes()
    ne0 = arr.shape[-1]
    if quant == "q8_0" and ne0 % 32 == 0:
        return Q8_0, q8_0(arr)
    return F16, arr.astype("<f2", copy=False).tobytes()


def validate_config(cfg: dict) -> dict:
    pre = cfg["preprocessor"]
    enc = cfg["encoder"]
    dec = cfg["decoder"]
    jnt = cfg["joint"]
    checks = [
        ("preprocessor.sample_rate", pre["sample_rate"], 16000),
        ("preprocessor.normalize", pre["normalize"], "NA"),
        ("preprocessor.features", pre["features"], 128),
        ("preprocessor.n_fft", pre["n_fft"], 512),
        ("preprocessor.window", pre["window"], "hann"),
        ("preprocessor.window_size", pre["window_size"], 0.025),
        ("preprocessor.window_stride", pre["window_stride"], 0.01),
        ("encoder.subsampling", enc["subsampling"], "dw_striding"),
        ("encoder.subsampling_factor", enc["subsampling_factor"], 8),
        ("encoder.causal_downsampling", enc["causal_downsampling"], True),
        ("encoder.use_bias", enc["use_bias"], False),
        ("encoder.xscaling", enc["xscaling"], False),
        ("encoder.self_attention_model", enc["self_attention_model"], "rel_pos"),
        ("encoder.att_context_style", enc["att_context_style"], "chunked_limited"),
        ("encoder.conv_norm_type", enc["conv_norm_type"], "layer_norm"),
        ("encoder.conv_context_size", enc["conv_context_size"], "causal"),
        ("spk_kernel_type", cfg["spk_kernel_type"], "ff"),
        ("spk_kernel_layers", cfg["spk_kernel_layers"], [0]),
        ("add_bg_spk_kernel", cfg["add_bg_spk_kernel"], True),
        ("joint.jointnet.activation", jnt["jointnet"]["activation"], "relu"),
        ("decoder.vocab_size", dec["vocab_size"], jnt["num_classes"]),
    ]
    for key, got, want in checks:
        if got != want:
            raise ValueError(f"unsupported config {key}={got!r}, expected {want!r}")
    return {
        "n_layers": int(enc["n_layers"]),
        "d_model": int(enc["d_model"]),
        "n_heads": int(enc["n_heads"]),
        "d_ff": int(enc["d_model"]) * int(enc["ff_expansion_factor"]),
        "conv_kernel": int(enc["conv_kernel_size"]),
        "subsampling_factor": int(enc["subsampling_factor"]),
        "subsampling_channels": int(enc["subsampling_conv_channels"]),
        "pos_emb_max_len": int(enc["pos_emb_max_len"]),
        "att_context_size": [[int(a), int(b)] for a, b in enc["att_context_size"]],
        "pred_hidden": int(dec["prednet"]["pred_hidden"]),
        "pred_layers": int(dec["prednet"]["pred_rnn_layers"]),
        "vocab": int(jnt["num_classes"]),
        "joint_hidden": int(jnt["jointnet"]["joint_hidden"]),
        "max_symbols": int(cfg["decoding"]["greedy"]["max_symbols"]),
        "dither": float(pre["dither"]),
        "spk_kernel_layers": [int(x) for x in cfg["spk_kernel_layers"]],
        "num_speakers": int(cfg["model_defaults"]["num_speakers"]),
    }


def load_source(source: Path):
    if source.is_dir():
        cfg_text = (source / "model_config.yaml").read_text("utf-8")
        vocabs = sorted(source.glob("*_tokenizer.vocab"))
        if len(vocabs) != 1:
            raise ValueError(f"expected 1 *_tokenizer.vocab in {source}, found {len(vocabs)}")
        vocab_text = vocabs[0].read_text("utf-8")
        ckpt_path = source / "model_weights.ckpt"
        return cfg_text, vocab_text, ckpt_path, None

    tf = tarfile.open(source, "r")
    cfg_text = tf.extractfile("model_config.yaml").read().decode("utf-8")
    vocab_members = [m for m in tf.getmembers() if m.name.endswith("_tokenizer.vocab")]
    if len(vocab_members) != 1:
        tf.close()
        raise ValueError(f"expected 1 *_tokenizer.vocab in {source}, found {len(vocab_members)}")
    vocab_text = tf.extractfile(vocab_members[0]).read().decode("utf-8")
    ckpt_file = tf.extractfile("model_weights.ckpt")
    return cfg_text, vocab_text, ckpt_file, tf


def convert(source: Path, out: Path, quant: str, revision: str) -> None:
    cfg_text, vocab_text, ckpt_obj, tf = load_source(source)
    try:
        cfg = parse_simple_yaml(cfg_text)
        hp = validate_config(cfg)

        tokens: list[str] = []
        scores: list[float] = []
        types: list[int] = []
        for idx, line in enumerate(vocab_text.splitlines()):
            piece, score = line.split("\t", 1)
            tokens.append(piece)
            scores.append(float(score))
            types.append(TOKEN_UNKNOWN if idx == 0 and piece == "<unk>" else TOKEN_NORMAL)
        if len(tokens) != hp["vocab"]:
            raise ValueError(f"tokenizer.vocab has {len(tokens)} entries, expected {hp['vocab']}")
        blank_id = hp["vocab"]
        classes = hp["vocab"] + 1
        # Append blank token slot to keep tokenizer arrays aligned with predictor/joint classes
        tokens.append("<blk>")
        scores.append(0.0)
        types.append(TOKEN_UNKNOWN)

        with zipfile.ZipFile(ckpt_obj) as zf:
            pkl_names = [n for n in zf.namelist() if n.endswith("data.pkl")]
            if len(pkl_names) != 1:
                raise ValueError(f"expected 1 data.pkl in checkpoint, found {pkl_names}")
            pkl_name = pkl_names[0]
            prefix = pkl_name[: -len("data.pkl")]
            sd = _CkptUnpickler(zf.open(pkl_name)).load()

            # Check NeMo bundled frontend tables against Wavo's analytical frontend
            win_nemo = _read_tensor(zf, prefix, sd["preprocessor.featurizer.window"])
            fb_nemo = _read_tensor(zf, prefix, sd["preprocessor.featurizer.fb"]).squeeze(0)
            win_diff = float(np.max(np.abs(win_nemo - wavo_hann_window(400))))
            fb_diff = float(np.max(np.abs(fb_nemo - slaney_filterbank_wavo(16000, 512, 128))))
            print(f"frontend check vs Wavo: window max_abs={win_diff:.3e}, fb max_abs={fb_diff:.3e}")

            used: set[str] = {"preprocessor.featurizer.window", "preprocessor.featurizer.fb"}
            tensors: list[tuple[str, tuple[int, ...], np.ndarray]] = []

            def take(dst: str, src: str) -> None:
                if src not in sd:
                    raise KeyError(f"missing checkpoint tensor: {src}")
                used.add(src)
                arr = _read_tensor(zf, prefix, sd[src])
                tensors.append((dst, arr.shape, arr))

            # Pre-encode subsampling (CausalConv2D, 128 -> 65 -> 33 -> 17 -> 4352 -> 1024)
            for idx in (0, 2, 3, 5, 6):
                take(f"enc.pre_encode.conv.{idx}.weight", f"encoder.pre_encode.conv.{idx}.weight")
                take(f"enc.pre_encode.conv.{idx}.bias", f"encoder.pre_encode.conv.{idx}.bias")
            take("enc.pre_encode.out.weight", "encoder.pre_encode.out.weight")
            take("enc.pre_encode.out.bias", "encoder.pre_encode.out.bias")

            # Speaker kernels at layer 0 (target + background)
            for layer in hp["spk_kernel_layers"]:
                for slot in (0, 3):
                    take(f"enc.spk_kernel.{layer}.{slot}.weight", f"spk_kernels.{layer}.{slot}.weight")
                    take(f"enc.spk_kernel.{layer}.{slot}.bias", f"spk_kernels.{layer}.{slot}.bias")
                    take(
                        f"enc.bg_spk_kernel.{layer}.{slot}.weight",
                        f"bg_spk_kernels.{layer}.{slot}.weight",
                    )
                    take(
                        f"enc.bg_spk_kernel.{layer}.{slot}.bias",
                        f"bg_spk_kernels.{layer}.{slot}.bias",
                    )

            # FastConformer blocks (24 layers, causal depthwise conv, layer_norm conv norm, no bias)
            for i in range(hp["n_layers"]):
                sp = f"encoder.layers.{i}"
                dp = f"enc.blocks.{i}"
                take(f"{dp}.norm_ff1.weight", f"{sp}.norm_feed_forward1.weight")
                take(f"{dp}.norm_ff1.bias", f"{sp}.norm_feed_forward1.bias")
                take(f"{dp}.ff1.linear1.weight", f"{sp}.feed_forward1.linear1.weight")
                take(f"{dp}.ff1.linear2.weight", f"{sp}.feed_forward1.linear2.weight")
                take(f"{dp}.norm_attn.weight", f"{sp}.norm_self_att.weight")
                take(f"{dp}.norm_attn.bias", f"{sp}.norm_self_att.bias")
                for proj in ("q", "k", "v", "out", "pos"):
                    take(f"{dp}.attn.linear_{proj}.weight", f"{sp}.self_attn.linear_{proj}.weight")
                take(f"{dp}.attn.pos_bias_u", f"{sp}.self_attn.pos_bias_u")
                take(f"{dp}.attn.pos_bias_v", f"{sp}.self_attn.pos_bias_v")
                take(f"{dp}.norm_conv.weight", f"{sp}.norm_conv.weight")
                take(f"{dp}.norm_conv.bias", f"{sp}.norm_conv.bias")
                take(f"{dp}.conv.pointwise1.weight", f"{sp}.conv.pointwise_conv1.weight")
                take(f"{dp}.conv.depthwise.weight", f"{sp}.conv.depthwise_conv.weight")
                take(f"{dp}.conv.ln.weight", f"{sp}.conv.batch_norm.weight")
                take(f"{dp}.conv.ln.bias", f"{sp}.conv.batch_norm.bias")
                take(f"{dp}.conv.pointwise2.weight", f"{sp}.conv.pointwise_conv2.weight")
                take(f"{dp}.norm_ff2.weight", f"{sp}.norm_feed_forward2.weight")
                take(f"{dp}.norm_ff2.bias", f"{sp}.norm_feed_forward2.bias")
                take(f"{dp}.ff2.linear1.weight", f"{sp}.feed_forward2.linear1.weight")
                take(f"{dp}.ff2.linear2.weight", f"{sp}.feed_forward2.linear2.weight")
                take(f"{dp}.norm_out.weight", f"{sp}.norm_out.weight")
                take(f"{dp}.norm_out.bias", f"{sp}.norm_out.bias")

            # RNN-T predictor (2-layer LSTM, collapse bias_ih + bias_hh)
            take("pred.embed.weight", "decoder.prediction.embed.weight")
            for l in range(hp["pred_layers"]):
                take(f"pred.lstm.{l}.Wx", f"decoder.prediction.dec_rnn.lstm.weight_ih_l{l}")
                take(f"pred.lstm.{l}.Wh", f"decoder.prediction.dec_rnn.lstm.weight_hh_l{l}")
                bk_ih = f"decoder.prediction.dec_rnn.lstm.bias_ih_l{l}"
                bk_hh = f"decoder.prediction.dec_rnn.lstm.bias_hh_l{l}"
                used.add(bk_ih)
                used.add(bk_hh)
                bias = _read_tensor(zf, prefix, sd[bk_ih]) + _read_tensor(zf, prefix, sd[bk_hh])
                tensors.append((f"pred.lstm.{l}.bias", bias.shape, bias))

            # RNN-T joint (no duration logits)
            take("joint.enc.weight", "joint.enc.weight")
            take("joint.enc.bias", "joint.enc.bias")
            take("joint.pred.weight", "joint.pred.weight")
            take("joint.pred.bias", "joint.pred.bias")
            take("joint.out.weight", "joint.joint_net.2.weight")
            take("joint.out.bias", "joint.joint_net.2.bias")

            unmapped = sorted(k for k in sd if k not in used)
            if unmapped:
                raise ValueError(f"unmapped checkpoint tensors: {unmapped}")

        choices_flat = [v for pair in hp["att_context_size"] for v in pair]
        att_left, att_right = hp["att_context_size"][0]
        file_type = {"f32": 0, "f16": 1, "q8_0": 7}[quant]
        kvs = [
            kv_str("general.architecture", "parakeet"),
            kv_str("general.name", "Multitalker Parakeet Streaming EN 0.6B v1"),
            kv_str("general.license", LICENSE_ID),
            kv_str("general.license.name", LICENSE_NAME),
            kv_str("general.license.link", LICENSE_LINK),
            kv_str("general.source.repo", SOURCE_REPO),
            kv_str("general.source.revision", revision),
            kv_str("general.source.sha256", PINNED_SHA256),
            kv_str("general.notice", NOTICE_TEXT),
            kv_u32("general.file_type", file_type),
            kv_str("stt.variant", "multitalker-parakeet-streaming-0.6b-v1"),
            kv_str("stt.parakeet.head_kind", "rnnt"),
            kv_u32("stt.parakeet.encoder.n_layers", hp["n_layers"]),
            kv_u32("stt.parakeet.encoder.d_model", hp["d_model"]),
            kv_u32("stt.parakeet.encoder.n_heads", hp["n_heads"]),
            kv_u32("stt.parakeet.encoder.d_ff", hp["d_ff"]),
            kv_u32("stt.parakeet.encoder.conv_kernel", hp["conv_kernel"]),
            kv_u32("stt.parakeet.encoder.subsampling_factor", hp["subsampling_factor"]),
            kv_u32("stt.parakeet.encoder.subsampling_channels", hp["subsampling_channels"]),
            kv_u32("stt.parakeet.encoder.pos_emb_max_len", hp["pos_emb_max_len"]),
            kv_bool("stt.parakeet.encoder.use_bias", False),
            kv_bool("stt.parakeet.encoder.xscaling", False),
            kv_bool("stt.parakeet.encoder.causal_downsampling", True),
            kv_str("stt.parakeet.encoder.conv_norm_type", "layer_norm"),
            kv_i32("stt.parakeet.encoder.conv_context_left", hp["conv_kernel"] - 1),
            kv_i32("stt.parakeet.encoder.conv_context_right", 0),
            kv_str("stt.parakeet.encoder.att_context_style", "chunked_limited"),
            kv_i32("stt.parakeet.encoder.att_context_left", att_left),
            kv_i32("stt.parakeet.encoder.att_context_right", att_right),
            kv_arr_i32("stt.parakeet.encoder.att_context_size_choices", choices_flat),
            kv_u32("stt.parakeet.encoder.pre_encode_cache_size", hp["subsampling_factor"] + 1),
            kv_u32("stt.parakeet.encoder.drop_extra_pre_encoded", 2),
            kv_arr_i32("stt.parakeet.spk_kernel_layers", hp["spk_kernel_layers"]),
            kv_bool("stt.parakeet.add_bg_spk_kernel", True),
            kv_str("stt.parakeet.spk_kernel_type", "ff"),
            kv_u32("stt.parakeet.num_speakers", hp["num_speakers"]),
            kv_u32("stt.parakeet.predictor.hidden", hp["pred_hidden"]),
            kv_u32("stt.parakeet.predictor.n_layers", hp["pred_layers"]),
            kv_u32("stt.parakeet.predictor.vocab", classes),
            kv_u32("stt.parakeet.joint.hidden", hp["joint_hidden"]),
            kv_u32("stt.parakeet.joint.num_extra_outputs", 0),
            kv_str("stt.parakeet.joint.activation", "relu"),
            kv_u32("stt.parakeet.rnnt.max_symbols", hp["max_symbols"]),
            kv_str("stt.frontend.type", "mel"),
            kv_u32("stt.frontend.num_mels", 128),
            kv_u32("stt.frontend.sample_rate", 16000),
            kv_u32("stt.frontend.n_fft", 512),
            kv_u32("stt.frontend.win_length", 400),
            kv_u32("stt.frontend.hop_length", 160),
            kv_str("stt.frontend.window", "hann"),
            kv_str("stt.frontend.normalize", "none"),
            kv_f32("stt.frontend.dither", hp["dither"]),
            kv_f32("stt.frontend.pre_emphasis", 0.97),
            kv_f32("stt.frontend.f_min", 0.0),
            kv_f32("stt.frontend.f_max", 8000.0),
            kv_str("tokenizer.ggml.model", "bpe"),
            kv_arr_str("tokenizer.ggml.tokens", tokens),
            kv_arr_f32("tokenizer.ggml.scores", scores),
            kv_arr_i32("tokenizer.ggml.token_type", types),
            kv_u32("tokenizer.ggml.unknown_token_id", 0),
            kv_u32("tokenizer.ggml.blank_token_id", blank_id),
        ]

        encoded: list[tuple[str, int, bytes]] = []
        offset = 0
        infos = bytearray()
        for name, shape, arr in tensors:
            kind, blob = encode_tensor(name, arr, quant)
            ne = ggml_ne(shape)
            infos += pack_str(name) + struct.pack(f"<I{len(ne)}qIQ", len(ne), *ne, kind, offset)
            encoded.append((name, kind, blob))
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
            for _, _, blob in encoded:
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
        print(f"tensors: {len(encoded)} (spk_kernel_layers={hp['spk_kernel_layers']})")
        print(f"size: {out.stat().st_size}")
        print(f"sha256: {sha.hexdigest()}")
    finally:
        if tf is not None:
            tf.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path, help="path to .nemo archive or extracted directory")
    parser.add_argument("out", type=Path, help="output GGUF path")
    parser.add_argument("--quant", choices=("q8_0", "f16", "f32"), default="q8_0")
    parser.add_argument("--revision", default=PINNED_REVISION)
    args = parser.parse_args()
    convert(args.source, args.out, args.quant, args.revision)


if __name__ == "__main__":
    main()
