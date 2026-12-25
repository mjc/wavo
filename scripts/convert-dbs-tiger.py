#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.3"]
# ///
"""Convert a `JusperLee/DBS-TIGER-DnR` safetensors checkpoint into an F16 GGUF.

    scripts/convert-dbs-tiger.py SOURCE OUT

SOURCE is a snapshot directory containing `model.safetensors` (and optional `config.json`) from
`JusperLee/DBS-TIGER-DnR` pinned at commit `22da7d4cd3ea63f9365181008bff1c0d2ab6fb2b` (Apache-2.0).
OUT is the destination GGUF file (for example `dbs-tiger-dnr-F16.gguf`).

Writes `general.architecture = "dbs_tiger"` and `stt.dbs_tiger.*` metadata, folds the two router
`BatchNorm2d` layers into their preceding `Conv2d` weights and biases, sums BiLSTM `bias_ih` and
`bias_hh`, keeps 2D/4D linear and conv weights in F16, and keeps norms, biases, PReLU slopes,
depthwise kernels, embeddings, and scalars in F32. Pure numpy + stdlib; no PyTorch dependency.
"""

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

REPO = "JusperLee/DBS-TIGER-DnR"
REVISION = "22da7d4cd3ea63f9365181008bff1c0d2ab6fb2b"

# GGUF types and value tags.
GGML_F32, GGML_F16 = 0, 1
UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY = 4, 5, 6, 7, 8, 9

DEFAULT_CFG = {
    "sample_rate": 44100,
    "n_fft": 2048,
    "hop_length": 512,
    "win_length": 2048,
    "num_sources": 3,
    "embed_dim": 132,
    "hidden_dim": 256,
    "depth": 5,
    "n_iter": 8,
    "n_head": 4,
    "hid_chan": 4,
    "v_head": 33,
    "max_chunks": 32,
    "chunk_samples": 264600,
    "hop_samples": 132300,
    "region_starts": [0, 40, 80, 352],
    "region_ends": [40, 80, 352, 1025],
    "region_energy": [1, 1, 0, 0],
    "stems": ["music", "sfx", "speech"],
}


class Safetensors:
    """Minimal read-only safetensors reader backed by numpy memmap."""

    def __init__(self, path: Path):
        if not path.exists():
            sys.exit(f"missing checkpoint file {path}")
        with open(path, "rb") as f:
            (header_len,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(header_len))
        header.pop("__metadata__", None)
        self.header = header
        self.data = np.memmap(path, np.uint8, "r", offset=8 + header_len)
        self.read: set[str] = set()

    def f32(self, key: str) -> np.ndarray:
        if key not in self.header:
            sys.exit(f"missing tensor {key}")
        self.read.add(key)
        entry = self.header[key]
        dtype = {"F32": "<f4", "F16": "<f2"}.get(entry["dtype"])
        if dtype is None:
            sys.exit(f"{key} has unsupported dtype {entry['dtype']}")
        start, end = entry["data_offsets"]
        arr = np.frombuffer(self.data[start:end], dtype=dtype).reshape(entry["shape"])
        return arr.astype(np.float32, copy=True)

    def optional_f32(self, key: str, default: np.ndarray) -> np.ndarray:
        return self.f32(key) if key in self.header else default.astype(np.float32, copy=True)

    def scalar(self, key: str) -> np.ndarray:
        return self.f32(key).reshape(1)


class Metadata:
    """Ordered GGUF metadata builder."""

    def __init__(self):
        self.kvs: dict[str, bytes] = {}

    def put(self, key: str, kind: int, payload: bytes):
        self.kvs[key] = struct.pack("<I", kind) + payload

    def string(self, key: str, value: str):
        self.put(key, STRING, pack_str(value))

    def uint32(self, key: str, value: int):
        self.put(key, UINT32, struct.pack("<I", value))

    def uint32_array(self, key: str, values: list[int]):
        body = b"".join(struct.pack("<I", int(v)) for v in values)
        self.put(key, ARRAY, struct.pack("<IQ", UINT32, len(values)) + body)

    def string_array(self, key: str, values: list[str]):
        body = b"".join(pack_str(v) for v in values)
        self.put(key, ARRAY, struct.pack("<IQ", STRING, len(values)) + body)


def pack_str(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def fold_conv2d_bn(
    sd: Safetensors,
    conv_prefix: str,
    bn_prefix: str,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Folds `BatchNorm2d` into preceding `Conv2d` weight and bias in F32."""
    w = sd.f32(f"{conv_prefix}.weight")
    b = sd.optional_f32(f"{conv_prefix}.bias", np.zeros(w.shape[0], dtype=np.float32))
    gamma = sd.f32(f"{bn_prefix}.weight")
    beta = sd.f32(f"{bn_prefix}.bias")
    mean = sd.f32(f"{bn_prefix}.running_mean")
    var = sd.f32(f"{bn_prefix}.running_var")
    scale = gamma / np.sqrt(var + np.float32(eps))
    w_folded = w * scale[:, None, None, None]
    b_folded = (b - mean) * scale + beta
    return w_folded.astype(np.float32), b_folded.astype(np.float32)


def is_f16_tensor(name: str, arr: np.ndarray) -> bool:
    """F16 for matrix/conv weights; F32 for norms, biases, PReLU, depthwise kernels, embeddings."""
    if arr.ndim < 2:
        return False
    if (
        ".norm." in name
        or ".gn." in name
        or ".in_norm." in name
        or name.endswith(".bias")
        or ".dw." in name
        or ".local." in name
        or ".gate." in name
        or ".val." in name
        or "band_emb" in name
    ):
        return False
    return True


def write_gguf(path: Path, kv: Metadata, tensors: dict[str, np.ndarray]):
    """Writes a 32-byte-aligned GGUF v3 file with ggml-reversed dimensions."""
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv.kvs)))
    for key, value in kv.kvs.items():
        header += pack_str(key) + value

    plan: list[tuple[np.ndarray, int]] = []
    offset = 0
    for name, arr in tensors.items():
        f16 = is_f16_tensor(name, arr)
        ggml_ty = GGML_F16 if f16 else GGML_F32
        ne = arr.shape[::-1]
        header += pack_str(name) + struct.pack(f"<I{len(ne)}QIQ", len(ne), *ne, ggml_ty, offset)
        nbytes = int(arr.size) * (2 if f16 else 4)
        offset += nbytes + (-nbytes % 32)
        plan.append((arr, ggml_ty))

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header + bytes(-len(header) % 32))
        for arr, ggml_ty in plan:
            dtype = "<f2" if ggml_ty == GGML_F16 else "<f4"
            raw = np.ascontiguousarray(arr, dtype=dtype).tobytes()
            f.write(raw + bytes(-len(raw) % 32))


def load_cfg(source: Path) -> dict:
    cfg = dict(DEFAULT_CFG)
    cfg_path = source / "config.json"
    if cfg_path.exists():
        overrides = json.loads(cfg_path.read_text())
        for key in cfg:
            if key in overrides:
                cfg[key] = overrides[key]
    return cfg


def copy_linear(dst: dict[str, np.ndarray], sd: Safetensors, src: str, name: str):
    w = sd.f32(f"{src}.weight")
    if w.ndim == 4 and w.shape[2:] == (1, 1):
        w = w.reshape(w.shape[0], w.shape[1])
    elif w.ndim == 3 and w.shape[2] == 1:
        w = w.reshape(w.shape[0], w.shape[1])
    dst[f"{name}.weight"] = w
    dst[f"{name}.bias"] = sd.f32(f"{src}.bias")


def copy_glob_ln(dst: dict[str, np.ndarray], sd: Safetensors, src: str, name: str):
    dst[f"{name}.weight"] = sd.f32(f"{src}.weight")
    dst[f"{name}.bias"] = sd.f32(f"{src}.bias")


def copy_dw_norm(dst: dict[str, np.ndarray], sd: Safetensors, src: str, name: str):
    w = sd.f32(f"{src}.dw.weight")
    dst[f"{name}.dw.weight"] = w.reshape(w.shape[0], w.shape[-1])
    dst[f"{name}.dw.bias"] = sd.f32(f"{src}.dw.bias")
    copy_glob_ln(dst, sd, f"{src}.norm", f"{name}.norm")


def copy_ims(dst: dict[str, np.ndarray], sd: Safetensors, src: str, name: str):
    for tag in ("local", "gate", "val"):
        w = sd.f32(f"{src}.{tag}.conv.weight")
        dst[f"{name}.{tag}.weight"] = w.reshape(w.shape[0], 1)
        dst[f"{name}.{tag}.bias"] = sd.f32(f"{src}.{tag}.conv.bias")
        copy_glob_ln(dst, sd, f"{src}.{tag}.norm", f"{name}.{tag}.norm")


def convert(source: Path, out: Path):
    cfg = load_cfg(source)
    sd = Safetensors(source / "model.safetensors")

    d = int(cfg["embed_dim"])
    depth = int(cfg["depth"])
    n_head = int(cfg["n_head"])
    num_sources = int(cfg["num_sources"])
    if d != n_head * int(cfg["v_head"]):
        sys.exit(f"embed_dim {d} != n_head * v_head ({n_head * int(cfg['v_head'])})")
    if num_sources != 3:
        sys.exit(f"expected num_sources=3, got {num_sources}")

    kv = Metadata()
    kv.string("general.architecture", "dbs_tiger")
    kv.string("general.name", "DBS-TIGER-DnR")
    kv.string("general.basename", "dbs-tiger-dnr")
    kv.string("general.author", "JusperLee")
    kv.string("general.license", "apache-2.0")
    kv.string("general.license.name", "Apache License 2.0")
    kv.string("general.repo_url", f"https://huggingface.co/{REPO}")
    kv.string("general.source_revision", REVISION)
    kv.uint32("general.file_type", 1)  # F16 weights

    p = "stt.dbs_tiger"
    for key in (
        "sample_rate",
        "n_fft",
        "hop_length",
        "win_length",
        "num_sources",
        "embed_dim",
        "hidden_dim",
        "depth",
        "n_iter",
        "n_head",
        "hid_chan",
        "v_head",
        "max_chunks",
        "chunk_samples",
        "hop_samples",
    ):
        kv.uint32(f"{p}.{key}", int(cfg[key]))
    kv.uint32_array(f"{p}.region_starts", [int(x) for x in cfg["region_starts"]])
    kv.uint32_array(f"{p}.region_ends", [int(x) for x in cfg["region_ends"]])
    kv.uint32_array(f"{p}.region_energy", [int(x) for x in cfg["region_energy"]])
    kv.string_array(f"{p}.stems", list(cfg["stems"]))

    t: dict[str, np.ndarray] = {}

    # SharedChunkRouterBackbone (BN2d folded into conv1 and conv2).
    t["router.conv1.weight"], t["router.conv1.bias"] = fold_conv2d_bn(
        sd, "router.backbone.conv1", "router.backbone.bn1"
    )
    t["router.conv2.weight"], t["router.conv2.bias"] = fold_conv2d_bn(
        sd, "router.backbone.conv2", "router.backbone.bn2"
    )
    copy_linear(t, sd, "router.backbone.conv3", "router.conv3")
    copy_linear(t, sd, "router.backbone.energy_proj", "router.energy")

    # 1-layer BiLSTM (PyTorch gate order (i, f, g, o), bias_ih + bias_hh).
    for tag, suffix in (("fwd", ""), ("bwd", "_reverse")):
        t[f"router.lstm.{tag}.w_ih"] = sd.f32(f"router.backbone.lstm.weight_ih_l0{suffix}")
        t[f"router.lstm.{tag}.w_hh"] = sd.f32(f"router.backbone.lstm.weight_hh_l0{suffix}")
        t[f"router.lstm.{tag}.bias"] = (
            sd.f32(f"router.backbone.lstm.bias_ih_l0{suffix}")
            + sd.f32(f"router.backbone.lstm.bias_hh_l0{suffix}")
        )

    # SharedBandSimilarityProjection.
    t["router.sim.band_emb"] = sd.f32("router.sim.band_embedding.weight")
    t["router.sim.w_q"] = sd.f32("router.sim.w_q.weight")
    t["router.sim.b_q"] = sd.f32("router.sim.w_q.bias")
    t["router.sim.w_k"] = sd.f32("router.sim.w_k.weight")
    t["router.sim.b_k"] = sd.f32("router.sim.w_k.bias")
    t["router.sim.energy_strength"] = sd.scalar("router.sim.energy_strength")

    # PhysicsChunker.
    copy_glob_ln(t, sd, "router.chunker.gn", "router.chunker.gn")
    copy_linear(t, sd, "router.chunker.proj", "router.chunker.proj")
    t["router.chunker.logit_weight"] = sd.f32("router.chunker.logit_weight")
    t["router.chunker.logit_bias"] = sd.scalar("router.chunker.logit_bias")

    # Separator (weight-shared freq_path and frame_path).
    w_cat = sd.f32("separator.concat_block.conv.weight")
    t["sep.concat.dw.weight"] = w_cat.reshape(d, 1)
    t["sep.concat.dw.bias"] = sd.f32("separator.concat_block.conv.bias")
    t["sep.concat.prelu"] = sd.scalar("separator.concat_block.prelu.weight")

    for path in ("freq", "frame"):
        sp = f"separator.{path}_path"
        dp = f"sep.{path}"
        copy_linear(t, sd, f"{sp}.uconv.proj_in", f"{dp}.uconv.in")
        copy_glob_ln(t, sd, f"{sp}.uconv.in_norm", f"{dp}.uconv.in.norm")
        t[f"{dp}.uconv.in.prelu"] = sd.scalar(f"{sp}.uconv.in_prelu.weight")
        for l in range(depth):
            copy_dw_norm(t, sd, f"{sp}.uconv.spp_dw.{l}", f"{dp}.uconv.spp.{l}")
            copy_ims(t, sd, f"{sp}.uconv.fuse.{l}", f"{dp}.uconv.fuse.{l}")
        for l in range(depth - 1):
            copy_ims(t, sd, f"{sp}.uconv.last_layer.{l}", f"{dp}.uconv.last.{l}")
        copy_linear(t, sd, f"{sp}.uconv.proj_out", f"{dp}.uconv.out")
        copy_glob_ln(t, sd, f"{sp}.uconv.out_norm", f"{dp}.uconv.out.norm")

        copy_glob_ln(t, sd, f"{sp}.attn.in_norm", f"{dp}.attn.in_norm")
        for h in range(n_head):
            copy_linear(t, sd, f"{sp}.attn.heads.{h}.q", f"{dp}.attn.h{h}.q")
            copy_linear(t, sd, f"{sp}.attn.heads.{h}.k", f"{dp}.attn.h{h}.k")
            copy_linear(t, sd, f"{sp}.attn.heads.{h}.v", f"{dp}.attn.h{h}.v")
        copy_linear(t, sd, f"{sp}.attn.out_proj", f"{dp}.attn.out")
        t[f"{dp}.attn.out.prelu"] = sd.scalar(f"{sp}.attn.out_prelu.weight")
        copy_glob_ln(t, sd, f"{sp}.norm", f"{dp}.norm")

    # Dechunker & tiled mask_net (conv2 split into groups=3).
    t["dechunk.ema_logit"] = sd.f32("dechunker.ema_logit")
    w_ref = sd.f32("dechunker.freq_refine.dw.weight")
    t["dechunk.refine.dw.weight"] = w_ref.reshape(d, 3)
    t["dechunk.refine.dw.bias"] = sd.f32("dechunker.freq_refine.dw.bias")
    t["dechunk.refine.prelu"] = sd.scalar("dechunker.freq_refine.prelu.weight")
    copy_linear(t, sd, "dechunker.freq_refine.pw", "dechunk.refine.pw")
    copy_glob_ln(t, sd, "dechunker.freq_refine.norm", "dechunk.refine.norm")
    t["dechunk.mask.prelu1"] = sd.scalar("dechunker.mask_net.prelu1.weight")
    copy_linear(t, sd, "dechunker.mask_net.conv1", "dechunk.mask.conv1")
    t["dechunk.mask.prelu2"] = sd.scalar("dechunker.mask_net.prelu2.weight")
    conv2_w = sd.f32("dechunker.mask_net.conv2.weight")
    if conv2_w.ndim == 3 and conv2_w.shape[2] == 1:
        conv2_w = conv2_w.reshape(conv2_w.shape[0], conv2_w.shape[1])
    conv2_b = sd.f32("dechunker.mask_net.conv2.bias")
    out_per = conv2_w.shape[0] // num_sources
    for s in range(num_sources):
        t[f"dechunk.mask.conv2.g{s}.weight"] = conv2_w[s * out_per : (s + 1) * out_per, :]
        t[f"dechunk.mask.conv2.g{s}.bias"] = conv2_b[s * out_per : (s + 1) * out_per]

    unused = sorted(sd.header.keys() - sd.read)
    if unused:
        sys.exit(f"{len(unused)} checkpoint tensors were not converted, e.g. {unused[:5]}")

    write_gguf(out, kv, t)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path, help="checkpoint snapshot directory")
    parser.add_argument("out", type=Path, help="output GGUF file path")
    args = parser.parse_args()
    convert(args.source, args.out)
    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"file: {args.out}")
    print(f"size: {args.out.stat().st_size}")
    print(f"sha256: {sha}")


if __name__ == "__main__":
    main()
