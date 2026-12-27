#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.3"]
# ///
"""Convert Joris Cosentino's Libri2Mix 16 kHz ConvTasNet to a local Wavo GGUF.

scripts/convert-convtasnet.py pytorch_model.bin convtasnet-f16.gguf
Source https://huggingface.co/JorisCos/ConvTasNet_Libri2Mix_sepclean_16k
CC BY-SA 4.0. The conversion stores matrices in F16 and transposes the synthesis bank.
"""

import argparse
import hashlib
import runpy
import zipfile
from pathlib import Path

import numpy as np

REVISION = "e1ef95ab7a037950f3a606b9a56760cf94701d3d"
SHA256 = "8d97f012f7b2f22bb79cb0d0983a7ba27a52c1796ee3f63cbf25b4d28630adce"
REPO = "JorisCos/ConvTasNet_Libri2Mix_sepclean_16k"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reader = runpy.run_path(str(Path(__file__).with_name("convert-multitalker-parakeet.py")))
    writer = runpy.run_path(str(Path(__file__).with_name("convert-dbs-tiger.py")))
    tensors = {}
    with args.source.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != SHA256:
            parser.error(f"expected {REPO} revision {REVISION}")
        with zipfile.ZipFile(src) as archive:
            with archive.open("archive/data.pkl") as fp:
                state = reader["_CkptUnpickler"](fp).load()["state_dict"]
            for name, t in state.items():
                data = archive.read("archive/data/" + t.storage.key)
                w = np.ndarray(t.size, "<f4", data, t.offset * 4, tuple(i * 4 for i in t.stride))
                if name == "decoder.filterbank._filters":
                    w = w[:, 0, :].T
                elif w.ndim == 3:
                    w = w.reshape(w.shape[0], -1)
                tensors[name] = w
    meta = writer["Metadata"]()
    meta.string("general.architecture", "convtasnet")
    meta.string("general.author", "Joris Cosentino")
    meta.string("general.license", "cc-by-sa-4.0")
    meta.string("general.source.url", f"https://huggingface.co/{REPO}/tree/{REVISION}")
    # Use the Libri2Mix training rate. The checkpoint's model_args carries an 8k default.
    meta.uint32("stt.convtasnet.sample_rate", 16000)
    writer["write_gguf"](args.output, meta, tensors)


if __name__ == "__main__":
    main()
