"""Prepare routed BF16 slices for the standalone Qwen4 expert probe."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
from urllib.request import Request, urlopen

import numpy as np

REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
BASE = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{REV}/"


def span(filename, start, size):
    end = start + size - 1
    url = BASE + filename + f"?probe_range={start}-{end}"
    with urlopen(Request(url, headers={"Range": f"bytes={start}-{end}"}), timeout=60) as r:
        if r.status != 206 or not r.headers["Content-Range"].startswith(f"bytes {start}-{end}/"):
            raise ValueError("Server did not honor requested tensor range")
        data = r.read(size + 1)
    if len(data) != size:
        raise ValueError("Short tensor range")
    return data


def prepare(src, out):
    out.mkdir(parents=True, exist_ok=True)
    with urlopen(BASE + "model.safetensors.index.json", timeout=30) as f:
        index = json.load(f)["weight_map"]
    meta = {"revision": REV, "layers": []}
    for layer in (0, 8):
        ids = np.fromfile(src / f"layer{layer}.ids", "<i4").reshape(128, 8)
        x = np.fromfile(src / f"layer{layer}.f32", "<f4").reshape(128, 2048)
        if np.any(ids < 0) or np.any(ids >= 256) or not np.isfinite(x).all():
            raise ValueError("Invalid captured routes or activation")
        freq = np.bincount(ids.ravel(), minlength=256)
        expert = int(freq.argmax())
        rows = np.flatnonzero((ids == expert).any(axis=1))
        x[rows].tofile(out / f"layer{layer}.input")
        info = dict(layer=layer, expert=expert, hits=len(rows), rows=rows.tolist(),
                    route_counts=freq.tolist(), weights={})
        for family, shape in [("gate_up_proj", [256, 1024, 2048]), ("down_proj", [256, 2048, 512])]:
            name = f"model.language_model.layers.{layer}.mlp.experts.{family}"
            shard = index[name]
            size, = struct.unpack("<Q", span(shard, 0, 8))
            if size > 16 << 20: raise ValueError("Invalid safetensors header")
            rec = json.loads(span(shard, 8, size))[name]
            assert rec["dtype"] == "BF16" and rec["shape"] == shape
            stride = 2 * shape[1] * shape[2]
            begin, end = rec["data_offsets"]
            assert end - begin == 256 * stride
            data = span(shard, 8 + size + begin + expert * stride, stride)
            (out / f"layer{layer}.{family}").write_bytes(data)
            info["weights"][family] = hashlib.sha256(data).hexdigest()
        meta["layers"].append(info)
    (out / "sample.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.capture, args.output)
