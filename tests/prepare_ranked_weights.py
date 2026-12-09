"""Prepare two full-width Q4_0 decode-ranked sidecars from pinned BF16 tensors."""
import argparse
import hashlib
import json
import struct
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from prepare_expert_probe import BASE, REV, span
from weight_variants import GGMLQuantizationType, quantize
from gguf import dequantize


def prepare(rank, output):
    selected = json.loads(rank.read_text())["cases"]["top_2"]["experts"]
    output.mkdir(parents=True, exist_ok=True)
    with urlopen(BASE + "model.safetensors.index.json", timeout=30) as response:
        shards = json.load(response)["weight_map"]
    manifest = {"revision": REV, "experts": []}
    for layer, expert in selected:
        info = {"layer": layer, "expert": expert, "bf16_sha256": {}, "q4_sha256": {}, "weight_relative_l2": {}}
        for family, shape in (("gate_up_proj", (256, 1024, 2048)), ("down_proj", (256, 2048, 512))):
            name = f"model.language_model.layers.{layer}.mlp.experts.{family}"
            shard = shards[name]
            header_size, = struct.unpack("<Q", span(shard, 0, 8))
            if header_size > 16 << 20:
                raise ValueError("Unexpected shard header size")
            tensor = json.loads(span(shard, 8, header_size))[name]
            begin, end = tensor["data_offsets"]
            stride = 2 * shape[1] * shape[2]
            if tuple(tensor["shape"]) != shape or tensor["dtype"] != "BF16" or end-begin != 256*stride:
                raise ValueError(f"Unexpected tensor layout for {name}")
            data = span(shard, 8 + header_size + begin + expert*stride, stride)
            info["bf16_sha256"][family] = hashlib.sha256(data).hexdigest()
            matrix = (np.frombuffer(data, "<u2").astype("<u4") << 16).view("<f4").reshape(shape[1:])
            parts = enumerate(np.split(matrix, 2)) if family == "gate_up_proj" else [(2, matrix)]
            for index, part in parts:
                packed = quantize(part, GGMLQuantizationType.Q4_0)
                blob = packed.tobytes()
                if len(blob) != 589824:
                    raise ValueError("Unexpected Q4_0 payload")
                filename = f"layer{layer}.expert{expert}.q{index}"
                restored = dequantize(packed, GGMLQuantizationType.Q4_0)
                info["weight_relative_l2"][filename] = float(np.linalg.norm(restored-part) / np.linalg.norm(part))
                (output / filename).write_bytes(blob)
                info["q4_sha256"][filename] = hashlib.sha256(blob).hexdigest()
        manifest["experts"].append(info)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rank", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.rank, args.output)
