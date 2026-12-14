"""Reconstruct layer 3 routes and equal-format weights for the Android split probe."""
import argparse
import json
from pathlib import Path

import numpy as np
from weight_variants import activation, GGMLQuantizationType, quantize
from gguf import GGUFReader, dequantize


def prepare(models, inputs, out):
    out.mkdir(parents=True, exist_ok=True)
    tensors = {t.name: t for p in sorted(models.glob("*.gguf"))
               for t in GGUFReader(str(p)).tensors if t.name.startswith("blk.3.ffn_")}
    router = tensors["blk.3.ffn_gate_inp.weight"].data
    manifest = []
    for row in (0, 8, 16, 24):
        x = np.load(inputs)["layer3"][row]
        logits = router @ x
        ids = np.argsort(-logits, kind="stable")[:8]
        if 158 not in ids:
            raise ValueError("Route disagrees with captured expert")
        weights = np.exp(logits[ids] - logits[ids[0]])
        weights /= weights.sum()
        ref = np.zeros(2048, dtype=np.float32)
        with (out / f"row{row}.bin").open("wb") as f:
            f.write(x.tobytes())
            f.write(weights.tobytes())
            for i, expert in enumerate(ids):
                matrices = []
                for family in ("gate", "up", "down"):
                    t = tensors[f"blk.3.ffn_{family}_exps.weight"]
                    raw = quantize(dequantize(t.data[expert], t.tensor_type), GGMLQuantizationType.Q4_0)
                    f.write(raw.tobytes())
                    matrices.append(dequantize(raw, GGMLQuantizationType.Q4_0))
                gate, up, down = matrices
                ref += weights[i] * (down @ activation(x, gate, up))
            if not np.isfinite(ref).all() or np.linalg.norm(ref) == 0:
                raise ValueError("Invalid reference")
            f.write(ref.tobytes())
        manifest.append(dict(row=row, experts=ids.tolist(), weights=weights.tolist()))
    (out / "routes.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "inputs", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    prepare(a.models, a.inputs, a.output)
