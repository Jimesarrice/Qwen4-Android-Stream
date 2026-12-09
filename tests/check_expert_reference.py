"""Compare the routed FFN output with FP32 arithmetic on the original BF16 weights."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np


def bf16(path):
    return (np.fromfile(path, "<u2").astype("<u4") << 16).view("<f4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--adb", default="adb")
    args = parser.parse_args()
    meta = json.loads((args.input / "sample.json").read_text(encoding="utf8"))
    rows = []
    for case in meta["layers"]:
        layer, width = case["layer"], case["hits"]
        prefix = f"layer{layer}"
        x = np.fromfile(args.input / (prefix + ".input"), "<f4").reshape(width, 2048)
        gate, up = np.split(bf16(args.input / (prefix + ".gate_up_proj")).reshape(1024, 2048), 2)
        down = bf16(args.input / (prefix + ".down_proj")).reshape(2048, 512)
        g = x @ gate.T
        ref = ((g / (1 + np.exp(-g))) * (x @ up.T)) @ down.T
        for backend in ("CPU", "HTP0", "CPU-IQ"):
            file = f"/data/local/tmp/q4-expert-dec09/{prefix}.{backend}.{width}.hot"
            raw = subprocess.check_output([args.adb, "exec-out", "cat", file])
            y = np.frombuffer(raw, "<f4").reshape(ref.shape)
            if not np.isfinite(y).all():
                raise ValueError(f"Nonfinite output from {backend}")
            rows.append(dict(layer=layer, expert=case["expert"], width=width, backend=backend,
                             relative_l2=float(np.linalg.norm(y-ref)/np.linalg.norm(ref)),
                             cosine=float(np.sum(y*ref)/(np.linalg.norm(y)*np.linalg.norm(ref)))))
    args.output.write_text(json.dumps(rows, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
