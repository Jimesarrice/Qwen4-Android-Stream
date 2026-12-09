"""Replay 32 changing decode activations per expert and verify fresh/reused graph outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import numpy as np


def replay(adb, device, output):
    def fetch(file):
        return subprocess.check_output([adb, "exec-out", "cat", device + "/weights/" + file])

    rows = 32
    trials, checks, inputs = [], [], {}
    for layer in (3, 18):
        prefix = f"layer{layer}"
        raw = fetch(prefix + ".f32")
        x = np.frombuffer(raw, "<f4").reshape(rows, 2048)
        if not np.isfinite(x).all() or len(np.unique(x, axis=0)) != rows:
            raise ValueError(f"Invalid captured activations in {prefix}")
        inputs[prefix] = x
        observed = {}
        for order, sequence in enumerate((("CPU", "HTP0"), ("HTP0", "CPU"))):
            for backend in sequence:
                cmd = (f"cd {shlex.quote(device)} && export LD_LIBRARY_PATH=$PWD ADSP_LIBRARY_PATH=$PWD/npu "
                       f"GGML_HEXAGON_DEVICES=HTP0 && ./q4-expert-probe weights {layer} {backend} {rows} paired")
                proc = subprocess.run([adb, "shell", "-T", cmd], capture_output=True)
                if proc.returncode:
                    raise RuntimeError((proc.stdout + proc.stderr).decode(errors="replace")[-5000:])
                records = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith(b"{")]
                if [r["row"] for r in records] != list(range(rows)):
                    raise ValueError("Incomplete replay")
                trials.extend(dict(layer=layer, backend=backend, order=order, **record) for record in records)
                values = np.frombuffer(fetch(prefix + "." + backend + ".paired"), "<f4").reshape(rows, 2048)
                if (not np.isfinite(values).all() or len(np.unique(values, axis=0)) != rows or
                        (backend in observed and not np.array_equal(values, observed[backend]))):
                    raise ValueError(f"Non-reproducible output in {prefix} on {backend}")
                observed[backend] = values
        cpu = observed["CPU"].astype(np.float64)
        rel = np.linalg.norm(observed["HTP0"] - cpu, axis=1) / np.linalg.norm(cpu, axis=1)
        checks.append(dict(layer=layer, rows=rows, input_sha256=hashlib.sha256(raw).hexdigest(),
                           max_cpu_htp_relative_l2=float(max(rel)), median_cpu_htp_relative_l2=float(np.median(rel))))
    np.savez_compressed(output.with_suffix(".npz"), **inputs)
    output.write_text(json.dumps(dict(timings=trials, checks=checks), indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device_root")
    parser.add_argument("output", type=Path)
    parser.add_argument("--adb", default="adb")
    args = parser.parse_args()
    replay(args.adb, args.device_root, args.output)
