"""Run paired CPU/HTP expert replays on a device staged as described in the report."""
import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np


def run(adb, lab, output):
    if not re.fullmatch(r"/data/local/tmp/[A-Za-z0-9_-]+", lab):
        raise ValueError("Expected a direct child directory of /data/local/tmp")
    output.mkdir(exist_ok=False, parents=True)
    def shell(cmd):
        return subprocess.check_output([adb, "shell", "-T", cmd])
    setup = f"cd {lab} && export LD_LIBRARY_PATH=$PWD ADSP_LIBRARY_PATH=$PWD/npu GGML_HEXAGON_DEVICES=HTP0 && "
    sample = json.loads(shell(f"cat {lab}/sample.json"))
    rows, checks, evidence = [], [], set()
    for case in sample["layers"]:
        layer = case["layer"]
        prefix = f"layer{layer}"
        shell(setup + f"./q4-expert-probe . {layer} prepare 1")
        for sequence, order in enumerate([("CPU", "HTP0"), ("HTP0", "CPU")]):
            widths = [1, 8, 16, 24, 32, case["hits"]]
            for n in (widths if sequence == 0 else reversed(widths)):
                values = {}
                for backend in order:
                    raw = shell(setup + f"./q4-expert-probe . {layer} {backend} {n} 2>&1").decode()
                    records = [json.loads(s) for s in raw.splitlines() if s.startswith("{")]
                    assert len(records) == 12
                    for r in records:
                        r["sequence"] = sequence
                    rows.extend(records)
                    evidence.update(s for s in raw.splitlines() if "hwinfo:" in s or "CPU backend from" in s)
                    for state in ("hot", "reload"):
                        path = f"{lab}/{prefix}.{backend}.{n}.{state}"
                        binary = subprocess.check_output([adb, "exec-out", "cat", path])
                        values[state] = np.frombuffer(binary, "<f4").astype(np.float64)
                        if values[state].size != n * 2048 or not np.isfinite(values[state]).all():
                            raise ValueError(f"Invalid output: {path}")
                    if not np.array_equal(values["hot"], values["reload"]):
                        raise ValueError(f"Slot reload changed output: {backend} layer {layer} width {n}")
                    values[backend] = values["hot"]
                cpu, htp = values["CPU"], values["HTP0"]
                checks.append(dict(layer=layer, width=n, sequence=sequence,
                                   relative_l2=float(np.linalg.norm(htp-cpu)/np.linalg.norm(cpu)),
                                   cosine=float(np.dot(cpu,htp)/(np.linalg.norm(cpu)*np.linalg.norm(htp))),
                                   max_abs=float(np.max(np.abs(htp-cpu)))))
                print(layer, n, sequence, checks[-1]["relative_l2"], flush=True)
    data = dict(sample=sample, timings=rows, comparisons=checks, evidence=sorted(evidence))
    (output/"replay.json").write_text(json.dumps(data, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--adb", default="adb")
    ap.add_argument("--lab", default="/data/local/tmp/q4-expert-dec09")
    args = ap.parse_args()
    run(args.adb, args.lab, args.output)
