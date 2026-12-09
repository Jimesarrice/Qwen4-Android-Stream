"""Replay held-out expert inputs on Android after changing the BF16 expert weights."""
import argparse
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from check_expert_reference import bf16

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "AndroidAIHarness/references/BigMoeOnEdge/third_party/llama.cpp/gguf-py"))
from gguf import GGMLQuantizationType, quantize


def activation(x, gate, up):
    g = x @ gate.T
    return g / (1 + np.exp(-g)) * (x @ up.T)


def projections(gate, up, down, calib, width, correct):
    # RMS contribution of each SwiGLU channel to the unweighted expert output.
    score = np.linalg.norm(calib, axis=0) * np.linalg.norm(down, axis=0)
    keep = np.sort(np.argsort(-score, kind="stable")[:width])
    new_down = down[:, keep].copy()
    if correct:
        omitted = np.setdiff1d(np.arange(down.shape[1]), keep)
        design = calib[:, keep].astype(np.float64)
        missing = calib[:, omitted] @ down[:, omitted].T
        gram = design @ design.T
        penalty = 0.1 * np.trace(gram) / len(gram)
        gram.flat[::len(gram) + 1] += penalty
        new_down += (design.T @ np.linalg.solve(gram, missing)).T.astype(np.float32)
    return gate[keep], up[keep], np.ascontiguousarray(new_down)


def experiment(args, temp):
    def adb(*parts):
        return subprocess.check_output([args.adb, *parts])

    source = "/data/local/tmp/q4-expert-dec09"
    # A fresh directory keeps the reference data and the installed service intact.
    device = adb("shell", "mktemp -d /data/local/tmp/q4-weight-XXXXXX").decode().strip()
    if not device.startswith("/data/local/tmp/q4-weight-") or shlex.quote(device) != device:
        raise ValueError("Unexpected device scratch path")
    adb("shell", f"cd {device} && for f in {source}/*.so {source}/npu; do ln -s \"$f\" . || exit 1; done")
    adb("push", str(ROOT / "build-native/bin/q4-expert-probe"), device + "/probe")
    adb("shell", "chmod", "755", device + "/probe")
    meta = json.loads((ROOT / "results/SM8850-Qwen4-expert-placement/replay.json").read_text())["sample"]
    result = {"revision": meta["revision"], "device_directory": device, "cases": [], "timings": []}
    for case in meta["layers"]:
        layer = case["layer"]
        prefix = f"layer{layer}"
        for suffix in ("input", "gate_up_proj", "down_proj", "iq0", "iq1", "iq2"):
            file = temp / f"{prefix}.{suffix}"
            adb("pull", f"{source}/{file.name}", str(file))
            if suffix in case["weights"] and hashlib.sha256(file.read_bytes()).hexdigest() != case["weights"][suffix]:
                raise ValueError(f"Reference hash mismatch: {file.name}")
        gate, up = bf16(temp / f"{prefix}.gate_up_proj").reshape(2, 512, 2048)
        down = bf16(temp / f"{prefix}.down_proj").reshape(2048, 512)
        x = np.fromfile(temp / f"{prefix}.input", "<f4").reshape(case["hits"], 2048)
        split = len(x) // 2
        calib = activation(x[:split], gate, up)
        held = x[split:]
        reference = activation(held, gate, up) @ down.T
        options = [("IQ", 512, False), ("Q4_0", 512, False), ("Q4_0", 448, False),
                   ("Q4_0", 320, False), ("Q4_0-ridge", 320, True)]
        configs = []
        for fmt, width, correct in options:
            tag = f"{fmt}-{width}"
            data = temp / tag
            data.mkdir(exist_ok=True)
            held.tofile(data / f"{prefix}.input")
            files = []
            if fmt == "IQ":
                for i in range(3):
                    dst = data / f"{prefix}.iq{i}"
                    dst.write_bytes((temp / dst.name).read_bytes())
                    files.append(dst)
            else:
                matrices = projections(gate, up, down, calib, width, correct)
                for i, matrix in enumerate(matrices):
                    dst = data / f"{prefix}.q{i}"
                    quantize(np.ascontiguousarray(matrix), GGMLQuantizationType.Q4_0).tofile(dst)
                    files.append(dst)
            adb("shell", "mkdir", "-p", f"{device}/{tag}")
            adb("push", *(str(f) for f in [*files, data / f"{prefix}.input"]), f"{device}/{tag}/")
            for backend in (["CPU-IQ"] if fmt == "IQ" else ["CPU", "HTP0"]):
                configs.append((tag, backend, width, sum(f.stat().st_size for f in files)))
        for order, sequence in enumerate((configs, configs[::-1])):
            for tag, backend, width, size in sequence:
                for n in (1, len(held)):
                    cmd = f"cd {device} && LD_LIBRARY_PATH=. ADSP_LIBRARY_PATH=$PWD/npu GGML_HEXAGON_DEVICES=HTP0 ./probe {tag} {layer} {backend} {n}"
                    if backend != "CPU-IQ":
                        cmd += f" {width}"
                    proc = subprocess.run([args.adb, "shell", "-T", cmd], capture_output=True)
                    if proc.returncode:
                        detail = (proc.stdout + proc.stderr).decode(errors="replace")
                        if "unsupported operation" in detail and backend == "HTP0":
                            result["cases"].append(dict(layer=layer, tag=tag, backend=backend, n=n, unsupported=detail.splitlines()[-1]))
                            continue
                        raise RuntimeError(detail)
                    trials = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith(b"{")]
                    samples = [r for r in trials if "total_ms" in r]
                    assert len(samples) == 8
                    for r in samples:
                        result["timings"].append(dict(**r, tag=tag, order=order))
                    output = f"{device}/{tag}/{prefix}.{backend}.{n}"
                    hot = adb("exec-out", "cat", output + ".hot")
                    if hot != adb("exec-out", "cat", output + ".reload"):
                        raise ValueError(f"Reload changed output: {output}")
                    y = np.frombuffer(hot, "<f4").reshape(n, 2048)
                    ref = reference[:n]
                    if not np.isfinite(y).all():
                        raise ValueError(f"Nonfinite output: {output}")
                    result["cases"].append(dict(layer=layer, expert=case["expert"], tag=tag, backend=backend, n=n,
                                                calibration_rows=split, bytes=size, order=order,
                                                relative_l2=float(np.linalg.norm(y-ref)/np.linalg.norm(ref)),
                                                cosine=float(np.sum(y*ref)/(np.linalg.norm(y)*np.linalg.norm(ref)))))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--adb", default="adb")
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        result = experiment(args, Path(folder))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
