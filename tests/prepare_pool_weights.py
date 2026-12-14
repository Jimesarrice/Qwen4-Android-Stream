"""Prepare per-layer hot-expert Q4_0 sidecars from a local GGUF model."""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT.parent / "AndroidAIHarness/references/BigMoeOnEdge/third_party/llama.cpp/gguf-py"))
from gguf import GGMLQuantizationType, GGUFReader, dequantize, quantize
from summarize_route_rank import read_trace


def select(routes, k):
    paths = sorted(routes.glob("[0-9][0-9]-*.csv.gz"))
    traces = [read_trace(p) for p in paths]
    if len(traces) < 6:
        raise ValueError("need at least five calibration and one held-out route")
    selected = {}
    for layer in range(40):
        counts = collections.Counter()
        for trace in traces[:5]:
            for (step, il), group in trace.items():
                if il == layer:
                    counts.update(expert for _, expert, _ in group)
        selected[layer] = [expert for expert, _ in counts.most_common(k)]
        if len(selected[layer]) != k:
            raise ValueError(f"layer {layer} has only {len(selected[layer])} ranked experts")
    return traces, selected


def score(traces, selected):
    wanted = {(layer, expert) for layer, experts in selected.items() for expert in experts}
    hits = slots = 0
    for trace in traces:
        for (step, layer), group in trace.items():
            for _, expert, _ in group:
                slots += 1
                hits += (layer, expert) in wanted
    return dict(hits=hits, slots=slots, coverage_pct=100 * hits / slots)


def prepare(models, routes, output, k):
    traces, selected = select(routes, k)
    tensors = {}
    for path in sorted(models.glob("*.gguf")):
        reader = GGUFReader(str(path))
        for tensor in reader.tensors:
            if tensor.name.startswith("blk.") and tensor.name.endswith("_exps.weight"):
                tensors[tensor.name] = tensor
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        source=[str(p) for p in sorted(models.glob("*.gguf"))],
        experts_per_layer=k,
        calibration=[p.name for p in sorted(routes.glob("[0-9][0-9]-*.csv.gz"))[:5]],
        selected={str(layer): experts for layer, experts in selected.items()},
        calibration_score=score(traces[:5], selected),
        heldout_score=score(traces[5:], selected),
        files=[],
    )
    for layer, experts in selected.items():
        (output / f"layer{layer}.experts").write_text(
            "\n".join(map(str, experts)) + "\n", encoding="ascii"
        )
        for expert in experts:
            for index, family in enumerate(("gate", "up", "down")):
                tensor = tensors[f"blk.{layer}.ffn_{family}_exps.weight"]
                matrix = dequantize(tensor.data[expert], tensor.tensor_type)
                packed = quantize(matrix, GGMLQuantizationType.Q4_0)
                blob = packed.tobytes()
                expected = 589824
                if len(blob) != expected:
                    raise ValueError(f"unexpected {layer}/{expert}/{family}: {len(blob)}")
                name = f"layer{layer}.expert{expert}.q{index}"
                (output / name).write_bytes(blob)
                manifest["files"].append(
                    dict(layer=layer, expert=expert, family=family, name=name, bytes=len(blob))
                )
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("routes", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--experts-per-layer", type=int, choices=(1, 2, 4, 8), default=2)
    args = parser.parse_args()
    prepare(args.models, args.routes, args.output, args.experts_per_layer)
