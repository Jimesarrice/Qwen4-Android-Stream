"""Replay the same two experts from each GGUF on captured single-token inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from check_expert_reference import bf16
from weight_variants import activation
from gguf import GGUFReader, dequantize


def replay(models, reference, manifest, inputs):
    cases = json.loads(manifest.read_text())['experts']
    results = []
    with np.load(inputs) as capture:
        for path in models:
            reader = GGUFReader(str(path))
            tensors = {t.name: t for t in reader.tensors}
            for case in cases:
                layer, expert = case['layer'], case['expert']
                x = capture[f'layer{layer}']
                weights = []
                for family, shape in [('gate_up_proj', (1024, 2048)), ('down_proj', (2048, 512))]:
                    source = reference / f'layer{layer}.{family}'
                    if hashlib.sha256(source.read_bytes()).hexdigest() != case['bf16_sha256'][family]:
                        raise ValueError(f'Unexpected reference weights in {source}')
                    weights.append(bf16(source).reshape(shape))
                expected = activation(x, *np.split(weights[0], 2)) @ weights[1].T
                selected = [tensors[f'blk.{layer}.ffn_{family}_exps.weight'] for family in ('gate', 'up', 'down')]
                gate, up, down = [dequantize(t.data[expert], t.tensor_type) for t in selected]
                actual = activation(x, gate, up) @ down.T
                if not np.isfinite(actual).all():
                    raise ValueError(f'Nonfinite expert outputs in {path}')
                results.append(dict(model=path.name, layer=layer, expert=expert, rows=len(x),
                                    types=[t.tensor_type.name for t in selected],
                                    relative_l2=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('reference', 'manifest', 'inputs', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('models', type=Path, nargs='+')
    args = parser.parse_args()
    rows = replay(args.models, args.reference, args.manifest, args.inputs)
    args.output.write_text(json.dumps(rows, indent=2)+'\n', encoding='utf8')
