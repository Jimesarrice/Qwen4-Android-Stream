"""Extract the two IQ2_XXS projections and FP32 inputs used by iqdot_bench.c."""
import argparse
from pathlib import Path

import numpy as np
from weight_variants import activation
from gguf import GGUFReader, dequantize


def prepare(model, capture, output):
    tensors = {t.name: t for t in GGUFReader(str(model)).tensors}
    output.mkdir(parents=True, exist_ok=False)
    with np.load(capture) as replay:
        for layer, expert, family, width in [(18, 24, 'gate', 2048), (3, 158, 'down', 512)]:
            projection = tensors[f'blk.{layer}.ffn_{family}_exps.weight']
            if projection.tensor_type.name != 'IQ2_XXS' or int(projection.shape[0]) != width:
                raise ValueError(f'Unexpected weight type or width for {projection.name}')
            x = replay[f'layer{layer}']
            if family == 'down':
                gate, up = (tensors[f'blk.{layer}.ffn_{name}_exps.weight'] for name in ('gate', 'up'))
                x = activation(x, dequantize(gate.data[expert], gate.tensor_type),
                               dequantize(up.data[expert], up.tensor_type))
            if x.shape != (32, width) or not np.isfinite(x).all():
                raise ValueError(f'Unexpected activations for {projection.name}')
            projection.data[expert].tofile(output / f'w{width}')
            x.astype('<f4', copy=False).tofile(output / f'x{width}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'capture', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.model, args.capture, args.output)
