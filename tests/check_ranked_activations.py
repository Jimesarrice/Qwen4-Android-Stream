"""Compare native HTP Q4_0 outputs and dequantized IQ on the same captured activations."""
import argparse
import hashlib
import json
import subprocess
import struct
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from prepare_expert_probe import BASE, REV, span
from weight_variants import activation
from gguf import GGUFReader, dequantize


def compare(args):
    manifest = json.loads(args.manifest.read_text())
    if manifest["revision"] != REV:
        raise ValueError("Unexpected weight revision")
    with urlopen(BASE+"model.safetensors.index.json", timeout=30) as f:
        shards = json.load(f)["weight_map"]
    tensors = {t.name: t for p in sorted(args.models.glob("*.gguf")) for t in GGUFReader(str(p)).tensors
               if t.name.startswith(("blk.3.ffn_", "blk.18.ffn_")) and t.name.endswith("_exps.weight")}
    result = []
    for case in manifest["experts"]:
        layer, expert = case["layer"], case["expert"]
        x = np.load(args.inputs)[f"layer{layer}"]
        bf = []
        for kind, shape in (("gate_up_proj", (1024, 2048)), ("down_proj", (2048, 512))):
            key = f"model.language_model.layers.{layer}.mlp.experts.{kind}"
            shard = shards[key]
            n, = struct.unpack("<Q", span(shard, 0, 8))
            rec = json.loads(span(shard, 8, n))[key]
            size = int(2*np.prod(shape))
            assert rec["dtype"]=="BF16" and rec["shape"]==[256,*shape]
            raw = span(shard, 8+n+rec["data_offsets"][0]+expert*size, size)
            if hashlib.sha256(raw).hexdigest() != case["bf16_sha256"][kind]:
                raise ValueError(f"Reference hash mismatch {key}")
            bf.append((np.frombuffer(raw,"<u2").astype("<u4") << 16).view("<f4").reshape(shape))
        ref = activation(x,*np.split(bf[0],2)) @ bf[1].T
        iq = []
        for family in ("gate","up","down"):
            t = tensors[f"blk.{layer}.ffn_{family}_exps.weight"]
            iq.append(dequantize(t.data[expert],t.tensor_type))
        outputs = {"iq_fp32": activation(x,*iq[:2]) @ iq[2].T}
        for backend in ("HTP0","CPU"):
            raw = subprocess.check_output([args.adb,"exec-out","cat",
                        f"{args.device}/weights/layer{layer}.{backend}.paired"])
            outputs[backend] = np.frombuffer(raw,"<f4").reshape(ref.shape)
        for backend,y in outputs.items():
            if not np.isfinite(y).all():
                raise ValueError("Nonfinite output")
            result.append(dict(layer=layer,expert=expert,backend=backend,rows=len(x),
                               relative_l2=float(np.linalg.norm(y-ref)/np.linalg.norm(ref))))
    args.output.write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("models","manifest","inputs","output"):
        ap.add_argument(key,type=Path)
    ap.add_argument("device")
    ap.add_argument("--adb",default="adb")
    compare(ap.parse_args())
