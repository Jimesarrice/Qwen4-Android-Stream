"""Extract unchanged IQ slices and time the actual CPU quantization alongside the K-quant experiment."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from gguf import GGUFReader


def run(args):
    case = json.loads((args.results / "replay.json").read_text(encoding="utf8"))
    records = []
    base = "/data/local/tmp/q4-expert-dec09"
    with TemporaryDirectory() as tmp:
        for layer in case["sample"]["layers"]:
            layer["iq_types"] = {}
        for shard in sorted(args.models.glob("*.gguf")):
            reader = GGUFReader(str(shard))
            tensors = {t.name: t for t in reader.tensors}
            with shard.open("rb") as f:
                for layer in case["sample"]["layers"]:
                    l = layer["layer"]
                    for p, family in enumerate(("gate", "up", "down")):
                        t = tensors.get(f"blk.{l}.ffn_{family}_exps.weight")
                        if t is None: continue
                        size = t.n_bytes // 256
                        assert t.shape[2] == 256 and size * 256 == t.n_bytes
                        f.seek(t.data_offset + layer["expert"] * size)
                        data = f.read(size)
                        assert len(data) == size
                        name = f"layer{l}.iq{p}"
                        file = Path(tmp) / name
                        file.write_bytes(data)
                        subprocess.run([args.adb,"push",file,base+"/"+name],check=True)
                        layer["iq_types"][family] = t.tensor_type.name
        for l in case["sample"]["layers"]:
            assert len(l["iq_types"]) == 3
            setup = f"cd {base} && export LD_LIBRARY_PATH=$PWD ADSP_LIBRARY_PATH=$PWD/npu GGML_HEXAGON_DEVICES=HTP0 && "
            prefix = setup + f'./q4-expert-probe . {l["layer"]} '
            unsupported = subprocess.run([args.adb,"shell","-T",prefix+"HTP0-IQ 1"],capture_output=True)
            reason = (unsupported.stdout+unsupported.stderr).decode()
            if unsupported.returncode != 1 or "unsupported operation MUL_MAT" not in reason:
                raise ValueError("Unexpected native IQ capability result: "+reason)
            for seq, widths in enumerate(([1,8,16,24,32,l["hits"]],[l["hits"],32,24,16,8,1])):
                for n in widths:
                    raw = subprocess.check_output([args.adb,"shell","-T",prefix+f"CPU-IQ {n} 2>&1"])
                    events = [json.loads(line) for line in raw.splitlines() if line.startswith(b"{")]
                    assert len(events) == 12
                    for event in events: event["sequence"] = seq
                    records.extend(events)
    result = {"layers":case["sample"]["layers"],"htp_capability":"unsupported operation MUL_MAT","timings":records}
    (args.results/"iq-baseline.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    parser.add_argument("models",type=Path)
    parser.add_argument("--adb",default="adb")
    run(parser.parse_args())
