"""Run mirrored per-route Android split tests; retain complete observations."""
import argparse
import gzip
import json
import random
import shlex
import subprocess
from collections import defaultdict
from pathlib import Path
import numpy as np


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    files = args.out / "timings.jsonl.gz"
    configs = [(name, "none", 8, 0) for name in ("CPU", "HTP0", "GPU")]
    configs += [(name, "HTP0", count, parallel) for name in ("CPU", "GPU")
                for count in (2, 4, 6) for parallel in (0, 1)]
    cases = [(row, cfg) for row in (0, 8, 16, 24) for cfg in configs]
    random.Random(840).shuffle(cases)
    def shell(command):
        p = subprocess.run([args.adb, "shell", "-T", command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if p.returncode:
            raise RuntimeError(f"{command} failed ({p.returncode})\n"+p.stdout[-5000:].decode(errors="replace"))
        return p.stdout
    def temperature():
        return shell("dumpsys battery | sed -n '/temperature:/p'").decode().strip()
    records = defaultdict(list)
    device = shlex.quote(args.device)
    first_temp = temperature()
    with gzip.open(files, "xt", encoding="utf8") as f:
        for order, seq in enumerate((cases, reversed(cases))):
            for row, cfg in seq:
                a,b,count,parallel = cfg
                output = shell(f"cd {device} && export LD_LIBRARY_PATH=$PWD:/vendor/lib64 "
                               f"ADSP_LIBRARY_PATH=$PWD/npu GGML_HEXAGON_DEVICES=HTP0 && "
                               f"./probe row{row}.bin {a} {b} {count} {parallel}")
                values = [json.loads(line) for line in output.splitlines() if line.startswith(b"{")]
                if len(values)!=30 or not all(0<=r["relative_l2"]<0.05 for r in values):
                    raise ValueError("Invalid output for "+str((row,cfg)))
                for r in values:
                    r.update(row=row, order=order, first=a, second=b, count=count, parallel=parallel)
                    f.write(json.dumps(r)+"\n")
                    records[*cfg,r["reload"]].append(r)
            print(f"Pass {order+1} complete", flush=True)
    stats=[]
    for (a,b,count,parallel,mode), values in sorted(records.items()):
        times=[r["wall_ms"] for r in values]
        stats.append(dict(first=a,second=b,count=count,parallel=parallel,mode=mode,n=len(times),
                          p50_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
                          overlap_p50_ms=float(np.median([r["overlap_ms"] for r in values])),
                          max_relative_l2=max(r["relative_l2"] for r in values)))
    (args.out/"summary.json").write_text(json.dumps(dict(device=args.device, temperature_before=first_temp,
        temperature_after=temperature(), results=stats),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("device")
    p.add_argument("out",type=Path)
    p.add_argument("--adb",default="adb")
    run(p.parse_args())
