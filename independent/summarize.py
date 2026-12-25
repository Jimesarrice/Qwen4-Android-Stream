"""Summarize complete runs from disk. Fail if a trial ended early."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import median
from tokenizers import Tokenizer
from qwen4_codec import load_qwen4_codec

def consistent_rate(count, seconds, rate):
    # Each printed value is independently rounded to three decimal places.
    eps = 0.0005
    return (seconds > 0 and rate > 0 and
            (seconds - eps) * (rate - eps) <= count <= (seconds + eps) * (rate + eps))


def read_run(log, token):
    s=log.read_text(encoding="utf8")
    match=re.search(r"prompt=(\d+) generated=(\d+) prefill_s=([\d.]+) decode_s=([\d.]+) pp_tps=([\d.]+) decode_tps=([\d.]+)",s)
    if not match: raise ValueError(f"missing completion in {log}")
    n,count=map(int,match.groups()[:2])
    ids=list(map(int,log.with_suffix(".tokens").read_text().split()))
    if len(ids)!=count or count!=128: raise ValueError(f"incomplete generation in {log}")
    if n!={"code":84,"compiler":77}[log.stem.split("-")[0]]: raise ValueError("wrong prompt length")
    pre_s,decode_s,pp,tg=map(float,match.groups()[2:])
    if not consistent_rate(count - 1, decode_s, tg) or not consistent_rate(n, pre_s, pp):
        raise ValueError(f"timer inconsistency in {log}: {match[0]}")
    data=dict(input_tokens=n,output_tokens=count,ttft_s=pre_s,decode_s=decode_s,
              prefill_tps=pp,decode_tps=tg,text=token.decode(ids,skip_special_tokens=True),
              ids_sha256=hashlib.sha256(bytes(" ".join(map(str,ids)),"ascii")).hexdigest())
    dsp=re.findall(r"(?:prefill|complete) hvx=.*? calls=(\d+) weight_us=(\d+) math_us=(\d+)",s)
    if len(dsp)==2:
        data["decode_dsp_math_ms_per_token"]=(int(dsp[1][2])-int(dsp[0][2]))/1000/(count-1)
    phase = re.findall(r"(?:prefill|complete) stages_s (.+)",s)
    if len(phase) == 2:
        values = [dict((k,float(v)) for k,v in re.findall(r"(\w+)=([\d.]+)",p)) for p in phase]
        data["decode_stage_ms_per_token"] = {k:(v-values[0][k])*1000/(count-1) for k,v in values[1].items()}
    io = re.findall(r"(?:prefill|complete) block_io calls=(\d+) misses=(\d+) fill_s=([\d.]+) rpc_s=([\d.]+)", s)
    if len(io) == 2:
        before, after = io
        data["decode_block_io"] = {
            "calls": int(after[0]) - int(before[0]),
            "misses": int(after[1]) - int(before[1]),
            "fill_ms_per_token": (float(after[2]) - float(before[2])) * 1000 / (count - 1),
            "rpc_ms_per_token": (float(after[3]) - float(before[3])) * 1000 / (count - 1),
        }
    draft=re.search(r"proposed=(\d+) accepted=(\d+) draft_s=([\d.]+)",s)
    if draft: data.update(proposed=int(draft[1]),accepted=int(draft[2]),draft_s=float(draft[3]))
    return data

def summarize(folder,token):
    rows={}
    for p in sorted(folder.glob("*.log")):
        rows[p.stem]=read_run(p,token)
    if not rows: raise ValueError(f"no logs in {folder}")
    result={}
    for name in ("compiler","code"):
        runs=[v for k,v in rows.items() if k.split("-")[0]==name]
        if not runs: raise ValueError(f"missing {name}")
        result[name]={"trials":len(runs),"min_tps":min(r["decode_tps"] for r in runs),
                      "median_tps":median(r["decode_tps"] for r in runs),"max_tps":max(r["decode_tps"] for r in runs),
                      "median_prefill_tps":median(r["prefill_tps"] for r in runs),
                      "median_ttft_s":median(r["ttft_s"] for r in runs),
                      "unique_outputs":len(set(r["ids_sha256"] for r in runs))}
    return {"summary":result,"trials":rows}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--tokenizer",type=Path,default=Path(__file__).resolve().parent.parent/
                   "models/upstream/Qwen4-35B-A3B-meta/tokenizer-compat/tokenizer.json")
    p.add_argument("--out",type=Path)
    p.add_argument("--require-tps", type=float, help="require both medians to exceed this rate")
    p.add_argument("--min-trials", type=int, default=1)
    args=p.parse_args()
    if args.min_trials < 1:
        p.error("min-trials must be positive")
    report=summarize(args.folder,load_qwen4_codec(args.tokenizer) or Tokenizer.from_file(str(args.tokenizer)))
    print(json.dumps(report["summary"],indent=2))
    if args.out: args.out.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf8")
    for name, metrics in report["summary"].items():
        if metrics["trials"] < args.min_trials:
            raise SystemExit(f"{name}: too few complete trials")
        if args.require_tps is not None and metrics["median_tps"] <= args.require_tps:
            raise SystemExit(f"{name}: median {metrics['median_tps']} does not exceed {args.require_tps}")
