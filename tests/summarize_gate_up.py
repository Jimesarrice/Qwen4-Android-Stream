"""Validate each paired-layout ABBA run and report the engine's per-token costs."""
import argparse
import json
from pathlib import Path
from statistics import mean


def summarize(folder):
    files = sorted(folder.glob("[1-4]-*.json"))
    order = ["hybrid-128","hybrid-gate-up","hybrid-gate-up","hybrid-128"]
    if len(files) != 4:
        raise ValueError(f"Incomplete trials in {folder}")
    rows = []
    texts = []
    prompts = set()
    for path, expected in zip(files,order):
        trial = json.loads(path.read_text(encoding="utf8"))
        s, u = trial["engine_summary"], trial["usage"]
        if (trial["mode"]!=expected or s["cancelled"] or u["completion_tokens"]!=64 or s["tokens"]!=64
                or u["prompt_tokens_details"]["cached_tokens"] or u["prompt_tokens"]!=s["n_prompt"]
                or not any("expert streaming ON" in line for line in trial["engine_log"])):
            raise ValueError(f"Invalid trial {path}")
        fused = expected == "hybrid-gate-up"
        suffix = "gate_up" if fused else "gate"
        expected_logs = {f"q4-gate-up: layer={l} rows={1024 if fused else 512} tensor=blk.{l}.ffn_{suffix}_exps.weight"
                         for l in range(8)}
        if set(trial["gate_up_log"])!=expected_logs:
            raise ValueError(f"Missing layer evidence in {path}")
        prompts.add(trial["prompt"])
        texts.append((trial["text"],trial["reasoning"]))
        rows.append(dict(mode=expected,trial=trial["trial"],prompt_tokens=s["n_prompt"],
                         decode_tps=s["tok_s"],prefill_tps=s["prefill_tps"],ttft_s=trial["ttft_s"],
                         read_mib_per_tok=s["read_mib"]/s["tokens"],stall_ms_per_tok=1000*s["stall_s_tok"],
                         compute_ms_per_tok=1000*s["compute_s_tok"],mgmt_ms_per_tok=1000*s["mgmt_s_tok"],
                         cache_hit_pct=s["cache_hit_pct"],cache_mib=s["cache_budget_mib"],
                         rss_gib=trial["memory_kib"]["VmHWM"]/2**20, battery_before=trial["battery_c_before_load"],
                         battery_after=trial["battery_c_after_request"]))
    if len(prompts)!=1:
        raise ValueError("Prompt mismatch")
    groups={m:{k:mean(r[k] for r in rows if r["mode"]==m) for k in rows[0] if k not in ("mode","trial")}
            for m in set(order)}
    return dict(trials=rows,means=groups,all_text_equal=len(set(texts))==1,
                decode_change_pct=100*(groups["hybrid-gate-up"]["decode_tps"]/groups["hybrid-128"]["decode_tps"]-1))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory",type=Path)
    args=ap.parse_args()
    result={name:summarize(args.directory/name) for name in ("chinese","english")}
    (args.directory/"summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
