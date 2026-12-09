"""Check the mirrored chat trials and summarize the actual expert work inside decode."""
import argparse
import json
import re
from pathlib import Path
from statistics import mean, median


def summarize(folder):
    trials = []
    retained = []
    modes = ["hybrid-128", "hybrid-ranked", "hybrid-ranked-reuse"]
    paths = sorted(folder.glob("*.json"))
    if len(paths) != 6:
        raise ValueError("Expected six trials")
    prompt = None
    for path, mode in zip(paths, modes + list(reversed(modes))):
        d = json.loads(path.read_text(encoding="utf8"))
        s, usage = d["engine_summary"], d["usage"]
        if (d["mode"] != mode or s["cancelled"] or s["tokens"] != 64 or usage["completion_tokens"] != 64
                or usage["prompt_tokens"] != 229 or usage["prompt_tokens_details"]["cached_tokens"]
                or (prompt is not None and d["prompt"] != prompt)):
            raise ValueError(f"Unmatched or incomplete trial {path}")
        prompt = d["prompt"]
        item = dict(mode=mode, trial=d["trial"], decode=s["tok_s"], prefill=s["prefill_tps"],
                    ttft=d["ttft_s"], compute_ms=s["compute_s_tok"]*1000, stall_ms=s["stall_s_tok"]*1000,
                    rss_gib=d["memory_kib"]["VmHWM"]/2**20,
                    final_cache_mib=s["cache_budget_mib"], battery_start=d["battery_c_before_load"], battery_end=d["battery_c_after_request"])
        if mode != "hybrid-128":
            lines = d["engine_log"]
            start = next(i for i,line in enumerate(lines) if "phase=session-ready" in line)
            rows = lines[start+1:]
            route = []
            ms = []
            for layer, expert in ((3, 158), (18, 24)):
                prefix = f"layer={layer} expert={expert}"
                demand = [tuple(map(int,m.groups())) for line in rows
                          if (m:=re.fullmatch(rf"q4-demand: {prefix} hits=(\d+) skip=(\d+)",line))]
                calls = [m.groups() for line in rows if
                         (m:=re.fullmatch(rf"q4-routed: {prefix} device=(\w+) hits=(\d+)(?: merge_ms=([\d.]+))?",line))]
                if len(calls)!=66 or demand!=[(int(h),int(dev=="HTP0")) for dev,h,_ in calls]:
                    raise ValueError(f"Demand mismatch {path} {prefix}")
                decode = calls[2:]  # 128 + 101 prefill tokens followed by 64 decode steps
                rt = [int(h) for _,h,_ in decode]
                logged = [int(m[1]) for line in d["weight_log"]
                          if (m := re.fullmatch(rf"q4-weight: layer={layer} width=1 replaced=(\d+)", line))]
                if [h for h in rt if h] != logged:
                    raise ValueError(f"Replacement mismatch {path} {prefix}")
                route.append(rt)
                times = [float(t) for dev,_,t in decode if dev=="HTP0"]
                ms.extend(times)
                item[f"layer{layer}_hits"] = sum(rt)
                item[f"layer{layer}_merge_median_ms"] = median(times)
            item["merge_ms_per_token"] = sum(ms)/64
            retained.append((route,d["text"],d["reasoning"]))
        trials.append(item)
    if not all(item==retained[0] for item in retained):
        raise ValueError("Transient and cached runs differ in decode routes or text")
    return dict(trials=trials, means={mode:{key:mean(t[key] for t in trials if t["mode"]==mode)
                                 for key in ("decode","prefill","ttft","rss_gib","compute_ms","stall_ms")}
                               for mode in modes}, ranked_routes_and_text_equal=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    args.output.write_text(json.dumps(summarize(args.folder),indent=2)+"\n",encoding="utf8")
