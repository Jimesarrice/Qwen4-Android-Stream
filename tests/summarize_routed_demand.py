"""Summarize the complete runs produced by compare.py --routed-demand-dir."""
import argparse
import json
from pathlib import Path
import re
from statistics import mean


def read_trial(path):
    data = json.loads(path.read_text(encoding="utf8"))
    summary = data["engine_summary"]
    usage = data["usage"]
    if (summary["cancelled"] or usage["completion_tokens"] != data["max_tokens"]
            or usage["prompt_tokens_details"]["cached_tokens"] != 0):
        raise ValueError(f"Incomplete or cached request in {path}")
    # Match the read to its layer's open demand interval, independently of I/O lane.
    pending = set()
    full_bytes = total_bytes = 0
    for line in data["engine_log"]:
        match = re.match(r"q4-(demand|read|routed): layer=(\d+) expert=(\d+)", line)
        if not match:
            continue
        kind, layer, expert = match.groups()
        key = (layer, expert)
        if kind == "demand":
            if key in pending:
                raise ValueError(f"Unclosed demand interval in {path}")
            pending.add(key)
        elif kind == "routed":
            pending.remove(key)
        elif kind == "read":
            size = int(re.search(r"window=(\d+)", line)[1])
            total_bytes += size
            if key in pending:
                full_bytes += size
    if pending:
        raise ValueError(f"Unclosed demand interval in {path}")
    return data["mode"], dict(
        ttft_s=data["ttft_s"], prefill_tps=summary["prefill_tps"], decode_tps=summary["tok_s"],
        prefill_read_mib=summary["prefill_read_mib"], decode_read_mib=summary["read_mib"],
        target_full_mib=full_bytes / 2**20 if data["mode"] != "hybrid-128" else None,
        target_log_mib=total_bytes / 2**20,
        peak_rss_mib=data["memory_kib"]["VmHWM"] / 1024)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    groups = {}
    for path in sorted(args.directory.glob("[0-9]*.json")):
        mode, metrics = read_trial(path)
        groups.setdefault(mode, []).append(metrics)
    if not groups:
        parser.error("No trial files")
    print(json.dumps({mode: {"n": len(trials), **{
        key: round(mean(t[key] for t in trials), 4) if trials[0][key] is not None else None
        for key in trials[0]}} for mode, trials in groups.items()}, indent=2))
