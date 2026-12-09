"""Rank calibration decode routes, then evaluate fixed expert sets on held-out prompts."""
import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path


def read_trace(path):
    groups = defaultdict(list)
    with gzip.open(path, "rt", newline="") as stream:
        for row in csv.DictReader(line for line in stream if not line.startswith("#")):
            if row["phase"] != "1":
                continue
            turn, step, layer, slot, expert, resident, size, dropped = (
                int(row[key]) for key in ("turn", "step", "layer", "slot", "expert", "residency", "expert_bytes", "dropped"))
            if (turn != 0 or layer not in range(40) or expert not in range(256) or dropped
                    or resident not in (0, 1) or size < 0 or (size > 0) != (resident == 0)):
                raise ValueError(f"Unexpected decode record in {path}: {row}")
            groups[step, layer].append((slot, expert, size))
    steps = sorted({step for step, _ in groups})
    if len(steps) != 32 or steps[-1] - steps[0] != 31 or len(groups) != 32 * 40:
        raise ValueError(f"Incomplete decode trace in {path}")
    for group in groups.values():
        if sorted(slot for slot, _, _ in group) != list(range(8)) or len({e for _, e, _ in group}) != 8:
            raise ValueError(f"Invalid top-k in {path}")
    return groups


def score(traces, selected):
    steps = slots = hits = misses = read = total_read = calls = multi = 0
    for trace in traces:
        steps += len(trace) // 40
        for (_, layer), group in trace.items():
            matched = [size for _, expert, size in group if (layer, expert) in selected]
            slots += len(group)
            total_read += sum(size for _, _, size in group)
            hits += len(matched)
            misses += sum(size > 0 for size in matched)
            read += sum(matched)
            calls += bool(matched)
            multi += len(matched) >= 2
    return dict(steps=steps, slots=slots, hits=hits, coverage_pct=100*hits/slots,
                hits_per_token=hits/steps, resident_hits=hits-misses, miss_bytes=read,
                all_miss_bytes=total_read, matched_groups=calls, multi_hit_groups=multi)


def main(folder):
    paths = sorted(folder.glob("[0-9][0-9]-*.csv.gz"))
    if [p.name[:2] for p in paths] != [f"{i:02d}" for i in range(1, 9)]:
        raise ValueError("Expected one trace for each prompt 01 through 08")
    traces = {p.name.split(".")[0]: read_trace(p) for p in paths}
    names = list(traces)
    cal = [traces[n] for n in names[:5]]
    held = [traces[n] for n in names[5:]]
    counts = Counter((layer, expert) for trace in cal for (_, layer), group in trace.items()
                     for _, expert, _ in group)
    ranking = sorted(counts, key=lambda key: (-counts[key], *key))
    sets = {"previous": [(0, 227), (8, 220)],
            "layers_0_8": [next(key for key in ranking if key[0] == layer) for layer in (0, 8)]}
    sets.update({f"top_{k}": ranking[:k] for k in (2, 8, 32, 64)})
    missed_bytes = Counter()
    for trace in cal:
        for (_, layer), group in trace.items():
            for _, expert, size in group:
                missed_bytes[layer, expert] += size
    by_bytes = sorted(missed_bytes, key=lambda key: (-missed_bytes[key], *key))
    sets["miss_bytes_64"] = by_bytes[:64]
    return dict(calibration=names[:5], heldout=names[5:],
                ranking=[[layer, expert, counts[layer, expert]] for layer, expert in ranking[:64]],
                cases={name: dict(experts=keys, calibration=score(cal, set(keys)),
                                  heldout=score(held, set(keys)),
                                  by_prompt={n: score([traces[n]], set(keys)) for n in names[5:]})
                       for name, keys in sets.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("routes", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(main(args.routes), indent=2) + "\n", encoding="utf8")
