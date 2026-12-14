"""Replay per-layer LRU slots on held-out ordinary decode routes, without prefill."""
from collections import Counter, OrderedDict
from pathlib import Path
import argparse
import json
from summarize_route_rank import read_trace


def simulate(trace, slots):
    by_layer = [OrderedDict() for _ in range(40)]
    hist = Counter()
    for step, layer in sorted(trace):
        pool = by_layer[layer]
        # Snapshot before inserting the current top-8. They are consumed together.
        ids = [e for _,e,_ in sorted(trace[step, layer])]
        hist[sum(e in pool for e in ids)] += 1
        for e in ids:
            pool[e] = None
            pool.move_to_end(e)
        while len(pool)>slots:
            pool.popitem(last=False)
    return hist


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("routes",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    held=sorted(a.routes.glob("0[6-8]-*.csv.gz"))
    if len(held)!=3:
        raise ValueError("Expected three held-out prompts")
    traces=[read_trace(path) for path in held]
    out=[]
    for slots in (8,16,32,64):
        counts=sum((simulate(t,slots) for t in traces),Counter())
        n=sum(counts.values())
        out.append(dict(slots_per_layer=slots, q40_payload_mib=slots*40*1.6875,
                        histogram=[counts[i] for i in range(9)],
                        mean_resident=sum(i*v for i,v in counts.items())/n,
                        at_least_six=sum(counts[i] for i in (6,7,8))/n,all_eight=counts[8]/n))
    a.output.write_text(json.dumps(out,indent=2)+"\n")
