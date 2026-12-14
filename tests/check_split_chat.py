"""Verify paired output and account for decode merges on the Android split experiment."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import mean


def compare(path):
    records=[]
    modes={"hybrid-128":"原 IQ","hybrid-ranked-reuse":"常驻串行","hybrid-ranked-async":"常驻异步"}
    for index,p in enumerate(sorted(path.glob("*.json")),1):
        r=json.loads(p.read_text("utf8"))
        s=r["engine_summary"]
        assert r["trial"]==index and r["mode"] in modes
        assert r["usage"]["prompt_tokens_details"]["cached_tokens"]==0 and not s["cancelled"]
        assert s["tokens"]==r["usage"]["completion_tokens"] and s["n_prompt"]==295
        rec=dict(trial=index,mode=r["mode"],tokens=s["tokens"],decode=s["tok_s"],prefill=s["prefill_tps"],
                 ttft=r["ttft_s"],cache_mib=s["cache_budget_mib"],battery_before=r["battery_c_before_load"],
                 battery_after=r["battery_c_after_request"],rss_gib=r["memory_kib"]["VmHWM"]/2**20,
                 sha256=hashlib.sha256(json.dumps([r["reasoning"],r["text"]],ensure_ascii=False).encode()).hexdigest(),
                 stream_gap_p95_ms=r.get("stream_gap_p95_ms"),stream_gap_count=r.get("stream_gap_count"))
        if r["mode"]!="hybrid-128":
            total_ms=0
            rec["hits"]={}
            for layer in (3,18):
                sizes=[(int(m[1]),int(m[2])) for line in r["weight_log"]
                       if (m:=re.fullmatch(rf"q4-weight: layer={layer} width=(\d+) replaced=(\d+)",line))]
                times=[(int(m[1]),float(m[2])) for line in r["engine_log"] if (m:=re.fullmatch(
                       rf"q4-routed: layer={layer} expert=\d+ device=HTP0 hits=(\d+) merge_ms=([.\d]+)",line))]
                assert len(sizes)==len(times)
                hits=0
                for (width,n),(n_merged,ms) in zip(sizes,times):
                    assert n==n_merged
                    if width==1:
                        hits+=n
                        total_ms+=ms
                rec["hits"][layer]=hits
                if r["mode"]=="hybrid-ranked-async":
                    assert hits==r["async_hits"][str(layer)]
            rec["merge_ms_per_token"]=total_ms/s["tokens"]
        records.append(rec)
    assert [r["mode"] for r in records]==list(modes)+list(reversed(modes))
    per_mode={}
    for mode in modes:
        rows=[r for r in records if r["mode"]==mode]
        fields=["decode","prefill","ttft","rss_gib"]
        if mode!="hybrid-128":
            fields.append("merge_ms_per_token")
        per_mode[mode]={k:mean(r[k] for r in rows) for k in fields}
    paired=[r for r in records if r["mode"]!="hybrid-128"]
    return dict(trials=records,means=per_mode,identical_sidecar_output=len({r["sha256"] for r in paired})==1,
                identical_sidecar_hits=all(r["hits"]==paired[0]["hits"] for r in paired))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    cases={q:compare(a.root/q) for q in ("iq1","iq2")}
    (a.root/"chat-summary.json").write_text(json.dumps(cases,indent=2)+"\n",encoding="utf8")
