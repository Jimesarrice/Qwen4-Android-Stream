"""On-device comparison of the original SSE service with different pthread waits."""
import argparse
import json
import re
import shlex
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))
from bench import measure

p = argparse.ArgumentParser()
p.add_argument("out", type=Path)
p.add_argument("--adb", default="adb")
p.add_argument("--serial", required=True)
p.add_argument("--cases", nargs="+", default=["legacy", "0"])
p.add_argument("--tokens", type=int, default=128)
p.add_argument("--threads", type=int, choices=[4,6], default=4)
p.add_argument("--io", choices=["direct","buffered"], default="direct")
p.add_argument("--draft", help="absolute path to the DFlash GGUF on the phone")
p.add_argument("--draft-width", type=int, choices=range(1, 8), default=5)
p.add_argument("--draft-device", choices=["cpu", "htp", "htp-cpu-selector"], default="cpu")
p.add_argument("--deadline", type=int, default=180, help="maximum seconds per completion")
p.add_argument("--omp-module", type=Path, help="SM8850 OpenMP CPU library to test in isolation")
p.add_argument("--gdn-rows", action="store_true", help="exercise the short-block recurrent kernel")
p.add_argument("--reference-system", action="store_true", help="send the system message used by the MobiInfer bench")
p.add_argument("--htp-trunk", action="store_true", help="place dense target layers on HTP")
args = p.parse_args()
if any(s != "legacy" and (not s.isdecimal() or int(s)>200) for s in args.cases):
    p.error("cases must be legacy or milliseconds in 0..200")
if args.omp_module and "legacy" in args.cases:
    p.error("select numeric block times with --omp-module")
args.out.mkdir(parents=True, exist_ok=False)
adb = [args.adb, "-s", args.serial]

def shell(cmd):
    return subprocess.check_output([*adb,"shell",cmd],timeout=30).decode("utf8","replace").strip()

prompts = {
    "code": "Write a complete C++ program for binary search on a sorted vector of integers. Include the headers, the search function, and a main function that demonstrates a successful and an unsuccessful search. Use standard C++ and explain the running time after the code.",
    "compiler": "Explain how a compiler turns a simple loop into machine code, including parsing, optimization and register allocation. Use one example and show the steps in order so that a new student can follow the whole process with ease.",
}
root=shell("mktemp -d /data/local/tmp/q4-nativewait-XXXXXX")
assert re.fullmatch(r"/data/local/tmp/q4-nativewait-[A-Za-z0-9]+", root)
subprocess.run([*adb,"push",str(repo/"dist/arm64-v8a")+"/.",root+"/"],check=True)
if args.omp_module:
    subprocess.run([*adb,"push",str(args.omp_module),root+"/libggml-cpu-android_armv9.2_2.so"],check=True)
shell(f"cd {root} && chmod 755 qwen4-stream libbmoe-server.so && ln -s /data/local/tmp/qwen4-stream/models models")
port=int(subprocess.check_output([*adb,"forward","tcp:0","tcp:18766"]))
try:
    for i,case in enumerate(args.cases,1):
        stem=f"{i}-{case}"
        env="" if case=="legacy" else f"Q4_WORKER_WAIT_MS={case} "
        if args.omp_module:
            env = f"KMP_BLOCKTIME={case} " + ("OMP_WAIT_POLICY=PASSIVE " if case=="0" else "")
        if args.gdn_rows:
            env += "Q4_GDN_ROWS=1 "
        if args.htp_trunk:
            env += "Q4_HTP_TRUNK=1 "
        if args.draft:
            env += (f"Q4_DFLASH_DRAFT={shlex.quote(args.draft)} Q4_DFLASH_N_MAX={args.draft_width} "
                    f"Q4_DFLASH_DEVICE={args.draft_device} ")
        cmd=(f"cd {root} && echo $$ > pid && export LD_LIBRARY_PATH={root} Q4_CACHE_CAP_MIB=3968 "
             f"Q4_DECODE_THREADS={args.threads} Q4_EXPERT_IO={args.io} Q4_HYBRID_UBATCH=128 {env} && exec ./qwen4-stream "
             f"serve models/*00001-of*.gguf --hybrid > {stem}.log 2>&1")
        proc=subprocess.Popen([*adb,"shell",cmd])
        try:
            for _ in range(180):
                if proc.poll() is not None: raise RuntimeError(shell(f"tail -30 {root}/{stem}.log"))
                if "session-ready" in shell(f"tail -30 {root}/{stem}.log 2>/dev/null || true"): break
                time.sleep(1)
            else: raise TimeoutError("startup timeout")
            for task, prompt in prompts.items():
                watchdog = threading.Timer(args.deadline, lambda: shell(
                    f'cd {root} && p=$(cat pid) && [ "$(readlink /proc/$p/exe)" = "$PWD/libbmoe-server.so" ] && kill "$p"'))
                watchdog.start()
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/events",timeout=30) as stream:
                        system = "You are a helpful assistant." if args.reference_system else None
                        row=measure(prompt,args.tokens,port,system_prompt=system)
                        event=b""
                        for line in stream:
                            if line.startswith(b"event:"): event=line[6:].strip()
                            elif line.startswith(b"data:") and event==b"done":
                                row["summary"]=json.loads(line[5:])
                                break
                finally:
                    watchdog.cancel()
                    watchdog.join()
                summary = row["summary"]
                assert not summary["cancelled"] and summary["tokens"] == row["usage"]["completion_tokens"] == args.tokens
                assert summary["n_prompt"] == row["usage"]["prompt_tokens"]
                assert bool(summary["mtp_drafted"]) == bool(args.draft)
                row.update(expert_io=args.io, decode_threads=args.threads, wait=case,
                           draft=args.draft, draft_width=args.draft_width if args.draft else 0,
                           draft_device=args.draft_device if args.draft else None,
                           scheduler="openmp" if args.omp_module else "pthread", gdn_rows=args.gdn_rows,
                           system_prompt=system, htp_trunk=args.htp_trunk)
                (args.out/f"{stem}-{task}.json").write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding="utf8")
                print(stem,task,row["usage"],row["approx_stream_tok_s"],flush=True)
        finally:
            shell(f'cd {root} && p=$(cat pid) && if [ "$(readlink /proc/$p/exe)" = "$PWD/libbmoe-server.so" ]; then kill "$p"; fi')
            proc.wait(timeout=30)
            subprocess.run([*adb,"pull",f"{root}/{stem}.log",str(args.out/f"{stem}.log")],check=True)
        data=(args.out/f"{stem}.log").read_text(encoding="utf8",errors="replace")
        assert f"o_direct={int(args.io=='direct')}" in data
        if args.gdn_rows:
            assert "q4-gdn-rows: positions=" in data
        if args.htp_trunk:
            assert "Qwen4 dense trunk requested on HTP0" in data and "offloaded 42/42 layers" in data
        if args.draft and args.draft_device.startswith("htp"):
            assert "DFlash draft placement requested on HTP0" in data
            assert re.search(r"offloaded [1-9]\d*/\d+ layers to GPU", data)
            if args.draft_device == "htp-cpu-selector":
                assert "DFlash selector requested on CPU" in data
        markers=re.findall(r"q4-worker-pool: threads=(\d+) wait_ms=(\d+)",data)
        if args.omp_module:
            assert f"q4-openmp: blocktime_ms={case}\n" in data and not markers
        elif case=="legacy":
            assert not markers
        else:
            assert markers and all(ms==case for _,ms in markers)
finally:
    subprocess.run([*adb,"forward","--remove",f"tcp:{port}"],check=True)
