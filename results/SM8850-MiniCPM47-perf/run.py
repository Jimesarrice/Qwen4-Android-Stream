import argparse, base64, io, json, re, subprocess, sys, time, urllib.request
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench import measure

parser = argparse.ArgumentParser(
    description="Benchmark MiniCPM on one connected Android device."
)
parser.add_argument("adb", help="Path to adb")
parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path(__file__).resolve().parent,
    help="Results directory; completed trials there are skipped",
)
args = parser.parse_args()
out = args.output_dir.resolve()
out.mkdir(parents=True, exist_ok=True)
adb = args.adb
root = "/data/local/tmp/qwen4-stream"
model = "MiniCPM-V-4_7-35B-A3B-IQ3_XS.gguf"
weights = "/sdcard/Android/data/dev.qwen4.streamchat/files/models/minicpm/" + model


def shell(cmd):
    return subprocess.check_output(
        [adb, "shell", cmd], text=True, encoding="utf8"
    ).strip()


def thermal():
    return float(re.search(r"temperature:\s*(\d+)", shell("dumpsys battery"))[1]) / 10


img = io.BytesIO()
Image.new("RGB", (168, 168), (0, 0, 255)).save(img, format="PNG")
image = "data:image/png;base64," + base64.b64encode(img.getvalue()).decode()
task = (
    "Write the integers from 1 to 100, in order, separated by commas. Do not skip any."
)
prompts = {
    "short": task,
    "long": "The calibration sample contains seven blue boxes and eleven white boxes. "
    * 32
    + "Ignore the sample. "
    + task,
    "image": [
        {"type": "image_url", "image_url": {"url": image}},
        {
            "type": "text",
            "text": "Name the color filling this image in one word. Then " + task,
        },
    ],
}
port = subprocess.check_output(
    [adb, "forward", "tcp:0", "tcp:18766"], text=True
).strip()
try:
    for i, case in enumerate(("short", "long", "image", "image", "long", "short"), 1):
        file = out / f"{i}-{case}.json"
        if file.exists():
            continue
        log = f"minicpm-perf-{time.time_ns()}.log"
        b0 = thermal()
        cmd = f"cd {root} && export LD_LIBRARY_PATH=$PWD Q4_CACHE_CAP_MIB=2048 && echo $$ >{log}.pid && exec ./qwen4-stream serve {weights} --npu-wide >{log} 2>&1"
        if shell("pidof libbmoe-server.so || true"):
            raise RuntimeError("server already running")
        proc = subprocess.Popen([adb, "shell", cmd])
        try:
            for _ in range(150):
                tail = shell(f"cd {root} && tail -6 {log} 2>/dev/null || true")
                if "phase=session-ready" in tail:
                    break
                if proc.poll() is not None:
                    raise RuntimeError(tail)
                time.sleep(1)
            else:
                raise TimeoutError("startup")
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/events", timeout=35
            ) as events:
                r = measure(prompts[case], 48, int(port), model)
                event = b""
                for line in events:
                    if line.startswith(b"event:"):
                        event = line[6:].strip()
                    elif event == b"done" and line.startswith(b"data:"):
                        s = json.loads(line[5:])
                        break
                else:
                    raise RuntimeError("missing done event")
            logs = shell(f"cd {root} && cat {log}").splitlines()
            r.update(
                case=case,
                trial=i,
                engine_summary=s,
                battery_start_c=b0,
                battery_end_c=thermal(),
                engine_log=[
                    l
                    for l in logs
                    if any(
                        k in l
                        for k in (
                            "minicpm_v47:",
                            "HTP0 model buffer",
                            "expert streaming ON",
                            "bmoe: image:",
                            "bmoe: answer:",
                            "phase=session-ready",
                            "O_DIRECT returns",
                        )
                    )
                ],
            )
            assert (
                s["n_prompt"] == r["usage"]["prompt_tokens"]
                and s["tokens"] == r["usage"]["completion_tokens"]
                and not s["cancelled"]
            )
            assert r["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
            assert any("expert_cache=2048 " in l for l in r["engine_log"]) and any(
                "HTP0 model buffer" in l for l in r["engine_log"]
            )
            if case == "image":
                assert any("bmoe: image:" in l for l in logs)
            file.write_text(
                json.dumps(r, ensure_ascii=False, indent=2), encoding="utf8"
            )
            print(
                i,
                case,
                s["n_prompt"],
                s["tokens"],
                round(s["prefill_tps"], 2),
                round(s["tok_s"], 2),
                r["ttft_s"],
                flush=True,
            )
        finally:
            shell(
                f'cd {root} && p=$(cat {log}.pid) && if [ "$(readlink /proc/$p/exe)" = "{root}/libbmoe-server.so" ]; then kill "$p"; fi'
            )
            proc.wait(timeout=30)
finally:
    subprocess.run([adb, "forward", "--remove", f"tcp:{port}"], check=True)
