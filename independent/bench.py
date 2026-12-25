"""Run both 128-token device benchmarks through the same entry point as chat."""
import argparse
import json
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

from prepare import QUESTIONS
from run import DEFAULT_TOKENIZER
from summarize import summarize
from tokenizers import Tokenizer
from qwen4_codec import load_qwen4_codec

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--repeat", type=int, default=1)
    args, flags = parser.parse_known_args()
    if args.repeat < 1:
        parser.error("repeat must be positive")
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    def option(name, default):
        return flags[flags.index(name) + 1] if name in flags else default

    adb = [option("--adb", shutil.which("adb") or "D:/Program Files/Android/Sdk/platform-tools/adb.exe")]
    if "--serial" in flags:
        adb.extend(["-s", option("--serial", None)])
    build_dir = Path(option("--build-dir", ROOT / "build"))
    def prop(name):
        return subprocess.check_output(adb + ["shell", "getprop", name], text=True).strip()
    def power_state():
        battery = subprocess.check_output(adb + ["shell", "dumpsys", "battery"],text=True)
        return [line.strip() for line in battery.splitlines() if line.lstrip().startswith(("temperature:", "level:"))]
    binaries = [build_dir / "qstream", *sorted(build_dir.glob("v*/libqstream_skel.so"))]
    hashes = {str(p.relative_to(build_dir)): hashlib.sha256(p.read_bytes()).hexdigest() for p in binaries}
    config = {"flags": flags, "repeat": args.repeat, "soc": prop("ro.soc.model"),
              "product": prop("ro.product.model"), "os_build": prop("ro.build.fingerprint"),
              "build_sha256": hashes, "battery_before": power_state()}
    config_path = folder / "config.json"
    config_path.write_text(json.dumps(config,indent=2), encoding="utf8")
    for trial in range(1, args.repeat + 1):
        for name, question in QUESTIONS.items():
            base = folder / f"{name}-{trial}"
            command = [sys.executable, "-X", "utf8", str(ROOT / "run.py"), question, *flags,
                       "--new", "128", "--tokens-out", str(base.with_suffix(".tokens"))]
            with base.with_suffix(".log").open("wb") as log, base.with_suffix(".txt").open("wb") as output:
                subprocess.run(command, stdout=output, stderr=log, check=True)
    config["battery_after"] = power_state()
    config_path.write_text(json.dumps(config,indent=2), encoding="utf8")
    tokenizer_path = DEFAULT_TOKENIZER
    if "--tokenizer" in flags:
        tokenizer_path = Path(flags[flags.index("--tokenizer") + 1])
    summary = summarize(folder, load_qwen4_codec(tokenizer_path) or Tokenizer.from_file(str(tokenizer_path)))
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(summary["summary"], indent=2))


if __name__ == "__main__":
    main()
