"""Deploy or use the optional MiniCPM Q2_K text backend over ADB (Windows SDK)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fetch_model import fetch

REMOTE = "/data/local/tmp/minicpm47-q2-v047"
APK_URL = "https://github.com/IPADS-SAI/Mobiinfer-Android/releases/download/v0.4.7/MobiInfer-Android-v0.4.7.apk"
APK_SHA = "3330de3de02f06b487508da078a4a99172ab84f8969f7cf0823788566c8c3caa"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def install(adb, sdk, cache):
    entries = json.loads((HERE / "weights.json").read_text(encoding="utf-8-sig"))
    cache.mkdir(parents=True, exist_ok=True)
    apk = cache / "app.apk"
    if not apk.exists():
        partial = cache / "app.apk.partial"
        subprocess.run(["curl.exe", "-fLsS", "--retry", "3", "-o", partial, APK_URL], check=True)
        if digest(partial) != APK_SHA:
            raise ValueError("MobiInfer APK checksum mismatch")
        partial.replace(apk)
    if digest(apk) != APK_SHA:
        raise ValueError(f"Unexpected APK checksum: {apk}")
    for entry in entries:
        folder = cache / "weights" / Path(entry["Path"]).parent
        folder.mkdir(parents=True, exist_ok=True)
        fetch(entry, folder)

    with tempfile.TemporaryDirectory() as temp:
        stage = Path(temp)
        libs = stage / "arm64-v8a"
        libs.mkdir()
        with ZipFile(apk) as archive:
            for item in archive.namelist():
                if item.startswith("lib/arm64-v8a/") and item.endswith(".so"):
                    with archive.open(item) as src, (libs / Path(item).name).open("wb") as dst:
                        shutil.copyfileobj(src, dst)
        android = sdk / "platforms/android-36/android.jar"
        subprocess.run(["javac", "--release", "11", "-encoding", "UTF-8", "-cp", android,
                        "-d", stage, HERE / "LlamaEngine.java"], check=True)
        runner = stage / "runner.jar"
        subprocess.run([sdk / "build-tools/36.0.0/d8.bat", "--min-api", "30", "--lib", android,
                        "--output", runner, stage / "com/mobiinfer/demo/LlamaEngine.class"], check=True)
        subprocess.run([adb, "shell", "mkdir", "-p", REMOTE], check=True)
        # Push only pinned files; local benchmark overrides must never travel with weights.
        for folder in ("weights/dense", "weights/experts"):
            subprocess.run([adb, "shell", "mkdir", "-p", f"{REMOTE}/{folder}"], check=True)
        for entry in entries:
            rel = "weights/" + entry["Path"]
            subprocess.run([adb, "push", "--sync", "-Z", cache / rel, f"{REMOTE}/{rel}"], check=True)
        subprocess.run([adb, "push", "-Z", libs, REMOTE + "/"], check=True)
        subprocess.run([adb, "push", runner, REMOTE + "/"], check=True)
        checks = "".join(f"{e['Sha256']}  weights/{e['Path']}\n" for e in entries)
        subprocess.run([adb, "shell", "-T", f"cd {REMOTE} && sha256sum -c -"],
                       input=checks.encode(), check=True)


def profile_weights(adb, profile):
    if profile == "default":
        return REMOTE + "/weights"
    # The runtime reads its config next to the dense GGUF. Keep distinct layouts
    # so selecting a profile never rewrites a config used by another session.
    root = f"{REMOTE}/profiles/{profile}"
    dense = f"{REMOTE}/weights/dense"
    names = ("minicpm47-q2kdense-q1exp-30tps.gguf", "dspark-MiniCPM-V-4_7-q2k-q4km.gguf")
    setup = [f"mkdir -p {root}/dense", f"ln -sfn {REMOTE}/weights/experts {root}/experts"]
    setup.extend(f"ln -sfn {dense}/{name} {root}/dense/{name}" for name in names)
    setup.append(f"cfg={root}/dense/runtime.json.$$ && cat > $cfg && mv $cfg {root}/dense/runtime.json")
    config = {"label": profile, "prefetch": 12, "draft_n_max": 2}
    subprocess.run([adb, "shell", "-T", " && ".join(setup)], input=json.dumps(config).encode(), check=True)
    return root


def generate(adb, prompt, limit, budget, profile, prefetch_workers=None):
    lib = REMOTE + "/arm64-v8a"
    weights = profile_weights(adb, profile)
    prefetch_env = ""
    if prefetch_workers is not None:
        if type(prefetch_workers) is not int or not 1 <= prefetch_workers <= 8:
            raise ValueError("Expected 1..8 expert prefetch workers")
        prefetch_env = f" LLAMA_MOE_PREFETCH_WORKERS={prefetch_workers}"
    command = (f"cd {REMOTE} && export LD_LIBRARY_PATH={lib} CLASSPATH={REMOTE}/runner.jar{prefetch_env}"
               f" && exec app_process /system/bin com.mobiinfer.demo.LlamaEngine"
               f" {lib} {weights} {budget} 2048")
    request = json.dumps({"prompt": prompt, "max_tokens": limit}).encode() + b"\n"
    with subprocess.Popen([adb, "shell", "-T", command], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as process:
        process.stdin.write(request)
        process.stdin.close()
        done = False
        for raw in process.stdout:
            if not raw.startswith(b'{"'):
                continue
            event = json.loads(raw)
            if "delta" in event:
                print(event["delta"], end="", flush=True)
            if event.get("done"):
                print("\n" + json.dumps(event), flush=True)
                done = True
        if process.wait() or not done:
            raise RuntimeError("Inference ended without a complete reply; inspect the device runtime.log")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, default=Path(os.getenv("ANDROID_HOME") or r"D:\Program Files\Android\Sdk"))
    commands = parser.add_subparsers(dest="action", required=True)
    setup = commands.add_parser("install")
    setup.add_argument("--cache", type=Path, default=HERE.parent / "models/minicpm-htp")
    query = commands.add_parser("run")
    query.add_argument("prompt")
    query.add_argument("--tokens", type=int, default=128)
    query.add_argument("--budget", type=int, help="Upstream memory budget in decimal MB")
    query.add_argument("--profile", choices=["default", "draft2"], default="default")
    query.add_argument("--prefetch-workers", type=int, choices=range(1, 9),
                       help="Asynchronous expert read workers (upstream default when omitted)")
    args = parser.parse_args()
    adb = args.sdk / "platform-tools/adb.exe"
    if args.action == "install":
        install(adb, args.sdk, args.cache)
    else:
        budget = args.budget if args.budget is not None else (12700 if args.profile == "draft2" else 10000)
        if not 1 <= args.tokens < 2048 or not 5200 <= budget <= 13000:
            parser.error("Expected 1..2047 output tokens and a 5200..13000 MB budget")
        generate(adb, args.prompt, args.tokens, budget, args.profile, args.prefetch_workers)
