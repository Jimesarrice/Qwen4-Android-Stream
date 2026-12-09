"""Run the independently built DSpark placement experiment on an installed MiniCPM backend."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import REMOTE, profile_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--adb", default="adb")
    parser.add_argument("--placement", choices=("htp", "last", "full"), required=True)
    parser.add_argument("--profile", choices=("default", "draft2"), default="default")
    args = parser.parse_args()

    lab = REMOTE + "/draft-opencl-experiment"
    lib = REMOTE + "/arm64-v8a"
    weights = profile_weights(args.adb, args.profile)
    subprocess.run([args.adb, "shell", "mkdir", "-p", lab], check=True)
    for name in ("runner.jar", "libggml-opencl.so", "libhybridjni.so"):
        subprocess.run([args.adb, "push", "--sync", args.build / name, lab + "/" + name], check=True,
                       stdout=sys.stderr)
    env = [f"LD_LIBRARY_PATH={lab}:{lib}", f"CLASSPATH={lab}/runner.jar",
           f"MINICPM_EXPERIMENT_JNI={lab}/libhybridjni.so"]
    if args.placement != "htp":
        env.append(f"MINICPM_DRAFT_OPENCL={lab}/libggml-opencl.so")
    if args.placement == "last":
        env.append("MINICPM_CL_SUBSET='blk[.]4[.].*'")
    cmd = (f"cd {lab} && export {' '.join(env)} && exec app_process /system/bin "
           f"com.mobiinfer.demo.LlamaEngine {lib} {weights} 12700 2048")
    request = json.dumps({"prompt": args.prompt, "max_tokens": 128}) + "\n"
    subprocess.run([args.adb, "shell", "-T", cmd], input=request.encode(), check=True)


if __name__ == "__main__":
    main()
