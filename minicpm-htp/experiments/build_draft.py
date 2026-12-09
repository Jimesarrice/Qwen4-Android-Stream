"""Build an isolated MiniCPM v0.4.7 DSpark/OpenCL experiment with a Windows Android SDK."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
JNI = Path("Android-App/MobiInfer-Android/app/src/main/cpp")
OPENCL = Path("ggml/src/ggml-opencl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "libs", "ndk", "sdk", "headers", "opencl-lib", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    compiler = args.ndk / "toolchains/llvm/prebuilt/windows-x86_64/bin/clang++.exe"
    with tempfile.TemporaryDirectory() as temp:
        stage = Path(temp)
        for rel in (OPENCL / "ggml-opencl.cpp", JNI / "minicpm47_runtime.cpp"):
            (stage / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(source / rel, stage / rel)
        subprocess.run(["git", "apply", HERE / "draft-opencl.patch"], cwd=stage, check=True)
        for kernel in (source / OPENCL / "kernels").glob("*.cl"):
            lines = kernel.read_text(encoding="utf-8").splitlines(True)
            (stage / (kernel.name + ".h")).write_bytes(
                "".join('R"(' + line + ')"\n' for line in lines).encode())
        includes = [source / p for p in ("ggml/include", "ggml/src", "include", "common",
                    "vendor", "tools/server", "tools/mtmd", "tools/omni", "tools/omni/voxcpm2",
                    ".", JNI, OPENCL)]
        base = [compiler, "--target=aarch64-linux-android29", "-std=c++17", "-O2", "-fPIC",
                "-static-libstdc++", "-ffunction-sections", "-fdata-sections"]
        base.extend("-I" + str(p) for p in [stage, args.headers, *includes])
        link = ["-L" + str(args.libs), "-shared", "-Wl,-z,defs"]
        flags = ["GGML_BACKEND_DL", "GGML_OPENCL_TARGET_VERSION=300", "GGML_OPENCL_EMBED_KERNELS",
                 "GGML_OPENCL_SOA_Q", "GGML_OPENCL_USE_ADRENO_KERNELS"]
        subprocess.run([*base, *("-D" + f for f in flags), stage / OPENCL / "ggml-opencl.cpp",
                        *link, "-lggml-base", args.opencl_lib, "-Wl,-soname,libggml-opencl.so",
                        "-o", out / "libggml-opencl.so"], check=True)
        subprocess.run([*base, stage / JNI / "minicpm47_runtime.cpp", source / JNI / "llama_jni.cpp",
                        *link, "-landroid", "-llog", "-lmobiinfer", "-lllama-common", "-lmtmd",
                        "-lllama", "-lggml", "-lggml-base", "-Wl,-Bsymbolic-functions",
                        "-Wl,-soname,libhybridjni.so", "-o", out / "libhybridjni.so"], check=True)

        bridge = (HERE.parent / "LlamaEngine.java").read_text(encoding="utf-8")
        original = 'new File(lib, "libmobiinfer.so").getAbsolutePath()'
        if bridge.count(original) != 1:
            raise ValueError("JNI adapter load site changed")
        java = stage / "LlamaEngine.java"
        java.write_text(bridge.replace(original, 'System.getenv("MINICPM_EXPERIMENT_JNI")'),
                        encoding="utf-8")
        android = args.sdk / "platforms/android-36/android.jar"
        subprocess.run(["javac", "--release", "11", "-encoding", "UTF-8", "-cp", android,
                        "-d", stage, java], check=True)
        subprocess.run([args.sdk / "build-tools/36.0.0/d8.bat", "--min-api", "30", "--lib",
                        android, "--output", out / "runner.jar", stage / "com/mobiinfer/demo/LlamaEngine.class"],
                       check=True)


if __name__ == "__main__":
    main()
