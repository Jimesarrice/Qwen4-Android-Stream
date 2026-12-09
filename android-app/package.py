"""Add the application bytecode, runtime and model manifest to the AAPT2 output."""

from pathlib import Path
import shutil
import sys
from zipfile import ZipFile, ZIP_DEFLATED

engine, work, native = map(Path, sys.argv[1:])
unsigned = work / "unsigned.apk"
shutil.copyfile(work / "resources.apk", unsigned)
with ZipFile(unsigned, "a", ZIP_DEFLATED, compresslevel=6) as apk:
    apk.write(work / "dex/classes.dex", "classes.dex")
    apk.write(engine / "dist/app/libqwen4-service.so", "lib/arm64-v8a/libqwen4-service.so")
    apk.write(engine / "model.json", "assets/model.json")
    apk.write(engine / "minicpm.json", "assets/minicpm.json")
    for library in sorted(native.glob("*.so")):
        apk.write(library, "lib/arm64-v8a/" + library.name)
    apk.write(native / "qwen4-stream", "lib/arm64-v8a/libqwen4-launcher.so")
    apk.write(native / "npu/libggml-hexagon.so", "lib/arm64-v8a/libqwen4-htp-host.so")
    for version in (73, 75, 79, 81):
        name = f"libggml-htp-v{version}.so"
        apk.write(native / "npu" / name, "assets/dsp/" + name)
    apk.write(engine / "LICENSE", "assets/licenses/LICENSE-Qwen4-Android-Stream.txt")
    for license_file in sorted((engine / "dist").glob("*.txt")):
        apk.write(license_file, "assets/licenses/" + license_file.name)
