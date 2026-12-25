"""Dependency-free packaging checks. No device or model files are accessed."""
import ast
import contextlib
import io
import json
from pathlib import Path
import runpy
import sys
import types
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for path in ROOT.glob("*.py"):
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

tokenizers = types.ModuleType("tokenizers")
tokenizers.Tokenizer = object
tiktoken = types.ModuleType("tiktoken")
tiktoken.__path__ = []
loader = types.ModuleType("tiktoken.load")
loader.load_tiktoken_bpe = lambda _: {}
with patch.dict(sys.modules, {"tokenizers": tokenizers, "tiktoken": tiktoken, "tiktoken.load": loader}):
    sys.path.insert(0, str(ROOT))
    namespace = runpy.run_path(str(ROOT / "run.py"), run_name="packaging_check")
    for args, expected, message in [
        (["--help"], 0, "--draft-low-floor"),
        (["test", "--draft-low-floor"], 2, "requires --draft and --adapt-draft"),
        (["test", "--draft-low-floor", "--adapt-draft"], 2, "requires --draft"),
    ]:
        output = io.StringIO()
        with patch.object(sys, "argv", ["run.py", *args]), contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            try:
                namespace["command_line"]()
            except SystemExit as exc:
                assert exc.code == expected, (args, exc.code, output.getvalue())
            else:
                raise AssertionError("parser unexpectedly reached device execution")
        assert message in output.getvalue(), output.getvalue()
    from qwen4_codec import Qwen4Codec
    codec = Qwen4Codec.__new__(Qwen4Codec)
    codec.id_to_special = {}
    parts = {1: b"\xe4", 2: b"\xb8\xad", 3: b"\xe6\x96", 4: b"\x87"}
    codec.model = types.SimpleNamespace(decode_single_token_bytes=parts.__getitem__)
    assert [codec.decode_stream(range(1, end)) for end in range(2, 6)] == ["", "中", "中", "中文"]
    assert codec.decode([1, 2, 3, 4]) == "中文"

tree = ast.parse((ROOT / "run.py").read_text(encoding="utf-8"))
gates = [node for node in ast.walk(tree) if isinstance(node, ast.If)
         and ast.unparse(node.test) == "args.draft_low_floor"]
assert len(gates) == 1
assert 'env[\'QSTREAM_DRAFT_LOW_FLOOR\'] = \'1\'' == ast.unparse(gates[0].body[0])
rows = json.loads((ROOT / "benchmarks/p8c75-results.json").read_text(encoding="utf-8-sig"))
assert len(rows) == 39 and sum(row["success"] for row in rows) == 36
assert all(row["device_memory_gb"] == 24 for row in rows if row["success"])
assert all(row["prefix128_equal"] for row in rows if row["label"].startswith("adapt24-"))
by_label = {row["label"]: row for row in rows}
old = sum(by_label[label]["decode_tps"] for label in ["adapt24-a1", "adapt24-a2"]) / 2
new = sum(by_label[label]["decode_tps"] for label in ["adapt24-l1", "adapt24-l2"]) / 2
assert abs(old - 15.178) < 1e-6 and abs(new - 18.1855) < 1e-6
assert 19.8 < (new / old - 1) * 100 < 19.9
print("SOURCE_AND_CLI_PASS")
