"""Generate tokenizer reference IDs from the local Strata implementation."""
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent / 'Strata-main-0.2.28/terminal/tools'))
from strata_tokenizer import Tokenizer

model = next((root / 'models').glob('*00001-of-00002.gguf'))
tok = Tokenizer.from_gguf(model)
texts = ['安卓端推理，17 加 25 等于几？', "We're decoding Qwen4 on ARM64.", 'x = 42  # café 👋', 'e\u0301和é']
# Find a word where the Qwen4 whole-piece rule actually changes the segmentation.
for i in range(1000, len(tok.tokens)):
    word = tok.tokens[i]
    if len(word) < 3 or tok._bpe(word) == [word]:
        continue
    s = tok.decode([i])
    if '\ufffd' not in s and '\n' not in s and '\r' not in s and tok.encode(s) == [i]:
        tok.ignore_merges = False
        tok.clear_caches()
        changed = tok.encode(s) != [i]
        tok.ignore_merges = True
        tok.clear_caches()
        if changed:
            texts.append(s)
            break
else:
    raise AssertionError('No whole-piece regression case found')
(root / 'build-native/probes.txt').write_bytes(('\n'.join(texts) + '\n').encode())
(root / 'build-native/reference.json').write_text(json.dumps([{'text': s, 'ids': tok.encode(s)} for s in texts], ensure_ascii=False), encoding='utf-8')
