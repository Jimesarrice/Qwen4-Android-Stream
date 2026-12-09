"""Fetch the pinned Unsloth GGUF shards with resumable ranges and SHA-256 verification."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import argparse

ROOT = Path(__file__).resolve().parent
CHUNK = 32 << 20


def fetch(entry, dest):
    target = dest / Path(entry['Path']).name
    def verified(path):
        if not path.exists() or path.stat().st_size != entry['Size']:
            return False
        with path.open('rb') as f:
            return hashlib.file_digest(f, 'sha256').hexdigest() == entry['Sha256']
    if verified(target):
        return
    if target.exists():
        raise RuntimeError(f'Existing file failed verification: {target}')
    repo = entry.get('Repository', 'unsloth/Qwen4-35B-A3B-GGUF')
    url = f"https://www.modelscope.cn/models/{repo}/resolve/{entry['Revision']}/{entry['Path']}"
    partial = target.with_suffix('.partial')
    checkpoint = target.with_suffix('.ranges')
    size = entry['Size']
    done = set(checkpoint.read_text().splitlines()) if checkpoint.exists() and partial.exists() and partial.stat().st_size == size else set()
    if not done:
        checkpoint.write_text('')
        with partial.open('wb') as f:
            f.truncate(size)
    def chunk(start):
        end = min(start + CHUNK, size) - 1
        tmp = dest / f'{target.stem}.{start}.tmp'
        try:
            status = subprocess.check_output(['curl', '-fsSL', '--retry', '4', '--connect-timeout', '15', '--max-time', '220', '-r', f'{start}-{end}', '-o', str(tmp), '-w', '%{http_code}', url + f'?range_start={start}'], text=True)
            if status != '206' or tmp.stat().st_size != end-start+1:
                raise ValueError(f'Unexpected range response at {start}')
            with partial.open('r+b') as f, tmp.open('rb') as src:
                f.seek(start)
                shutil.copyfileobj(src, f, 1 << 20)
            return start
        finally:
            tmp.unlink(missing_ok=True)
    offsets = range(0, size, CHUNK)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool, checkpoint.open('a') as log:
        jobs = [pool.submit(chunk, n) for n in offsets if str(n) not in done]
        for i, job in enumerate(concurrent.futures.as_completed(jobs), len(done)+1):
            print(job.result(), file=log, flush=True)
            if i % 32 == 0:
                print(f'{target.name}: {i}/{len(offsets)}', flush=True)
    if not verified(partial):
        checkpoint.unlink()
        raise ValueError(f'SHA-256 mismatch for {target.name}')
    partial.rename(target)
    checkpoint.unlink()
    print('Verified', target, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('destination', nargs='?', type=Path)
    parser.add_argument('--minicpm', action='store_true')
    args = parser.parse_args()
    destination = args.destination or (ROOT / 'models' / 'minicpm' if args.minicpm else ROOT / 'models')
    destination.mkdir(parents=True, exist_ok=True)
    for item in json.loads((ROOT / ('minicpm.json' if args.minicpm else 'model.json')).read_text()):
        fetch(item, destination)
