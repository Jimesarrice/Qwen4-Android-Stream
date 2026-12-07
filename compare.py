"""Run an ABBA comparison on a phone already installed with device.ps1."""
import argparse
import json
from pathlib import Path
import subprocess
import time

from bench import measure

ROOT = '/data/local/tmp/qwen4-stream'
PROMPT = 'Write the numbers from 1 to 20, separated by commas.'


def compare(adb, results, mode_pair, tokens, prompt, cache_mib=None, projection_only=False):
    def shell(command):
        for attempt in range(3):
            result = subprocess.run([adb, 'shell', command], text=True, encoding='utf-8', capture_output=True)
            if result.returncode == 0:
                return result.stdout.strip()
            if attempt == 2 or not any(msg in result.stderr for msg in ('daemon', 'offline', 'device not found')):
                raise RuntimeError(result.stderr or f'ADB shell failed ({result.returncode})')
            time.sleep(1)
    results.mkdir(parents=True, exist_ok=False)
    port = subprocess.check_output([adb, 'forward', 'tcp:0', 'tcp:18766'], text=True).strip()
    try:
        control, candidate = mode_pair
        modes = [control, candidate, candidate, control]
        for i, mode in enumerate(modes, 1):
            log = f'compare-{time.time_ns()}.log'
            base = f'cd {ROOT} && export LD_LIBRARY_PATH=$PWD && '
            if projection_only:
                base += 'export Q4_FULL_QSA=1 && '
            if cache_mib is not None:
                base += f'export Q4_CACHE_CAP_MIB={cache_mib} && '
            flag = {'baseline': ' --baseline', 'npu': ' --npu', 'npu-wide': ' --npu-wide', 'hybrid': ' --hybrid', 'tuned': ''}[mode]
            cmd = f'{base}echo $$ >{log}.pid && exec ./qwen4-stream serve models/*00001-of*.gguf{flag} >{log} 2>&1'
            proc = subprocess.Popen([adb, 'shell', cmd])
            try:
                for _ in range(180):
                    if proc.poll() is not None:
                        raise RuntimeError(shell(f'cd {ROOT} && tail -20 {log}'))
                    tail = shell(f'cd {ROOT} && tail -16 {log} 2>/dev/null || true')
                    if 'failed to load model' in tail or 'Could not load the Hexagon backend' in tail:
                        raise RuntimeError(tail)
                    if 'session-ready' in tail:
                        break
                    time.sleep(1)
                else:
                    raise TimeoutError('Model did not become ready')
                result = measure(prompt, tokens, int(port))
                result['mode'] = mode
                result['trial'] = i
                pid = int(shell(f'cat {ROOT}/{log}.pid'))
                result['memory_kib'] = {line.split(':')[0]: int(line.split()[1]) for line in
                                        shell(f'cat /proc/{pid}/status').splitlines() if line.startswith(('VmHWM:', 'VmRSS:'))}
                result['engine_log'] = [line for line in shell(f'cat {ROOT}/{log}').splitlines() if
                                        any(key in line for key in ('q4_lite:', 'CPU backend from', 'row-stream —',
                                            'expert streaming ON', 'answer:', 'phase=session-ready', 'left mmap', 'HTP0 model buffer', 'HTP0 new session', 'Hexagon Arch version', 'graph: nodes', 'Qwen4 vocabulary', 'q4-gpu:', 'q4-qsa:'))]
                if cache_mib is not None and not any(f'expert_cache={cache_mib} ' in line for line in result['engine_log']):
                    raise RuntimeError('Insufficient memory for the specified expert cache')
                if (mode.startswith('npu') or mode == 'hybrid') and not any('HTP0 model buffer' in line for line in result['engine_log']):
                    raise RuntimeError('Requested HTP placement was not observed')
                if mode == 'hybrid':
                    if not projection_only and not any('q4-qsa:' in line for line in result['engine_log']):
                        raise RuntimeError('Short-context QSA optimization was not observed')
                    gpu = [line for line in result['engine_log'] if 'q4-gpu:' in line]
                    if not any('completed PLE' in line and not line.endswith('tokens=1') for line in gpu) or any('CPU' in line for line in gpu):
                        raise RuntimeError(f'GPU projection was not confirmed: {gpu}')
                (results/f'{i}-{mode}.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
                print(mode, result['ttft_s'], result['approx_stream_tok_s'], result['text'], flush=True)
            finally:
                shell(f'cd {ROOT} && p=$(cat {log}.pid) && if [ "$(readlink /proc/$p/exe)" = "{ROOT}/libbmoe-server.so" ]; then kill "$p"; fi')
                proc.wait(timeout=30)
    finally:
        subprocess.run([adb, 'forward', '--remove', f'tcp:{port}'], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--adb', default='adb')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--hybrid', action='store_true', help='compare wide HTP against GPU PLE and short-context QSA')
    group.add_argument('--wide', action='store_true', help='compare HTP with 16 versus 64 token microbatches and two-wave reads')
    group.add_argument('--npu', action='store_true', help='compare CPU streaming and HTP output projection')
    group.add_argument('--combined', action='store_true', help='compare tuned CPU against wide HTP streaming')
    parser.add_argument('--cache-mib', type=int, choices=range(1536, 5121, 128), metavar='MiB',
                        help='hold the expert cache constant for all trials')
    parser.add_argument('--projection-only', action='store_true', help='keep the original QSA indexer in hybrid mode')
    parser.add_argument('--tokens', type=int, default=32)
    parser.add_argument('--prompt', default=PROMPT)
    args = parser.parse_args()
    pair = ('baseline', 'tuned')
    if args.hybrid:
        pair = ('npu-wide', 'hybrid')
    elif args.npu:
        pair = ('tuned', 'npu')
    elif args.wide:
        pair = ('npu', 'npu-wide')
    elif args.combined:
        pair = ('tuned', 'npu-wide')
    compare(args.adb, args.output, pair, args.tokens, args.prompt, args.cache_mib, args.projection_only)

