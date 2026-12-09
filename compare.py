"""Run an ABBA comparison on a phone already installed with device.ps1."""
import argparse
import json
import re
import shlex
from pathlib import Path
import subprocess
import time
import urllib.request

from bench import measure

ROOT = '/data/local/tmp/qwen4-stream'
PROMPT = 'Write the numbers from 1 to 20, separated by commas.'


def compare(adb, results, mode_pair, tokens, prompt, cache_mib=None, projection_only=False,
            root=ROOT, routed_dir=None, single_pass=False):
    quant_folders = {'hybrid-iq2-xxs': 'iq2-xxs', 'hybrid-iq1-m': 'iq1-m', 'hybrid-iq1-m-6t': 'iq1-m',
                     'hybrid-iq1-s': 'iq1-s', 'hybrid-iq1-m-integer': 'iq1-m'}
    quant_trial = any(mode in quant_folders for mode in mode_pair)
    device_root = root.rstrip('/')
    root = shlex.quote(root)
    def shell(command):
        for attempt in range(3):
            result = subprocess.run([adb, 'shell', command], text=True, encoding='utf-8', capture_output=True)
            if result.returncode == 0:
                return result.stdout.strip()
            if attempt == 2 or not any(msg in result.stderr for msg in ('daemon', 'offline', 'device not found')):
                raise RuntimeError(result.stderr or f'ADB shell failed ({result.returncode})')
            time.sleep(1)

    def battery_temperature_c():
        reading = re.search(r'^\s*temperature:\s*(-?\d+)\s*$', shell('dumpsys battery'), re.MULTILINE)
        return int(reading[1]) / 10 if reading else None

    results.mkdir(parents=True, exist_ok=False)
    port = subprocess.check_output([adb, 'forward', 'tcp:0', 'tcp:18766'], text=True).strip()
    try:
        modes = list(mode_pair) if single_pass else [*mode_pair, *reversed(mode_pair)]
        for i, mode in enumerate(modes, 1):
            log = f'compare-{time.time_ns()}.log'
            base = f'cd {root} && export LD_LIBRARY_PATH=$PWD && '
            if projection_only:
                base += 'export Q4_FULL_QSA=1 && '
            if cache_mib is not None:
                base += f'export Q4_CACHE_CAP_MIB={cache_mib} && '
            hybrid = mode.startswith('hybrid')
            width = {'hybrid-64': 64, 'hybrid-128': 128, 'hybrid-prefetch': 128, 'hybrid-adaptive': 128,
                     'hybrid-adjacent': 128, 'hybrid-256': 256,
                     'hybrid-routed-cpu': 128, 'hybrid-routed-htp': 128,
                     'hybrid-routed-skip': 128, 'hybrid-routed-min16': 128}.get(mode)
            if any(m in ('hybrid-routed-skip', 'hybrid-routed-min16') for m in mode_pair):
                base += 'export Q4_ROUTED_TRACE_IO=1 && '
            if mode == 'hybrid-iq1-m-integer':
                base += 'export Q4_IQ2_SIGNED_GRID=integer && '
            if mode == 'hybrid-iq1-m-6t':
                base += 'export Q4_DECODE_THREADS=6 && '
            if mode.startswith('hybrid-decode'):
                width = 128
                threads = int(mode.split('-')[2][:-1])
                base += f'export Q4_DECODE_THREADS={threads} && '
                if 'mtp' in mode:
                    base += 'export Q4_MTP_WIDTH=2 && '
                if 'qkv' in mode:
                    base += 'export Q4_HTP_QKV=1 && '
                if 'slots' in mode:
                    base += 'export Q4_DECODE_SLOTS=1 && '
            if mode == 'hybrid-weights' or mode.startswith('hybrid-ranked'):
                width = 128
                if mode == 'hybrid-ranked-reuse':
                    base += 'export Q4_ROUTED_REUSE=1 && '
                if mode == 'hybrid-ranked-capture':
                    base += 'export Q4_ROUTED_CAPTURE_INPUTS=$PWD/weights && '
                if mode.startswith('hybrid-ranked'):
                    base += 'export Q4_ROUTED_DECODE_RANKED=1 && '
                base += (f'export Q4_ROUTED_DIR={shlex.quote(routed_dir)} Q4_ROUTED_DEVICE=HTP0 '
                         'Q4_ROUTED_WEIGHT_TRIAL=1 Q4_ROUTED_SKIP_IQ=1 && ')
            if mode.startswith('hybrid-routed-'):
                backend = 'CPU' if mode.endswith('cpu') else 'HTP0'
                base += f'export Q4_ROUTED_DIR={shlex.quote(routed_dir)} Q4_ROUTED_DEVICE={backend} && '
                skip = mode in ('hybrid-routed-skip', 'hybrid-routed-min16')
                min_hits = 16 if mode == 'hybrid-routed-min16' else 1
                base += f'export Q4_ROUTED_SKIP_IQ={int(skip)} Q4_ROUTED_MIN_HITS={min_hits} && '
            if mode == 'hybrid-gate-up' or mode in quant_folders:
                width = 128
            if mode == 'hybrid-adjacent':
                base += 'export Q4_ADJACENT_READ=1 && '
            if mode == 'hybrid-prefetch':
                base += 'export Q4_PREFETCH_EXPERTS=1 && '
            elif mode == 'hybrid-adaptive':
                base += 'export Q4_PREFETCH_EXPERTS=adaptive && '
            if width:
                base += f'export Q4_HYBRID_UBATCH={width} && '
            flag = ' --hybrid' if hybrid else {'baseline': ' --baseline', 'npu': ' --npu', 'npu-wide': ' --npu-wide', 'tuned': ''}[mode]
            model_folder = 'paired' if mode == 'hybrid-gate-up' else quant_folders.get(mode, 'models')
            cmd = f'{base}echo $$ >{log}.pid && exec ./qwen4-stream serve {model_folder}/*00001-of*.gguf{flag} >{log} 2>&1'
            if mode.startswith('hybrid-decode') or any('reuse' in m for m in mode_pair) or 'hybrid-gate-up' in mode_pair or quant_trial:
                start_temperature = battery_temperature_c()
            proc = subprocess.Popen([adb, 'shell', cmd])
            try:
                for _ in range(180):
                    if proc.poll() is not None:
                        raise RuntimeError(shell(f'cd {root} && tail -20 {log}'))
                    tail = shell(f'cd {root} && tail -16 {log} 2>/dev/null || true')
                    if 'failed to load model' in tail or 'Could not load the Hexagon backend' in tail:
                        raise RuntimeError(tail)
                    if 'session-ready' in tail:
                        break
                    time.sleep(1)
                else:
                    raise TimeoutError('Model did not become ready')
                if width:
                    # Subscribe before the request. The server is private to this trial.
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/events', timeout=15) as events:
                        result = measure(prompt, tokens, int(port))
                        event = b''
                        deadline = time.monotonic() + 30
                        for line in events:
                            if time.monotonic() > deadline:
                                break
                            if line.startswith(b'event:'):
                                event = line[6:].strip()
                            elif event == b'done' and line.startswith(b'data:'):
                                result['engine_summary'] = json.loads(line[5:])
                                break
                        if 'engine_summary' not in result:
                            raise RuntimeError('Missing engine timing summary')
                        summary = result['engine_summary']
                        if (summary['cancelled'] or summary['tokens'] != result['usage']['completion_tokens']
                                or summary['n_prompt'] != result['usage']['prompt_tokens']):
                            raise RuntimeError('Summary does not match the completed request')
                else:
                    result = measure(prompt, tokens, int(port))
                result['mode'] = mode
                result['trial'] = i
                pid = int(shell(f'cat {root}/{log}.pid'))
                if quant_trial:
                    model_paths = shell(f"tr '\\0' '\\n' </proc/{pid}/cmdline").splitlines()
                    expected_path = shell(f'realpath {root}/{model_folder}/*00001-of*.gguf')
                    if expected_path != model_paths[model_paths.index('-m') + 1]:
                        raise RuntimeError('Loaded first shard does not match selected quantization')
                    result['model_path'] = expected_path
                    if 'hybrid-iq1-m-integer' in mode_pair:
                        lines = shell(f'cd {root} && cat {log}').splitlines()
                        cpu_lib = f'{device_root}/libggml-cpu-android_armv9.2_2.so'
                        if not any(line.endswith(f'loaded CPU backend from {cpu_lib}') for line in lines):
                            raise RuntimeError('IQ2 trial loaded an unexpected CPU backend')
                        result['iqdot_log'] = [line for line in lines if line.startswith('q4-iqdot:')]
                        enabled = 'q4-iqdot: integer block reduction enabled' in result['iqdot_log']
                        if enabled != (mode == 'hybrid-iq1-m-integer'):
                            raise RuntimeError('Unexpected IQ2 kernel selection')
                result['memory_kib'] = {line.split(':')[0]: int(line.split()[1]) for line in
                                        shell(f'cat /proc/{pid}/status').splitlines() if line.startswith(('VmHWM:', 'VmRSS:'))}
                result['engine_log'] = [line for line in shell(f'cat {root}/{log}').splitlines() if
                                        any(key in line for key in ('q4_lite:', 'CPU backend from', 'row-stream —',
                                            'expert streaming ON', 'answer:', 'phase=session-ready', 'left mmap', 'HTP0 model buffer', 'HTP0 new session', 'Hexagon Arch version', 'graph: nodes', 'Qwen4 vocabulary', 'predict-prefetch', 'q4-gpu:', 'q4-qsa:', 'q4-adjacent-read:', 'q4-routed:', 'q4-demand:', 'q4-read:', 'q4-decode:', 'q4-dense:', 'q4-slots:', 'MTP', 'mtp:'))]
                if quant_trial:
                    decode_threads = 6 if mode == 'hybrid-iq1-m-6t' else 4
                    marker = f'q4-decode: threads={decode_threads} batch_threads=4 mtp_width=0'
                    if marker not in result['engine_log']:
                        raise RuntimeError('Quant trial did not use requested thread counts')
                if 'hybrid-gate-up' in mode_pair:
                    result['gate_up_log'] = [line for line in shell(f'cat {root}/{log}').splitlines()
                                             if line.startswith('q4-gate-up:')]
                    fused = mode == 'hybrid-gate-up'
                    projection = 'gate_up' if fused else 'gate'
                    expected = {f'q4-gate-up: layer={i} rows={1024 if fused else 512} tensor=blk.{i}.ffn_{projection}_exps.weight'
                                for i in range(8)}
                    if set(result['gate_up_log']) != expected:
                        raise RuntimeError(f'IQ2_S decode graph mismatch: {result["gate_up_log"]}')
                if any('reuse' in m for m in mode_pair) or 'hybrid-gate-up' in mode_pair or quant_trial:
                    result['battery_c_before_load'] = start_temperature
                    result['battery_c_after_request'] = battery_temperature_c()
                if mode == 'hybrid-weights' or mode.startswith('hybrid-ranked'):
                    lines = shell(f'cat {root}/{log}').splitlines()
                    result['weight_log'] = [l for l in lines if l.startswith('q4-weight:')]
                    expected = ((3, 158, 512), (18, 24, 512)) if mode.startswith('hybrid-ranked') else ((0, 227, 320), (8, 220, 512))
                    for layer, expert, inner in expected:
                        if f'q4-weight: layer={layer} expert={expert} Q4_0 inner={inner}' not in result['weight_log']:
                            raise RuntimeError('Modified expert was not loaded')
                    if not any(' width=1 replaced=' in l for l in result['weight_log']):
                        raise RuntimeError('No modified expert used in single-token decode')
                    if mode == 'hybrid-ranked-reuse':
                        result['reuse_log'] = [line for line in lines if line.startswith('q4-reuse:')]
                        for layer, expert, _ in expected:
                            if any(f'layer={layer} width=1 replaced=' in l for l in result['weight_log']):
                                marker = f'q4-reuse: layer={layer} expert={expert} single graph allocated'
                                if result['reuse_log'].count(marker) != 1:
                                    raise RuntimeError(f'Unexpected graph allocation count for layer {layer}')
                if mode.startswith('hybrid-decode'):
                    result['battery_c_before_load'] = start_temperature
                    result['battery_c_after_request'] = battery_temperature_c()
                    if not any(f'q4-decode: threads={threads} ' in line for line in result['engine_log']):
                        raise RuntimeError('Decode configuration missing from launcher log')
                    if 'mtp' in mode and result['engine_summary']['mtp_drafted'] == 0:
                        raise RuntimeError('Requested MTP but engine did not draft')
                    timing = result['engine_summary']
                    result['decode_with_draft_tps'] = 1 / (1 / timing['tok_s'] + timing['mtp_draft_s_tok'])
                    if 'qkv' in mode:
                        for batch in (1, width):
                            marker = f'q4-dense: qkv layer=0 width={batch} weight=HTP0 output=HTP0'
                            if marker not in result['engine_log']:
                                raise RuntimeError(f'QKV allocation on HTP0 was not confirmed at width {batch}')
                    if 'slots' in mode and not any('q4-slots:' in line for line in result['engine_log']):
                        raise RuntimeError('Single-token CPU expert kernel did not execute')
                if mode.startswith('hybrid-routed-'):
                    for layer in (0, 8):
                        prefix = rf'layer={layer} expert=\d+'
                        trace = '\n'.join(result['engine_log'])
                        calls = re.findall(rf'q4-routed: {prefix} device=(\w+) hits=(\d+)', trace)
                        if len(calls) != result['usage']['prompt_tokens'] // width:
                            raise RuntimeError(f'Unexpected routed decision count, layer {layer}, {backend}')
                        if any(dev != (backend if int(h) >= min_hits else 'IQ') for dev, h in calls):
                            raise RuntimeError(f'Wrong compute device for actual hits in layer {layer}')
                        if skip or 'q4-demand:' in trace:
                            demand = re.findall(rf'q4-demand: {prefix} hits=(\d+) skip=(\d+)', trace)
                            expected = [(h, str(int(skip and int(h) >= min_hits))) for _, h in calls]
                            if demand != expected:
                                raise RuntimeError(f'Demand and compute disagree in layer {layer}: {demand}, {calls}')
                            pending = False
                            for line in result['engine_log']:
                                if f'q4-demand: layer={layer} ' in line:
                                    pending = line.endswith('skip=1')
                                elif f'q4-routed: layer={layer} expert=' in line:
                                    pending = False
                                elif pending and f'q4-read: layer={layer} ' in line:
                                    raise RuntimeError(f'Unexpected read of an excluded expert: {line}')
                if mode == 'hybrid-adjacent' and not any('q4-adjacent-read:' in line for line in result['engine_log']):
                    raise RuntimeError('No adjacent demand transfer observed')
                if cache_mib is not None and not any(f'expert_cache={cache_mib} ' in line for line in result['engine_log']):
                    raise RuntimeError('Insufficient memory for the specified expert cache')
                if (mode.startswith('npu') or hybrid) and not any('HTP0 model buffer' in line for line in result['engine_log']):
                    raise RuntimeError('Requested HTP placement was not observed')
                if hybrid:
                    if not projection_only and not any('q4-qsa:' in line for line in result['engine_log']):
                        raise RuntimeError('Short-context QSA optimization was not observed')
                    gpu = [line for line in result['engine_log'] if 'q4-gpu:' in line]
                    if not any('completed PLE' in line and not line.endswith('tokens=1') for line in gpu) or any('CPU' in line for line in gpu):
                        raise RuntimeError(f'GPU projection was not confirmed: {gpu}')
                    if width and not any('completed PLE' in line and line.endswith(f'tokens={width}') for line in gpu):
                        raise RuntimeError(f'Full {width}-token GPU batch was not observed; use a longer prompt')
                (results/f'{i}-{mode}.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
                print(mode, result['ttft_s'], result['approx_stream_tok_s'], result['text'], flush=True)
            finally:
                shell(f'cd {root} && p=$(cat {log}.pid) && if [ "$(readlink /proc/$p/exe)" = "$PWD/libbmoe-server.so" ]; then kill "$p"; fi')
                proc.wait(timeout=30)
    finally:
        subprocess.run([adb, 'forward', '--remove', f'tcp:{port}'], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--adb', default='adb')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--decode8', nargs='+', choices=['4t', '6t', '8t', '4t-mtp', '6t-mtp', '4t-qkv', '6t-qkv', '4t-slots'],
                       help='compare Qwen4 decode threads, native MTP, HTP QKV, and CPU expert kernels')
    group.add_argument('--routed-dir', help='device directory with the two K expert sidecars')
    group.add_argument('--weight-variants-dir', help='device directory produced by tests/weight_variants.py')
    group.add_argument('--decode-ranked-dir', help='device directory with full-width layer3/expert158 and layer18/expert24')
    group.add_argument('--iq1-small', action='store_true', help='compare IQ1_M and IQ1_S models on the same backend')
    group.add_argument('--iq1-integer', action='store_true', help='compare ARM IQ2_XXS block reductions for IQ1_M')
    group.add_argument('--iq1-threads', action='store_true', help='compare four and six decode workers on IQ1_M')
    group.add_argument('--low-quant', action='store_true', help='compare IQ2_M, IQ2_XXS and IQ1_M GGUF on the same backend')
    group.add_argument('--gate-up', action='store_true', help='compare original and eight-layer paired GGUF under root/paired')
    group.add_argument('--reuse-ranked-dir', help='compare IQ, transient and reused single-token expert graphs')
    group.add_argument('--capture-ranked-dir', help='capture ranked expert activations in the trial root weights directory')
    group.add_argument('--routed-demand-dir', help='sidecar directory for threshold and IQ read comparisons')
    parser.add_argument('--root', default=ROOT, help='device installation used for all trials')
    parser.add_argument('--single-pass', action='store_true', help='one exploratory run per configuration')
    group.add_argument('--adjacent', action='store_true', help='compare single and paired adjacent demand reads')
    group.add_argument('--wide-prefill', action='store_true', help='compare 128 and 256 token hybrid microbatches (prompt >= 256 tokens)')
    group.add_argument('--prefetch', action='store_true', help='compare hybrid-128 with one predicted expert read per layer')
    group.add_argument('--adaptive', action='store_true', help='compare fixed prefetch with a measured-usefulness cutoff')
    group.add_argument('--adaptive-vs-off', action='store_true', help='compare adaptive prefetch against the default hybrid-128')
    group.add_argument('--hybrid-batch', action='store_true', help='compare 64 and 128 token hybrid microbatches (prompt >= 128 tokens)')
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
    if args.decode8:
        pair = tuple('hybrid-decode-' + mode for mode in args.decode8)
    elif args.iq1_small:
        pair = ('hybrid-iq1-m', 'hybrid-iq1-s')
    elif args.iq1_integer:
        pair = ('hybrid-iq1-m', 'hybrid-iq1-m-integer')
    elif args.iq1_threads:
        pair = ('hybrid-iq1-m', 'hybrid-iq1-m-6t')
    elif args.low_quant:
        pair = ('hybrid-128', 'hybrid-iq2-xxs', 'hybrid-iq1-m')
    elif args.gate_up:
        pair = ('hybrid-128', 'hybrid-gate-up')
    elif args.capture_ranked_dir:
        pair = ('hybrid-ranked-capture',)
    elif args.reuse_ranked_dir:
        pair = ('hybrid-128', 'hybrid-ranked', 'hybrid-ranked-reuse')
    elif args.decode_ranked_dir:
        pair = ('hybrid-128', 'hybrid-ranked')
    elif args.weight_variants_dir:
        pair = ('hybrid-128', 'hybrid-weights')
    elif args.routed_demand_dir:
        pair = ('hybrid-routed-skip', 'hybrid-routed-htp', 'hybrid-routed-min16', 'hybrid-128')
    elif args.routed_dir:
        pair = ('hybrid-128', 'hybrid-routed-cpu', 'hybrid-routed-htp')
    elif args.wide_prefill:
        pair = ('hybrid-128', 'hybrid-256')
    elif args.adjacent:
        pair = ('hybrid-128', 'hybrid-adjacent')
    elif args.adaptive_vs_off:
        pair = ('hybrid-128', 'hybrid-adaptive')
    elif args.adaptive:
        pair = ('hybrid-prefetch', 'hybrid-adaptive')
    elif args.prefetch:
        pair = ('hybrid-128', 'hybrid-prefetch')
    elif args.hybrid_batch:
        pair = ('hybrid-64', 'hybrid-128')
    elif args.hybrid:
        pair = ('npu-wide', 'hybrid')
    elif args.npu:
        pair = ('tuned', 'npu')
    elif args.wide:
        pair = ('npu', 'npu-wide')
    elif args.combined:
        pair = ('tuned', 'npu-wide')
    compare(args.adb, args.output, pair, args.tokens, args.prompt, args.cache_mib, args.projection_only,
            args.root, args.capture_ranked_dir or args.reuse_ranked_dir or args.decode_ranked_dir or args.weight_variants_dir or args.routed_demand_dir or args.routed_dir, args.single_pass)

