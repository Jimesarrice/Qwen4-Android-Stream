"""Summarize the two mirrored passes for each quantization and prompt."""
import argparse
import json
from pathlib import Path
from statistics import mean


def summarize(directory, order, mirrored=True):
    result = {}
    for lang in ('chinese', 'english'):
        trials = [json.loads(p.read_text(encoding='utf8')) for p in sorted((directory/lang).glob('*.json'))]
        if [t['mode'] for t in trials] != (order + order[::-1] if mirrored else order):
            raise ValueError(f'Unexpected trial order for {lang}')
        if len({t['prompt'] for t in trials}) != 1:
            raise ValueError('Mismatched prompts')
        result[lang] = {}
        for mode in order:
            samples = []
            for t in trials:
                if t['mode'] != mode:
                    continue
                s = t['engine_summary']
                if (s['tokens'] != 64 or s['cancelled']
                        or t['usage']['prompt_tokens_details']['cached_tokens'] != 0):
                    raise ValueError(f"Unexpected endpoint for {lang} {mode} trial {t['trial']}")
                samples.append(dict(end_cache_mib=s['cache_budget_mib'], decode_tps=s['tok_s'], prefill_tps=s['prefill_tps'], ttft_s=t['ttft_s'],
                                    read_mib_per_token=s['read_mib']/s['tokens'],
                                    compute_ms=1000*s['compute_s_tok'], stall_ms=1000*s['stall_s_tok'],
                                    cache_hit_pct=s['cache_hit_pct'], peak_rss_gib=t['memory_kib']['VmHWM']/2**20,
                                    battery_c_start=t['battery_c_before_load'], battery_c_end=t['battery_c_after_request']))
            result[lang][mode] = dict(samples=samples, mean={k:mean(s[k] for s in samples) for k in samples[0]})
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--iq1-integer', action='store_true', help='summarize matched IQ1_M kernel trials')
    args = parser.parse_args()
    if args.iq1_integer:
        modes = ['hybrid-iq1-m', 'hybrid-iq1-m-integer']
        result = summarize(args.directory, modes)
        for lang in result:
            trials = [json.loads(p.read_text(encoding='utf8')) for p in sorted((args.directory/lang).glob('*.json'))]
            result[lang]['identical_completions'] = len({(t['text'], t['reasoning']) for t in trials}) == 1
            for t in trials:
                root = Path(t['model_path']).parent.parent.as_posix()
                lib = f'{root}/libggml-cpu-android_armv9.2_2.so'
                integer = 'q4-iqdot: integer block reduction enabled' in t['iqdot_log']
                if (not any(l.endswith(f'loaded CPU backend from {lib}') for l in t['engine_log'])
                        or integer != (t['mode'] == modes[1])):
                    raise ValueError(f"Wrong CPU backend in {lang} trial {t['trial']}")
        (args.directory/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
        raise SystemExit()
    result = summarize(args.directory, ['hybrid-128', 'hybrid-iq2-xxs', 'hybrid-iq1-m'])
    for key, order, mirrored in [('threads', ['hybrid-iq1-m', 'hybrid-iq1-m-6t'], False),
                                 ('small', ['hybrid-iq1-m', 'hybrid-iq1-s'], True)]:
        if (args.directory/key).exists():
            result[key] = summarize(args.directory/key, order, mirrored)
    (args.directory/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
