"""Summarize the two mirrored passes for each quantization and prompt."""
import argparse
import json
from pathlib import Path
from statistics import mean


def summarize(directory, order, mirrored=True, languages=('chinese', 'english'), tokens=64):
    result = {}
    for lang in languages:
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
                if (s['tokens'] != tokens or s['cancelled']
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
    modes_group = parser.add_mutually_exclusive_group()
    modes_group.add_argument('--iq1-integer', action='store_true', help='summarize matched IQ1_M kernel trials')
    modes_group.add_argument('--iq1-pair-cache', action='store_true', help='summarize the paired-row and cache comparison')
    modes_group.add_argument('--iq1-unroll', action='store_true', help='summarize the 2048-wide integer gate comparison')
    modes_group.add_argument('--iq1-teams', action='store_true', help='summarize the one- and two-worker expert comparison')
    modes_group.add_argument('--iq1-order', action='store_true', help='summarize the ready-order experiment')
    args = parser.parse_args()
    if args.iq1_order:
        baseline, compact, ready = ('hybrid-iq1-m-' + key for key in ('integer', 'compact', 'ready'))
        groups = [('chinese', [baseline, compact, ready], 64), ('english', [ready, compact, baseline], 64)]
        if (args.directory/'english-256').exists():
            groups.append(('english-256', [baseline, ready], 256))
        result = {}
        for group, order, tokens in groups:
            result.update(summarize(args.directory, order, languages=(group,), tokens=tokens))
            trials = [json.loads(p.read_text(encoding='utf8')) for p in sorted((args.directory/group).glob('*.json'))]
            result[group]['identical_completions'] = len({(t['text'], t['reasoning']) for t in trials}) == 1
            markers = {baseline: [], compact: ['q4-ready: active mode=1'],
                       ready: ['q4-ready: active mode=2', 'q4-ready: changed expert order']}
            for t in trials:
                if t['ready_log'] != markers[t['mode']]:
                    raise ValueError(f"Unexpected ready-order markers in {group} trial {t['trial']}")
                s = t['engine_summary']
                if (t['max_tokens'] != tokens or t['usage']['completion_tokens'] != tokens
                        or s['n_prompt'] != t['usage']['prompt_tokens'] or s['n_past'] != s['n_prompt'] + tokens):
                    raise ValueError(f"Unexpected context in {group} trial {t['trial']}")
        if 'english-256' in result:
            short, long = (next((args.directory/group).glob('*.json')) for group in ('english', 'english-256'))
            if json.loads(short.read_text(encoding='utf8'))['prompt'] != json.loads(long.read_text(encoding='utf8'))['prompt']:
                raise ValueError('Long and short English trials must use the same prompt')
        (args.directory/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
        raise SystemExit()
    if args.iq1_integer or args.iq1_pair_cache or args.iq1_unroll or args.iq1_teams:
        modes = ['hybrid-iq1-m', 'hybrid-iq1-m-integer']
        if args.iq1_pair_cache:
            modes = ['hybrid-iq1-m-integer', 'hybrid-iq1-m-pair512', 'hybrid-iq1-m-cache4g']
        elif args.iq1_unroll:
            modes = ['hybrid-iq1-m-integer', 'hybrid-iq1-m-unroll']
        elif args.iq1_teams:
            modes = ['hybrid-iq1-m-integer', 'hybrid-iq1-m-team1', 'hybrid-iq1-m-team2']
        result = summarize(args.directory, modes)
        for lang in result:
            trials = [json.loads(p.read_text(encoding='utf8')) for p in sorted((args.directory/lang).glob('*.json'))]
            result[lang]['identical_completions'] = len({(t['text'], t['reasoning']) for t in trials}) == 1
            for t in trials:
                root = Path(t['model_path']).parent.parent.as_posix()
                lib = f'{root}/libggml-cpu-android_armv9.2_2.so'
                integer = 'q4-iqdot: integer block reduction enabled' in t['iqdot_log']
                if (not any(l.endswith(f'loaded CPU backend from {lib}') for l in t['engine_log'])
                        or integer != (t['mode'] != 'hybrid-iq1-m')):
                    raise ValueError(f"Wrong CPU backend in {lang} trial {t['trial']}")
                paired = [line for line in t['iqdot_log'] if 'paired decode' in line]
                expected = ['q4-iqdot: paired decode width=512'] if t['mode'] == 'hybrid-iq1-m-pair512' else []
                if paired != expected:
                    raise ValueError(f"Wrong paired kernel in {lang} trial {t['trial']}")
                gates = [line for line in t['iqdot_log'] if 'gate width=' in line]
                if gates != (['q4-iqdot: gate width=2048 kernel=unroll'] if t['mode'] == 'hybrid-iq1-m-unroll' else []):
                    raise ValueError(f"Wrong gate kernel in {lang} trial {t['trial']}")
                if args.iq1_teams:
                    team = t['mode'][-1]
                    expected = {f'q4-teams: width={w} team={team}' for w in (2048, 512)} if team in ('1', '2') else set()
                    if set(t['team_log']) != expected:
                        raise ValueError(f"Wrong team kernel in {lang} trial {t['trial']}")
        (args.directory/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
        raise SystemExit()
    result = summarize(args.directory, ['hybrid-128', 'hybrid-iq2-xxs', 'hybrid-iq1-m'])
    for key, order, mirrored in [('threads', ['hybrid-iq1-m', 'hybrid-iq1-m-6t'], False),
                                 ('small', ['hybrid-iq1-m', 'hybrid-iq1-s'], True)]:
        if (args.directory/key).exists():
            result[key] = summarize(args.directory/key, order, mirrored)
    (args.directory/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
