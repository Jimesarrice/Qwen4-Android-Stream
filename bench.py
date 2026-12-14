"""Measure one local streaming completion after adb port forwarding. Python 3.11+."""
import argparse
import json
import math
import time
import urllib.request


def measure(prompt, limit, port, model_id=None, *, measure_gaps=False, system_prompt=None):
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=10) as response:
        models = json.load(response)['data']
    if model_id is None:
        model_id = next((entry['id'] for entry in models if 'Qwen4-35B-A3B' in entry['id']), None)
    if not model_id or not any(entry['id'] == model_id for entry in models):
        raise ValueError('Select a loaded model ID from /v1/models with --model')
    model = model_id
    body = {'model': model, 'messages': [{'role': 'user', 'content': prompt}],
            'temperature': 0, 'max_tokens': limit, 'stream': True,
            'stream_options': {'include_usage': True}, 'chat_template_kwargs': {'enable_thinking': False}}
    if system_prompt is not None:
        body['messages'].insert(0, {'role': 'system', 'content': system_prompt})
    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',
                                 data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    start = time.perf_counter()
    first = last = None
    pieces = []
    reason = []
    usage = None
    finished = False
    gaps = []
    with urllib.request.urlopen(req, timeout=240) as response:
        for line in response:
            if not line.startswith(b'data:'):
                continue
            payload = line[5:].strip()
            if payload == b'[DONE]':
                finished = True
                break
            data = json.loads(payload)
            if 'error' in data:
                raise RuntimeError(data['error'])
            usage = data.get('usage') or usage
            for choice in data.get('choices', []):
                delta = choice.get('delta', {})
                content = delta.get('content') or ''
                reasoning = delta.get('reasoning_content') or ''
                if content or reasoning:
                    now = time.perf_counter()
                    if measure_gaps and last is not None:
                        gaps.append((now-last)*1000)
                    last = now
                    if first is None:
                        first = last
                    pieces.append(content)
                    reason.append(reasoning)
    if not (finished and first is not None and usage and usage.get('completion_tokens', 0) > 0):
        raise RuntimeError(f'Incomplete SSE response (usage={usage})')
    metrics = {'prompt': prompt, 'max_tokens': limit, 'text': ''.join(pieces), 'reasoning': ''.join(reason),
            'usage': usage, 'ttft_s': round(first-start, 3), 'elapsed_s': round(time.perf_counter()-start, 3),
            'approx_stream_tok_s': round((usage['completion_tokens']-1)/(last-first), 2) if last > first else None}
    if measure_gaps:
        metrics['stream_gap_count'] = len(gaps)
        metrics['stream_gap_p95_ms'] = sorted(gaps)[math.ceil(.95*len(gaps))-1] if gaps else None
    return metrics


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--prompt', default='Write the numbers from 1 to 20, separated by commas.')
    p.add_argument('--tokens', default=32, type=int)
    p.add_argument('--port', default=18766, type=int)
    p.add_argument('--model', help='exact loaded model ID (defaults to Qwen4)')
    a = p.parse_args()
    print(json.dumps(measure(a.prompt, a.tokens, a.port, a.model), indent=2, ensure_ascii=False))

