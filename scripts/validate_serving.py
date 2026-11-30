"""Finite serving A/B: fixed-output streaming requests and GSM8K sanity check."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json
from pathlib import Path
import re
import statistics
import time
import urllib.request

ROOT = Path(__file__).parent
BASE = 'http://127.0.0.1:18082'
parser = argparse.ArgumentParser()
parser.add_argument('label')
args = parser.parse_args()
dest = ROOT / args.label
dest.mkdir(exist_ok=True)


def endpoint(path, body=None, stream=False):
    payload = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(BASE + path, payload, {'Content-Type': 'application/json'})
    return urllib.request.urlopen(request, timeout=600)


def metrics():
    with endpoint('/metrics') as response:
        raw = response.read().decode()
    result = {}
    for line in raw.splitlines():
        if line and not line.startswith('#'):
            key, value = line.rsplit(' ', 1)
            if 'spec_decode' in key and '_total{' in key or 'request_success_total{' in key:
                result[key] = float(value)
    return raw, result


def request_one(index, tokens):
    prompt = ('User: Explain how speculative decoding works in five numbered paragraphs, '
              'including proposal, verification, rejection, latency, and throughput. '
              f'Use concrete examples. Example number {index % 16}.\nAssistant:')
    body = {'model': 'qwen3.6', 'prompt': prompt, 'temperature': .7, 'top_p': 1.,
            'top_k': -1, 'seed': 2026 + index, 'max_tokens': tokens, 'ignore_eos': True,
            'stream': True, 'stream_options': {'include_usage': True}}
    start = time.perf_counter()
    first = last = None
    usage = None
    output = []
    with endpoint('/v1/completions', body) as response:
        for line in response:
            if not line.startswith(b'data: '):
                continue
            value = line[6:].strip()
            if value == b'[DONE]':
                break
            event = json.loads(value)
            assert not event.get('error'), event
            if event.get('usage'):
                usage = event['usage']
            for choice in event.get('choices', []):
                if choice.get('text'):
                    last = time.perf_counter()
                    if first is None:
                        first = last
                    output.append(choice['text'])
    assert usage and usage['completion_tokens'] == tokens, usage
    return dict(index=index, output=''.join(output), usage=usage,
                ttft_ms=(first-start)*1000, tpot_ms=(last-first)/(tokens-1)*1000)


def batch(concurrency, count, tokens):
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(lambda i: request_one(i, tokens), range(count)))
    elapsed = time.perf_counter() - start
    return rows, dict(concurrency=concurrency, requests=count, output_tokens=tokens*count,
                      elapsed_s=elapsed, output_tok_s=count*tokens/elapsed,
                      ttft_ms=statistics.mean(x['ttft_ms'] for x in rows),
                      tpot_ms=statistics.mean(x['tpot_ms'] for x in rows))


deadline = time.monotonic() + 1200
while True:
    try:
        with endpoint('/health'):
            break
    except Exception:
        assert time.monotonic() < deadline, 'readiness timeout'
        time.sleep(1)
print('Server ready', args.label, flush=True)
for concurrency in (1, 4, 16):
    batch(concurrency, concurrency, 32)
    print('Warmup complete', concurrency, flush=True)
raw, before = metrics()
(dest / 'before.prom').write_text(raw)
summaries = []
for repeat in range(3):
    for concurrency in (1, 4, 16):
        rows, summary = batch(concurrency, max(2, concurrency), 64)
        summary['repeat'] = repeat
        (dest / f'c{concurrency}_r{repeat}.json').write_text(json.dumps(rows, indent=2))
        summaries.append(summary)
        (dest / 'serving.json').write_text(json.dumps(summaries, indent=2))
        print(json.dumps(summary), flush=True)
raw, after = metrics()
(dest / 'after.prom').write_text(raw)
(dest / 'metrics_delta.json').write_text(json.dumps({k: after[k]-before.get(k, 0) for k in after}, indent=2))

dataset = ROOT.parent / 'mrv2_mapping_ab_20261130_0052/gsm8k_first20.jsonl'
questions = [json.loads(x) for x in dataset.read_text().splitlines()[:10]]


def evaluate(item):
    index, row = item
    body = {'model': 'qwen3.6', 'messages': [{'role': 'user', 'content': row['question']+
            "\nSolve the problem and end with '#### <numeric answer>'."}], 'temperature': .7,
            'top_p': 1., 'top_k': -1, 'seed': 2026+index, 'max_tokens': 1024,
            'chat_template_kwargs': {'enable_thinking': False}}
    with endpoint('/v1/chat/completions', body) as response:
        out = json.load(response)
    text = out['choices'][0]['message']['content'] or ''
    gold = row['answer'].rsplit('####', 1)[1].strip().replace(',', '')
    found = re.findall(r'####\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)', text)
    prediction = found[-1].replace(',', '') if found else None
    return dict(index=index, gold=gold, prediction=prediction,
                correct=prediction is not None and Decimal(prediction)==Decimal(gold), response=out)


with ThreadPoolExecutor(max_workers=4) as pool:
    results = list(pool.map(evaluate, enumerate(questions)))
summary = dict(count=len(results), correct=sum(x['correct'] for x in results),
               truncated=sum(x['response']['choices'][0]['finish_reason']=='length' for x in results),
               unparsed=sum(x['prediction'] is None for x in results))
(dest / 'gsm8k.json').write_text(json.dumps(dict(summary=summary, results=results), indent=2))
print('GSM8K', json.dumps(summary), flush=True)
