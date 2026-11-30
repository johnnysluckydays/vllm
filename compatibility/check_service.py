"""Exercise the unchanged Ascend sampler through the patched MRV2 server."""

import ast
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json
from pathlib import Path
import re
import time
import urllib.request

ROOT = Path(__file__).parent
BASE = 'http://127.0.0.1:18082'


def endpoint(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE+path, data, {'Content-Type':'application/json'})
    return urllib.request.urlopen(req, timeout=600)


def get_metrics():
    with endpoint('/metrics') as response:
        raw = response.read().decode()
    counters = {}
    for line in raw.splitlines():
        if line and not line.startswith('#'):
            key,value = line.rsplit(' ',1)
            if 'spec_decode' in key and '_total{' in key or 'request_success_total{' in key:
                counters[key] = float(value)
    return raw,counters


deadline = time.monotonic()+1200
while True:
    try:
        with endpoint('/health'):
            break
    except Exception:
        assert time.monotonic()<deadline,'server readiness timeout'
        time.sleep(1)
print('Server ready: unchanged Ascend sampler, FULL_DECODE_ONLY',flush=True)
raw,before = get_metrics()
(ROOT/'before.prom').write_text(raw)


def request_one(index):
    temperature = [0.,.7,1.,1.5][index%4]
    body = dict(model='qwen3.6',prompt=f'Explain how speculative decoding works. Example {index}.',
                temperature=temperature,top_p=1.,top_k=-1,seed=2026+index,
                max_tokens=64,ignore_eos=True)
    with endpoint('/v1/completions',body) as response:
        result = json.load(response)
    assert result['usage']['completion_tokens']==64,result
    assert result['choices'][0]['text'],result
    return dict(index=index,temperature=temperature,response=result)


results=[]
for concurrency,count in [(1,2),(4,8),(16,20)]:
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows=list(pool.map(request_one,range(count)))
    results.append(dict(concurrency=concurrency,count=count,results=rows))
    (ROOT/'http_results.json').write_text(json.dumps(results,indent=2))
    print('HTTP completions passed:',concurrency,count,flush=True)

# Reuse the already-recorded GSM8K evaluator unchanged (pure HTTP client).
source=ROOT.parent/'validate_serving.py'
tree=ast.parse(source.read_text(),filename=str(source))
node=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='evaluate')
exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),globals())
dataset=ROOT.parent.parent/'mrv2_mapping_ab_20261130_0052/gsm8k_first20.jsonl'
questions=[json.loads(line) for line in dataset.read_text().splitlines()[:10]]
with ThreadPoolExecutor(max_workers=4) as pool:
    accuracy=list(pool.map(evaluate,enumerate(questions)))
gsm_summary=dict(count=len(accuracy),correct=sum(x['correct'] for x in accuracy),
                 truncated=sum(x['response']['choices'][0]['finish_reason']=='length' for x in accuracy),
                 unparsed=sum(x['prediction'] is None for x in accuracy))
(ROOT/'gsm8k.json').write_text(json.dumps(dict(summary=gsm_summary,results=accuracy),indent=2))
print('GSM8K:',json.dumps(gsm_summary),flush=True)

expected=40
deadline=time.monotonic()+45
while True:
    raw,after=get_metrics()
    delta={key:after[key]-before.get(key,0.) for key in after}
    completed=sum(value for key,value in delta.items() if 'request_success_total{' in key)
    if completed>=expected:
        break
    assert time.monotonic()<deadline,('metric publication timeout',completed)
    time.sleep(.5)
drafts=sum(value for key,value in delta.items() if ':spec_decode_num_drafts_total{' in key)
accepted=sum(value for key,value in delta.items() if ':spec_decode_num_accepted_tokens_total{' in key)
assert drafts>0 and accepted>0,delta
(ROOT/'after.prom').write_text(raw)
(ROOT/'metrics_delta.json').write_text(json.dumps(delta,indent=2))
summary=dict(http_requests=30,gsm8k=gsm_summary,total_successful_requests=completed,
             draft_rounds=drafts,accepted_draft_tokens=accepted,
             mean_acceptance_length=1+accepted/drafts,
             temperatures=[0.,.7,1.,1.5],concurrencies=[1,4,16],sampler_unmodified=True,
             sampler_replacement_hook=False,graph_mode='FULL_DECODE_ONLY')
(ROOT/'service_summary.json').write_text(json.dumps(summary,indent=2))
print('Compatibility passed:',json.dumps(summary),flush=True)
