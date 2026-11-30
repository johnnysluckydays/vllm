"""NPU graph microbenchmark of the exact upstream sampler implementations."""

import importlib.util
import json
from pathlib import Path
import statistics
import sys

from safetensors import safe_open
import torch
import torch_npu

ROOT = Path(__file__).parent
REPO = Path('/home/z00821054/model_pr/vllm-dspark-upstream-20261130')
torch.set_num_threads(1)
torch.npu.set_device(4)
device = torch.device('npu:4')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod.gumbel_sample


baseline = load('baseline_sampler', ROOT/'baseline_gumbel.py')
candidate = load('candidate_sampler', REPO/'vllm/v1/worker/gpu/sample/gumbel.py')
with safe_open('/opt/data/models/ABC/qwen/Qwen3.6-35B-A3B-speculator.dspark/model.safetensors',
               framework='pt', device='cpu') as handle:
    key, = [name for name in handle.keys() if name == 'd2t' or name.endswith('.d2t')]
    offsets = handle.get_tensor(key).long()
mapping = (torch.arange(offsets.numel()) + offsets).to(device)
target_vocab, capacity, steps = 248320, 16, 7
torch.manual_seed(17)
results = []
for batch in (1, 4, 16):
    logits = torch.randn(batch, steps, mapping.numel(), dtype=torch.bfloat16, device=device)
    idx = torch.arange(batch-1, -1, -1, device=device, dtype=torch.int32)
    temperature = torch.full((batch,), .7, device=device)
    seeds = torch.arange(batch, device=device, dtype=torch.int64) + 2026
    positions = torch.arange(batch, device=device, dtype=torch.int64) + 100
    cols = torch.arange(steps, device=device, dtype=torch.int32)
    caches = {key:torch.full((capacity, steps, target_vocab), -torch.inf, dtype=torch.bfloat16,
                           device=device) for key in ('dense','mapped')}
    scratch = torch.full((batch,target_vocab), -torch.inf, dtype=torch.bfloat16, device=device)

    def run(variant):
        draws = []
        for step in range(steps):
            small = logits[:,step]
            kwargs = dict(apply_temperature=True, is_drafting=True,
                          logits_cache=caches[variant], logits_cache_col=cols[step])
            if variant == 'dense':
                scratch.index_copy_(1,mapping,small)
                draws.append(baseline(scratch,idx,temperature,seeds,positions,**kwargs))
            else:
                draws.append(candidate(small,idx,temperature,seeds,positions,
                                       vocab_mapping=mapping,**kwargs))
        return draws

    graphs, outputs = {}, {}
    for variant in ('dense','mapped'):
        for _ in range(3):
            run(variant)
        torch.npu.synchronize()
        graphs[variant] = torch.npu.NPUGraph()
        with torch.npu.graph(graphs[variant]):
            outputs[variant] = run(variant)
        graphs[variant].replay()
    torch.npu.synchronize()
    assert torch.equal(caches['dense'].cpu(),caches['mapped'].cpu())
    assert all(torch.equal(a.cpu(),b.cpu()) for a,b in zip(outputs['dense'],outputs['mapped']))
    # Replay must consume fresh logits while retaining target-cache layout.
    logits.add_(.125)
    for graph in graphs.values():
        graph.replay()
    torch.npu.synchronize()
    assert torch.equal(caches['dense'].cpu(),caches['mapped'].cpu())
    assert all(torch.equal(a.cpu(),b.cpu()) for a,b in zip(outputs['dense'],outputs['mapped']))
    assert torch.equal(
        caches['mapped'].index_select(0,idx.long()).index_select(2,mapping).cpu(),
        logits.cpu(),
    )
    timings = {v:[] for v in graphs}
    for repeat in range(5):
        order = ('dense','mapped') if repeat%2==0 else ('mapped','dense')
        for variant in order:
            for _ in range(5):
                graphs[variant].replay()
            start,end = torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            start.record()
            for _ in range(20):
                graphs[variant].replay()
            end.record()
            torch.npu.synchronize()
            timings[variant].append(start.elapsed_time(end)/20)
    result = dict(batch=batch,steps=steps,capacity=capacity,draft_vocab=mapping.numel(),
                  target_vocab=target_vocab,dtype='bfloat16',round_ms=timings,
                  median_ms={v:statistics.median(t) for v,t in timings.items()},
                  tokens_and_caches_bitwise_equal=True)
    results.append(result)
    (ROOT/'kernel_benchmark.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(result),flush=True)
