# Latest compatibility follow-up

The current implementation is `3c7aeae875c2143babebe86e1c2734aa5842ce56`. [Unchanged Ascend compatibility validation](compatibility/README.md) records 40 successful requests without a sampler-replacement hook. The performance measurements below belong to parent `4bb20c7481`; they are retained as historical evidence, not a fresh benchmark of the follow-up.

---

Validation for `4bb20c7481b9faa8276c627b9b6ed81a9a346c48` (base `3acad5955faf70d2e64a0f56ca15aef685d870b2`).

**No GPU results are provided.** The CUDA/ROCm/XPU suite, FP64 GPU path, GPU memory safety, and full-model GPU performance remain unvalidated.

Applicable pre-commit checks: **16 passed**, including mypy for Python 3.11, SPDX, formatting, and Buildkite test tethering; unrelated hooks skipped by file type. The existing H200/AMD worker CI steps select `tests/v1/worker`.

The added test has 16 parameter combinations. A supplementary NPU harness executes the exact new FP32-sampling test bodies plus nine existing cache regression cases against the PR sampler, using real NPU tensors and kernels. This is not a CUDA pytest run. The eight FP64 combinations were deselected because the unchanged upstream FP64 sampler also fails to compile `tl.log(float64)` on this A2 setup.

```text
17 passed, 8 deselected, 3 warnings in 44.40s
```

The same new mapping case against the base sampler fails with:
```text
TypeError: gumbel_sample() got an unexpected keyword argument 'vocab_mapping'
```

**Supplementary NPU measurements:** 2x Ascend 910B3, Qwen3.6-35B-A3B BF16 + its 32,000-token DSpark draft, target vocabulary 248,320, TP2, K7. The serving environment uses vLLM `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` and Ascend `3638df5174b581fd8df3818ffbb665f665092070`. The sampler source matches the PR byte-for-byte; all three modified DSpark methods in the runtime backport match the PR AST. A validation-only import hook selects the upstream Gumbel sampler for DSpark in both arms, instead of the production Ascend categorical adapter. These measurements are neither latest-main GPU evidence nor production Ascend adapter benchmarks.

Serving uses eager mode, async scheduling, prefix caching, max_num_seqs=16, max_model_len=8192, max_num_batched_tokens=2048. After warming C1/C4/C16, each arm runs three rounds at those concurrencies; requests per round are 2/4/16 respectively, 64 fixed output tokens, temperature=0.7, top_p=1, top_k=-1, seed=2026+request index, ignore_eos=true. Baseline runs before candidate; this is a finite diagnostic, not an interleaved restart study. Report median and min-max across the three observations.

| Concurrency | Baseline output tok/s [min-max] | PR output tok/s [min-max] | Median change |
| --- | --- | --- | --- |
| 1 | 7.52 [7.27-7.57] | 8.12 [7.89-8.14] | +8.06% |
| 4 | 26.78 [25.72-27.16] | 29.30 [27.95-31.34] | +9.41% |
| 16 | 102.92 [97.37-107.97] | 107.02 [98.90-107.16] | +3.98% |

The C16 ranges overlap; no universal throughput or tail-latency claim is made. All 66 measured requests per arm completed with their requested output length.

| Concurrency | TTFT median of round means, base -> PR (ms) | TPOT median of round means, base -> PR (ms) |
| --- | --- | --- |
| 1 | 688.50 -> 635.05 | 124.52 -> 115.10 |
| 4 | 701.30 -> 656.06 | 121.41 -> 114.33 |
| 16 | 718.74 -> 671.25 | 121.31 -> 119.28 |

GSM8K sanity check: first 10 official test questions, zero-shot chat, thinking disabled, temperature=0.7, top_p=1, top_k=-1, concurrency=4, max_tokens=1024, seeds=2026+i; grade the final `####` numeric answer. This finite sample does not establish full accuracy equivalence.

| Variant | Correct | Truncated | Unparsed |
| --- | --- | --- | --- |
| base | 10/10 | 0 | 0 |
| opt | 10/10 | 0 | 0 |

NPU graph microbenchmark: real checkpoint mapping, BF16 logits, seven sampler calls, cache capacity 16, five alternating A/B rounds of 20 graph replays. Dense expansion is included in the baseline timing. Returned ids and the full verifier caches match bitwise, including replay after logits mutation. This is sampler time, not model latency.

| Active requests | Baseline / 7 steps (ms) | Mapped / 7 steps (ms) | Reduction |
| --- | --- | --- | --- |
| 1 | 20.0695 | 1.2400 | 93.82% |
| 4 | 6.4376 | 4.5797 | 28.86% |
| 16 | 6.8983 | 14.8725 | -115.60% |

**The mapped upstream Gumbel kernel regresses at batch 16 on this NPU (6.8983 -> 14.8725 ms per seven steps).** NPU component and serving results do not prove GPU profitability, and the C16 serving medians do not establish causality or erase this component regression. This is also not a benchmark of the future Ascend categorical-sampler adapter. GPU profiling and performance validation are still needed before a production performance claim.

<details>
<summary>Commands and raw serving output</summary>

Intended GPU test command (not executed here):
```bash
.venv/bin/python -m pytest tests/v1/worker/test_gpu_gumbel_sample.py -q
```

Executed NPU checks (validation scripts are supplementary, outside the PR diff):
```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=<pinned-compatible-vllm-source> \
  .venv/bin/python -m pytest test_native_mapping.py -k "not fp64" -q
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=<pinned-compatible-vllm-source> \
  .venv/bin/python bench_upstream_sampler.py
pre-commit run --files vllm/v1/worker/gpu/sample/gumbel.py \
  vllm/v1/worker/gpu/spec_decode/dspark/speculator.py \
  tests/v1/worker/test_gpu_gumbel_sample.py
```

The same server command is used in both NPU arms; source selection and the Gumbel import hook are the differences:
```bash
ASCEND_RT_VISIBLE_DEVICES=4,5 VLLM_USE_V2_MODEL_RUNNER=1 \
  .venv/bin/python -m vllm.entrypoints.cli.main serve <Qwen3.6-35B-A3B> \
  --host 127.0.0.1 --port 18082 --tensor-parallel-size 2 --enable-expert-parallel \
  --seed 1024 --served-model-name qwen3.6 --max-num-seqs 16 \
  --max-model-len 8192 --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.85 --dtype bfloat16 --async-scheduling \
  --enable-prefix-caching --enforce-eager --reasoning-parser qwen3 \
  --speculative-config '{"num_speculative_tokens":7,"method":"dspark","draft_sample_method":"probabilistic","model":"<DSpark draft>"}' \
  --additional-config '{"enable_cpu_binding":true,"enable_flashcomm1":true,"multistream_overlap_shared_expert":true}'
.venv/bin/python validate_serving.py base
# Restart with the patched source and identical settings:
.venv/bin/python validate_serving.py opt
```

Raw base output:
```text
Server ready base
Warmup complete 1
Warmup complete 4
Warmup complete 16
{"concurrency": 1, "requests": 2, "output_tokens": 128, "elapsed_s": 17.02973044011742, "output_tok_s": 7.51626694562744, "ttft_ms": 669.4810898043215, "tpot_ms": 124.52300682309128, "repeat": 0}
{"concurrency": 4, "requests": 4, "output_tokens": 256, "elapsed_s": 9.95144958049059, "output_tok_s": 25.724895446576703, "ttft_ms": 717.0702849980444, "tpot_ms": 126.60699154782507, "repeat": 0}
{"concurrency": 16, "requests": 16, "output_tokens": 1024, "elapsed_s": 9.949318249709904, "output_tok_s": 102.92162480880106, "ttft_ms": 718.7425107113086, "tpot_ms": 121.30517145851627, "repeat": 0}
{"concurrency": 1, "requests": 2, "output_tokens": 128, "elapsed_s": 16.919820880517364, "output_tok_s": 7.565091906344466, "ttft_ms": 688.4986450895667, "tpot_ms": 123.34786364365192, "repeat": 1}
{"concurrency": 4, "requests": 4, "output_tokens": 256, "elapsed_s": 9.425089590251446, "output_tok_s": 27.16154552682298, "ttft_ms": 684.5903175417334, "tpot_ms": 121.028197219684, "repeat": 1}
{"concurrency": 16, "requests": 16, "output_tokens": 1024, "elapsed_s": 9.484554519876838, "output_tok_s": 107.96500751342586, "ttft_ms": 687.4846045393497, "tpot_ms": 120.08034412763895, "repeat": 1}
{"concurrency": 1, "requests": 2, "output_tokens": 128, "elapsed_s": 17.612490359693766, "output_tok_s": 7.267569627344034, "ttft_ms": 703.6172500811517, "tpot_ms": 128.6055467475856, "repeat": 2}
{"concurrency": 4, "requests": 4, "output_tokens": 256, "elapsed_s": 9.55876584071666, "output_tok_s": 26.781700092446936, "ttft_ms": 701.2976801488549, "tpot_ms": 121.41144138553904, "repeat": 2}
{"concurrency": 16, "requests": 16, "output_tokens": 1024, "elapsed_s": 10.51687062997371, "output_tok_s": 97.36736677938576, "ttft_ms": 721.942430594936, "tpot_ms": 123.7254777002991, "repeat": 2}
GSM8K {"count": 10, "correct": 10, "truncated": 0, "unparsed": 0}
```

Raw opt output:
```text
Server ready opt
Warmup complete 1
Warmup complete 4
Warmup complete 16
{"concurrency": 1, "requests": 2, "output_tokens": 128, "elapsed_s": 15.7589774094522, "output_tok_s": 8.122354431654042, "ttft_ms": 627.436550334096, "tpot_ms": 115.10255452363737, "repeat": 0}
{"concurrency": 4, "requests": 4, "output_tokens": 256, "elapsed_s": 8.167494609951973, "output_tok_s": 31.34376111960548, "ttft_ms": 680.768602527678, "tpot_ms": 110.97626809385561, "repeat": 0}
{"concurrency": 16, "requests": 16, "output_tokens": 1024, "elapsed_s": 10.353466220200062, "output_tok_s": 98.90407504320935, "ttft_ms": 1043.165583803784, "tpot_ms": 128.47190738899545, "repeat": 0}
{"concurrency": 1, "requests": 2, "output_tokens": 128, "elapsed_s": 16.215205029584467, "output_tok_s": 7.893825564737873, "ttft_ms": 665.9590848721564, "tpot_ms": 118.11321539922602, "repeat": 1}
{"concurrency": 4, "requests": 4, "output_tokens": 256, "elapsed_s": 9.157756549306214, "output_tok_s": 27.95444480552329, "ttft_ms": 656.0608276631683, "tpot_ms": 118.14258337420011, "repeat": 1}
{"concurrency": 16, "requests": 16, "output_tokens": 1024, "elapsed_s": 9.568406909704208, "output_tok_s": 107.01886005302164, "ttft_ms": 671.2516957195476, "tpot_ms": 117.6198307324999, "repeat": 1}
{"concurrency": 1, "requests": 2, "output_tokens": 128, "elapsed_s": 15.734429839998484, "output_tok_s": 8.135026264161876, "ttft_ms": 635.0544854067266, "tpot_ms": 114.78793436277007, "repeat": 2}
{"concurrency": 4, "requests": 4, "output_tokens": 256, "elapsed_s": 8.73634411022067, "output_tok_s": 29.30287506652868, "ttft_ms": 645.7539822440594, "tpot_ms": 114.33081739094285, "repeat": 2}
{"concurrency": 16, "requests": 16, "output_tokens": 1024, "elapsed_s": 9.55546444002539, "output_tok_s": 107.163812541725, "ttft_ms": 657.9617132083513, "tpot_ms": 119.27976208232668, "repeat": 2}
GSM8K {"count": 10, "correct": 10, "truncated": 0, "unparsed": 0}
```

</details>


## Evidence and harness

The JSON and logs in this branch are the recorded NPU observations, not GPU results. `scripts/` contains the exact local supplementary harnesses. These scripts are outside the upstream PR diff. They retain the tested machine's paths; adjust those paths to reproduce on another Ascend host. The kernel harness loads the selected upstream test functions because their normal module gate excludes NPU. It does not change their assertions.

Prepare `baseline_gumbel.py` from the recorded base with `git show 3acad5955faf70d2e64a0f56ca15aef685d870b2:vllm/v1/worker/gpu/sample/gumbel.py > baseline_gumbel.py`. Keep the sampler sources in the recorded PR checkout. The model run backports the production patch into the compatible native runtime; its modified method ASTs and sampler hashes were verified before starting. The import hook deliberately chooses the upstream sampler for DSpark in both NPU arms.

`base/` and `opt/` retain all formal request results, serving summaries, metrics deltas, and GSM8K responses. Warmup and exploratory requests are excluded. The temporary port 18082 service was stopped after validation.

AI assistance was used to prepare this validation. No CUDA, ROCm, XPU or full-benchmark accuracy qualification is claimed.
