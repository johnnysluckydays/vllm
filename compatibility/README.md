# Legacy sampler compatibility follow-up

Implementation: `3c7aeae875c2143babebe86e1c2734aa5842ce56`, following the initial compatibility fix `0ac058ab88ae25644c3884d7003e93904e21acd6`.

## Compatibility contract

An unchanged downstream sampler must continue to work. DSpark inspects the active sampler once at model load with `inspect.signature(..., follow_wrapped=False)`, so `functools.wraps` cannot falsely advertise support inherited from a newer upstream function. Only a sampler explicitly declaring the keyword-only `vocab_mapping` argument enables reduced-vocabulary sampling. A missing argument, a `**kwargs`-only replacement, or an uninspectable signature keeps the original full-vocabulary scratch path. Watermarking also keeps that path.

When no mapping is used, DSpark omits the new keyword entirely, including `vocab_mapping=None`. Dense fallback retains the original cache allocation fill and addressing. No downstream change is needed for correctness; a future adapter can explicitly implement the new contract to receive the optimization.

## Tests and observed results

The unchanged Ascend sampler rejects the previous call:

```text
Legacy sampler: vllm_ascend/ops/triton/sample/categorical_sample.py
Explicit mapped support: False
TypeError: _categorical_sample_main() got an unexpected keyword argument 'vocab_mapping'
```

The fixed implementation was tested with **unchanged vllm-ascend `3638df5174b581fd8df3818ffbb665f665092070`**, using its real categorical sampler. There was no hook replacing that sampler with the upstream Gumbel implementation. `ascend_manifest.json` verifies the sampler file against that commit (SHA-256 `bb47a7b5285fe266a3119b254ed53dd6bb0eead44e1d37f991e9b772b30ecf3a`).

Environment: 2×Ascend 910B3, TP2, BF16 Qwen3.6-35B-A3B with its reduced-vocabulary DSpark draft, K7, max_num_seqs=16, max_model_len=8192, max_num_batched_tokens=2048, async scheduling and prefix caching. Both target and DSpark captured all five FULL_DECODE_ONLY graph sizes `[8, 16, 32, 64, 128]`.

The native runtime is vLLM `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` with this production patch backported. Its three modified DSpark methods match the PR AST, and its sampler module matches byte-for-byte; see `final_manifest.json`. This is not latest-main GPU validation.

```text
HTTP completions passed: 1 2
HTTP completions passed: 4 8
HTTP completions passed: 16 20
GSM8K: {"count": 10, "correct": 10, "truncated": 0, "unparsed": 0}
Compatibility passed: 40 successful requests, 1481 draft rounds,
3765 accepted draft tokens, mean acceptance length 3.5422012153950035
```

The 30 fixed-output requests cover temperatures 0, 0.7, 1 and 1.5, concurrency 1/4/16, and request-slot reuse. Each requested and returned 64 output tokens. The separate GSM8K sanity check uses the first 10 test questions, temperature 0.7, seeds 2026+i, concurrency 4, max_tokens=1024 and thinking disabled. It is a finite sanity check, not full accuracy qualification. The acceptance statistic covers mixed workloads and is not a comparison against the earlier serving benchmark.

Native kernel/cache regressions on the same final source:

```text
17 passed, 8 deselected, 3 warnings in 17.27s
```

The eight deselected combinations require FP64 sampling, unsupported by this NPU's `tl.log(float64)` even on the unmodified baseline. No GPU results are provided. The 16 applicable pre-commit checks passed, including mypy and test tethering.

The existing GPU DSpark model correctness suite now has an additional `qwen3.6-legacy-sampler` case. It uses real weights and the existing accuracy/acceptance thresholds, substitutes an adapter without the new argument (decorated with `wraps` to expose the newer signature), and asserts full target-vocabulary inputs and the absence of the new keyword. In-process eager execution ensures the adapter is actually exercised during generation. **That GPU E2E case has not been run here.**

## Reproduction

`launch_compat.sh` and `check_service.py` are the recorded launch and HTTP client scripts. Their paths retain the tested machine layout. Launch from `compatibility/work` with `PYTHONPATH` selecting the backported runtime and the unchanged Ascend checkout; do not include the older evidence's sampler-replacement `sitecustomize.py` on the path.

```bash
PYTHONPATH=<backported-vllm>:<unchanged-vllm-ascend>:<CANN-python-paths> \
VLLM_CACHE_ROOT=<compatibility-cache> bash launch_compat.sh
.venv/bin/python check_service.py

TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=<compatible-vllm-source> \
  .venv/bin/python -m pytest test_native_mapping.py -k 'not fp64' -q

# Intended GPU E2E command; not executed here:
.venv/bin/python -m pytest \
  tests/v1/e2e/spec_decode/acceptance_rates/dspark/test_dspark.py \
  -k legacy -v
```

The source was validated in the working tree subsequently committed as `3c7aeae875c2143babebe86e1c2734aa5842ce56`; file hashes were checked before committing. The temporary port 18082 service was stopped after validation. The existing port 18080 service remains healthy.

AI assistance was used for implementation and validation. Earlier performance and kernel measurements elsewhere in this evidence branch belong to parent `4bb20c7481`, not to a fresh benchmark of this compatibility follow-up. They include a batch-16 NPU upstream-Gumbel kernel regression and must not be interpreted as GPU performance qualification.

The production capability probe passed five checks: native explicit keyword-only mapping enabled; unchanged Ascend, `**kwargs`-only, `wraps`-decorated legacy, and opaque Torch builtin callables all disabled. See `capability_results.json` and `check_capability.py`.
