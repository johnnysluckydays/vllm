#!/usr/bin/env bash
set -euo pipefail

export ASCEND_CUSTOM_OPP_PATH=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer:${ASCEND_CUSTOM_OPP_PATH:-}
export LD_LIBRARY_PATH=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_api/lib:${LD_LIBRARY_PATH:-}
export ASCEND_RT_VISIBLE_DEVICES=4,5
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1
export OMP_PROC_BIND=false
export TASK_QUEUE_ENABLE=1
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTHONPATH=${PYTHONPATH:-}:/usr/local/Ascend/ascend-toolkit/latest/python/site-packages:/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe:/usr/local/Ascend/cann-9.3.0/python/site-packages:/usr/local/Ascend/cann-9.3.0/opp/built-in/op_impl/ai_core/tbe

exec /home/z00821054/qwen36/vllm_dspark_upstream_20261130/container/.venv/bin/python -m vllm.entrypoints.cli.main serve \
    /opt/data/models/ABC/qwen/Qwen3.6-35B-A3B \
    --host 127.0.0.1 --port 18082 \
    --tensor-parallel-size 2 --enable-expert-parallel \
    --seed 1024 --served-model-name qwen3.6 \
    --max-num-seqs 16 --max-model-len 8192 --max-num-batched-tokens 2048 \
    --gpu-memory-utilization 0.85 --dtype bfloat16 \
    --async-scheduling --enable-prefix-caching \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[8,16,32,64,128]}' \
    --reasoning-parser qwen3 \
    --speculative-config '{"num_speculative_tokens":7,"method":"dspark","draft_sample_method":"probabilistic","model":"/opt/data/models/ABC/qwen/Qwen3.6-35B-A3B-speculator.dspark"}' \
    --additional-config '{"enable_cpu_binding":true,"enable_flashcomm1":true,"multistream_overlap_shared_expert":true}'
