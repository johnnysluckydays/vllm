"""Run the exact added kernel test bodies on available Ascend hardware.

This supplementary harness is not a CUDA test run. It loads only the selected
test functions, since their upstream module intentionally excludes NPU devices.
"""

import ast
import importlib.util
import os
from pathlib import Path

import pytest
import torch
import torch_npu

REPO = Path('/home/z00821054/model_pr/vllm-dspark-upstream-20261130')
ROOT = Path(__file__).parent
DEVICE = os.environ.get('TEST_DEVICE', 'npu:4')
if DEVICE.startswith('npu'):
    torch.npu.set_device(DEVICE)
module_path = REPO / 'vllm/v1/worker/gpu/sample/gumbel.py'
if os.environ.get('TEST_BASELINE') == '1':
    module_path = ROOT / 'baseline_gumbel.py'
spec = importlib.util.spec_from_file_location('validated_gumbel', module_path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
gumbel_sample = module.gumbel_sample

source = REPO / 'tests/v1/worker/test_gpu_gumbel_sample.py'
tree = ast.parse(source.read_text(), filename=str(source))
selected = ast.Module(body=[
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in {
        '_float_bits', 'test_reduced_vocab_matches_dense_sampling_and_cache',
        'test_logits_cache_stores_input_logits_bitwise',
        'test_logits_cache_columns_stay_separate_across_steps',
        'test_logits_cache_narrower_than_logits_is_rejected',
    }
], type_ignores=[])
exec(compile(selected, str(source), 'exec'), globals())
