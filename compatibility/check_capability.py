"""Execute the production capability probe on native and legacy callables."""

import ast
from functools import wraps
import importlib.util
import inspect
import json
from pathlib import Path

import torch
from vllm_ascend.ops.triton.sample.categorical_sample import categorical_sample

ROOT=Path(__file__).parent
REPO=Path('/home/z00821054/model_pr/vllm-dspark-upstream-20261130')
path=REPO/'vllm/v1/worker/gpu/spec_decode/dspark/speculator.py'
tree=ast.parse(path.read_text())
cls=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='DSparkSpeculator')
method=next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name=='load_draft_model')
probe=next(node for node in ast.walk(method) if isinstance(node,ast.Try))
program=compile(ast.fix_missing_locations(ast.Module(body=[probe],type_ignores=[])),str(path),'exec')

spec=importlib.util.spec_from_file_location('native_gumbel',REPO/'vllm/v1/worker/gpu/sample/gumbel.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
native=module.gumbel_sample


def legacy_kwargs(*args,**kwargs):
    return categorical_sample(*args,**kwargs)


@wraps(native)
def wrapped_legacy(*args,**kwargs):
    assert 'vocab_mapping' not in kwargs
    return categorical_sample(*args,**kwargs)


assert 'vocab_mapping' in inspect.signature(wrapped_legacy).parameters
results={}
for name,callable_,expected in [
    ('native_keyword_only',native,True),
    ('unchanged_ascend',categorical_sample,False),
    ('legacy_kwargs',legacy_kwargs,False),
    ('legacy_with_wraps',wrapped_legacy,False),
    ('opaque_torch_builtin',torch.add,False),
]:
    state={'inspect':inspect,'gumbel_sample':callable_}
    exec(program,state)
    assert state['mapped_sampling'] is expected,(name,state['mapped_sampling'])
    results[name]=state['mapped_sampling']
(ROOT/'capability_results.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results),flush=True)
