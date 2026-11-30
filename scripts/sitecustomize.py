"""Use the upstream sampler for DSpark in both NPU comparison arms."""

import importlib.abc
import importlib.machinery
import importlib.util
import sys
from pathlib import Path


class _Loader(importlib.abc.Loader):
    def __init__(self, wrapped):
        self.wrapped = wrapped

    def create_module(self, spec):
        return self.wrapped.create_module(spec)

    def exec_module(self, module):
        self.wrapped.exec_module(module)
        import vllm

        filename = Path(vllm.__file__).parent / 'v1/worker/gpu/sample/gumbel.py'
        spec = importlib.util.spec_from_file_location('dspark_validation_gumbel', filename)
        native = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = native
        spec.loader.exec_module(native)
        module.dspark_speculator.gumbel_sample = native.gumbel_sample
        import hashlib
        print('DSpark upstream validation sampler:', filename,
              hashlib.sha256(filename.read_bytes()).hexdigest(), flush=True)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != 'vllm_ascend.patch.worker.patch_triton':
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        spec.loader = _Loader(spec.loader)
        return spec


sys.meta_path.insert(0, _Finder())
