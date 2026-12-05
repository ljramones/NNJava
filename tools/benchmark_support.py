"""Select benchmark runs that need the shared DynamisGPU host lock."""
from contextlib import contextmanager
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys


@contextmanager
def lock_for_variants(variants):
    if sys.platform != "darwin" or not any(v.startswith("metal-") for v in variants):
        yield None
        return
    default = Path(__file__).resolve().parents[1] / ".ci/gpu-build-tools/scripts"
    source = Path(os.environ.get("DYNAMISGPU_TOOLS", default)) / "benchmark_lock.py"
    if not source.is_file():
        raise FileNotFoundError(f"{source} is missing. Set DYNAMISGPU_TOOLS to the DynamisGPU scripts directory.")
    spec = spec_from_file_location("dynamisgpu_benchmark_lock", source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    with module.benchmark_lock() as fd:
        yield fd
