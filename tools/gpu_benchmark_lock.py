"""Coordinate native GPU timings with the DynamisGPU benchmark launcher."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys


@contextmanager
def lock_for_variants(variants):
    if sys.platform != "darwin" or not any(v.startswith("metal-") for v in variants):
        yield None
        return

    import fcntl
    path = Path("/tmp/dynamis-gpu-benchmark.lock")
    try:
        # The DynamisGPU launcher can already own the lock when it execs this script.
        inherited = int(os.environ.get("DYNAMISGPU_BENCHMARK_LOCK_FD", "-1"))
        same_lock = os.path.samestat(os.fstat(inherited), path.stat())
    except (OSError, ValueError):
        same_lock = False
    if same_lock:
        fcntl.flock(inherited, fcntl.LOCK_EX)
        yield inherited
        return

    try:
        fd = os.open(path, os.O_RDONLY | os.O_CREAT | os.O_EXCL, 0o444)
        os.fchmod(fd, 0o444)
    except FileExistsError:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb"):
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield fd
