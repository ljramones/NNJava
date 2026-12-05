import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from gpu_benchmark_lock import lock_for_variants


class GpuBenchmarkLockTest(unittest.TestCase):
    def test_cpu_only_needs_no_lock(self):
        with lock_for_variants(["cpu-scalar", "cpu-simd"]) as fd:
            self.assertIsNone(fd)

    @unittest.skipUnless(os.name == "posix", "uses a POSIX descriptor shared by the Mac runners")
    def test_qualification_child_reuses_controllers_lock(self):
        with patch.object(sys, "platform", "darwin"), lock_for_variants(["metal-exact"]) as fd:
            child = subprocess.run(
                [sys.executable, "-c", """import sys
sys.platform = 'darwin'
from gpu_benchmark_lock import lock_for_variants
with lock_for_variants(['metal-throughput']) as inherited:
    print(inherited)
"""],
                cwd=Path(__file__).parent,
                env={**os.environ, "DYNAMISGPU_BENCHMARK_LOCK_FD": str(fd)},
                pass_fds=(fd,), capture_output=True, text=True, check=True, timeout=5)
            self.assertEqual(child.stdout.strip(), str(fd))
