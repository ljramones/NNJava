"""Terminate a whole measurement process group if it exceeds its frozen ceiling."""
import os
import signal
import subprocess
import sys
fd = int(os.environ["DYNAMISGPU_BENCHMARK_LOCK_FD"])
p = subprocess.Popen(sys.argv[2:], start_new_session=True, pass_fds=(fd,))
try:
    status = p.wait(timeout=int(sys.argv[1]))
except subprocess.TimeoutExpired:
    os.killpg(p.pid, signal.SIGTERM)
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
    status = 124
raise SystemExit(status)
