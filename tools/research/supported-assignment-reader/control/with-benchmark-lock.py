#!/usr/bin/env python3
"""Run a foreground benchmark controller under the same advisory lock as Step 5."""
import argparse
import fcntl
import os
from pathlib import Path
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__, usage="%(prog)s -- COMMAND [ARG ...]")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("provide a foreground command")

    # This filename must match scripts/run-step5-baseline.py on the same host and UID.
    path = Path(tempfile.gettempdir()) / f"dynamisgpu-step5-{os.getuid()}.lock"
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Benchmark lock is busy at {path}", file=sys.stderr)
            return 75

        # exec preserves the controller PID and signal handling. Its open file
        # description owns the lock until the controller exits or closes it.
        os.set_inheritable(lock.fileno(), True)
        os.environ["DYNAMISGPU_BENCHMARK_LOCK_FD"] = str(lock.fileno())
        try:
            os.execvp(command[0], command)
        except FileNotFoundError:
            print(f"Command not found: {command[0]}", file=sys.stderr)
            return 127
        except OSError as exc:
            print(f"Could not launch {command[0]}: {exc}", file=sys.stderr)
            return 126


if __name__ == "__main__":
    sys.exit(main())
