#!/usr/bin/env python3
"""Run one bounded command under the shared M4 Max benchmark lock without queueing.

Checks, in order: the commission's hard stop (22:30 America/Toronto on 2026-12-23, with a margin), every booking in
split-work/benchmark-reservations, memory pressure and load. Then it takes /tmp/dynamis-gpu-benchmark.lock with
LOCK_NB (refusing if another process holds it) and runs the command through ExpressoInference's
scripts/with-benchmark-lock.py, handing it the already-locked descriptor through the wrapper's own inherited-FD
protocol, so the wrapper re-locks the same open file description immediately and never waits in a queue.
The command is killed if it would run past the stop. No retries, timers or background work.
"""
import argparse
import datetime as dt
import fcntl
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

TORONTO = ZoneInfo("America/Toronto")
HARD_STOP = dt.datetime(2026, 12, 23, 22, 30, tzinfo=TORONTO)
MARGIN = dt.timedelta(minutes=5)
LOCK_PATH = "/tmp/dynamis-gpu-benchmark.lock"
WRAPPER = Path("~/Dynamis/AI-extra/ExpressoInference/scripts/with-benchmark-lock.py")
RESERVATIONS = Path("~/Dynamis/AI-extra/split-work/benchmark-reservations")
INHERITED_FD = "DYNAMISGPU_BENCHMARK_LOCK_FD"


def log(message):
    stamp = dt.datetime.now(TORONTO).strftime("%Y-%m-%d %H:%M:%S %Z")
    print(f"[guarded {stamp}] {message}", file=sys.stderr, flush=True)


def bookings():
    pattern = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}) EST to (\d{4}-\d{2}-\d{2} \d{2}:\d{2}) EST")
    for path in sorted(RESERVATIONS.glob("*.txt")):
        text = path.read_text()
        match = pattern.search(text)
        if not match:
            raise SystemExit(f"refusing: unparseable reservation {path.name}")
        start, end = (dt.datetime.strptime(v, "%Y-%m-%d %H:%M").replace(tzinfo=TORONTO) for v in match.groups())
        yield path.name, start, end


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-minutes", type=float, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("command required")
    now = dt.datetime.now(TORONTO)
    end = now + dt.timedelta(minutes=args.max_minutes)
    stop = HARD_STOP - MARGIN
    if end > stop:
        raise SystemExit(f"refusing: bound {end:%H:%M} passes the stop {stop:%H:%M} (hard stop 22:30 Toronto)")
    for name, start, finish in bookings():
        # Protect any booking plus 30 min of setup before it and 30 min of separation after it.
        if now < finish + dt.timedelta(minutes=30) and end > start - dt.timedelta(minutes=30):
            raise SystemExit(f"refusing: overlaps protected interval of {name}")
    pressure = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    free = int(re.search(r"free percentage: (\d+)%", pressure).group(1))
    load = os.getloadavg()[0]
    if free < 20 or load > 12:
        raise SystemExit(f"refusing: host busy (memory free {free}%, load {load:.1f})")
    if not WRAPPER.is_file():
        raise SystemExit(f"refusing: shared wrapper missing at {WRAPPER}")
    fd = os.open(LOCK_PATH, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("refusing: the shared benchmark lock is held; not queueing")
    os.set_inheritable(fd, True)
    env = dict(os.environ, **{INHERITED_FD: str(fd)})
    log(f"lock held; memory free {free}%, load {load:.1f}; bound {args.max_minutes} min (ends by {end:%H:%M}); {' '.join(command)}")
    started = time.monotonic()
    process = subprocess.Popen([sys.executable, str(WRAPPER), "--", *command], env=env, pass_fds=(fd,),
                               start_new_session=True)
    try:
        code = process.wait(timeout=args.max_minutes * 60)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        log("bound reached: command killed")
        code = 124
    finally:
        os.close(fd)
    log(f"exit {code} after {time.monotonic() - started:.0f} s; lock released")
    return code


if __name__ == "__main__":
    sys.exit(main())
