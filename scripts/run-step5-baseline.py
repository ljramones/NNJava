#!/usr/bin/env python3
"""Run the Step 5 baseline on the M4 Max. See docs/history/benchmarks-1.15-step5-test-plan.md."""
import argparse
import csv
import datetime as dt
import json
import math
import os
import re
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

PREFIX = "org.dynamisengine.nn.gpu.primitives."
STAGES = [
    ("metal", "precision"), ("vulkan", "precision"),
    ("metal", "stack"), ("vulkan", "stack"),
    ("metal", "selector"), ("vulkan", "selector"),
    ("metal", "decode"), ("vulkan", "decode"), ("metal", "soak"),
]
PROMPTS = "17,63,65,127,512,2048"
PERF_FIELDS = "section variant m n k batch layout input selected rounds gpu_median_us gpu_min_us gpu_p10_us gpu_p90_us wall_median_us encode_median_us check".split()
BLOCK_FIELDS = "backend weights_path phase tokens context layers rounds gpu_median_ms gpu_p10_ms gpu_p90_ms wall_median_ms encode_median_ms tok_s check".split()


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def capture(args, cwd=None):
    try:
        r = subprocess.run(args, cwd=cwd, text=True, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=20)
        return r.stdout.strip() if r.returncode == 0 else "unavailable"
    except (OSError, subprocess.TimeoutExpired):
        return "unavailable"


def job(repo, backend, phase):
    native = backend == "metal"
    suffix = {"precision": "QuantizedTest", "selector": "PerfProbeTest"}.get(phase, "TransformerBlockTest")
    cls = ("Metal" if native else "Vulkan") + suffix
    method = "#unpackF16MatchesUnpackThenCast" if phase == "precision" else ""
    profile = "gpu,metal" if native else "gpu,vulkan"
    cmd = ["mvn", "-o", "-B", "-pl", "nnjava-gpu-primitives",
           "-am", "-P" + profile, "-Dcompute." + backend + ".required=true", "test", "-Dtest=" + cls + method, "-Dsurefire.failIfNoSpecifiedTests=false"]
    env = os.environ.copy()
    if not native:
        sdk = Path(env.get("VULKAN_SDK") or Path.home() / "VulkanSDK/1.4.341.0/macOS")
        icd = sdk / "share/vulkan/icd.d/MoltenVK_icd.json"
        loader = sdk / "lib/libvulkan.1.dylib"
        if not icd.is_file() or not loader.is_file():
            raise ValueError("Missing MoltenVK ICD or loader. Set VULKAN_SDK to the SDK macOS root.")
        env["VK_DRIVER_FILES"] = str(icd)
        cmd += ["-Ddynamisgpu.vk.loader=" + str(loader)]
    if phase == "selector":
        cmd += ["-Dperf.probe=true", "-Dperf.only=selector", "-Dperf.rounds=10"]
    if phase in {"stack", "soak", "decode"}:
        cmd += ["-Dblock.benchmark=true", "-Dblock.weights=Q4K", "-Dblock.layers=32", "-Dblock.rounds=12"]
        if phase == "stack":
            cmd += ["-Dblock.quantPrefill=compare", "-Dblock.prefill=" + PROMPTS, "-Dblock.decode=512"]
        elif phase == "soak":
            cmd += ["-Dblock.quantPrefill=dequant", "-Dblock.prefill=512", "-Dblock.decode=4096", "-Dblock.sustainMinutes=20"]
        else:
            cmd += ["-Dblock.prefill=17", "-Dblock.decode=4096,32768"]
    xml = repo / "nnjava-gpu-primitives/target/surefire-reports" / ("TEST-" + PREFIX + cls + ".xml")
    return cmd, env, xml


def csv_rows(folder, name, lines, fields):
    rows = [x.split("|")[1:] for x in lines if x.startswith(name + "|")]
    if any(len(r) != len(fields) for r in rows):
        raise ValueError(name + " output format changed; see archived XML")
    if rows:
        with (folder / (name + ".csv")).open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(fields)
            w.writerows(rows)
    return [dict(zip(fields, r)) for r in rows]


def verify(xml, folder, backend, phase):
    suite = ET.parse(xml).getroot()
    if int(suite.get("tests", "0")) < 1 or any(int(suite.get(k, "0")) for k in ("skipped", "errors", "failures")):
        raise ValueError("requested hardware class failed or skipped")
    lines = [line.strip() for node in suite.iter("system-out") for line in (node.text or "").splitlines()]
    device = "METAL" if backend == "metal" else "VULKAN"
    if phase == "precision":
        if not any("unpackF16 on Apple M4 Max" in x and "18 format/scale pairs" in x and "4718592 values bit for bit" in x for x in lines):
            raise ValueError("missing M4 Max precision-gate result")
        return
    if not any(x.startswith(("perf-device|Apple M4 Max|" + device + "|", "block-device|Apple M4 Max|" + device + "|")) for x in lines):
        raise ValueError("missing expected Apple hardware device marker")
    if phase == "selector":
        rows = csv_rows(folder, "perf", lines, PERF_FIELDS)
        cases = {}
        unchecked_batched_rows = 0
        for r in rows:
            key = tuple(r[k] for k in ("section", "m", "n", "k", "batch", "layout", "input"))
            variants = cases.setdefault(key, {})
            error = float(r["check"])
            if int(r["batch"]) > 1 and math.isnan(error):
                # The existing baseline probe times these rows without sampling C.
                unchecked_batched_rows += 1
            elif not 0 <= error <= 1:
                raise ValueError("invalid selector accuracy result")
            if r["variant"] in variants or int(r["rounds"]) != 10:
                raise ValueError("duplicate selector row or invalid accuracy/round count")
            variants[r["variant"]] = float(r["gpu_median_us"])
        if len(cases) != 164 or len({k[1:] for k in cases}) != 156:
            raise ValueError("selector coverage changed; inspect raw XML")
        ratios = []
        for key, vs in cases.items():
            required = {"AUTO", "TILED", "SMALL"}
            if backend == "metal":
                required.add("SIMDGROUP_MATRIX")
            if int(key[1]) <= 16:
                required.add("SKINNY")
            if not required.issubset(vs) or any(not math.isfinite(t) or t <= 0 for t in vs.values()):
                raise ValueError("missing forced variant or invalid GPU time: " + str(key))
            ratios.append((vs["AUTO"] / min(v for k, v in vs.items() if k != "AUTO"), key))
        worst, key = max(ratios)
        (folder / "selector-result.json").write_text(json.dumps({"observations": len(cases), "max_regret": worst,
            "worst_case": key, "over_1.15": sum(x > 1.15 for x, _ in ratios),
            "unchecked_batched_variant_rows": unchecked_batched_rows}, indent=2) + "\n")
        return
    rows = csv_rows(folder, "block", lines, BLOCK_FIELDS)
    for r in rows:
        if r["backend"] != device or int(r["layers"]) != 32 or int(r["rounds"]) != 12 or not 0 <= float(r["check"]) <= 1:
            raise ValueError("unexpected block setup or accuracy result")
        if any(not math.isfinite(float(r[k])) or float(r[k]) <= 0 for k in ("wall_median_ms", "gpu_median_ms", "tok_s")):
            raise ValueError("invalid block measurement")
        expected_tokens = r["context"] if r["phase"] == "prefill" else "1"
        if r["tokens"] != expected_tokens:
            raise ValueError("unexpected token count for phase")
    observed = {(r["phase"], r["context"], r["weights_path"]) for r in rows}
    if phase == "stack":
        required = {("prefill", n, "Q4K/" + a) for n in PROMPTS.split(",") for a in ("TILED", "two-pass", "direct", "resident")}
        required.add(("decode", "512", "Q4K"))
    elif phase == "soak":
        required = {("prefill", "512", "Q4K"), ("decode", "4096", "Q4K")}
        if not any(x.startswith("block-selected|Q4K|prefill|512|q=UNPACK16+") for x in lines):
            raise ValueError("soak prefill did not select direct unpack")
        series = [x for x in lines if x.startswith("block-sustained|" + device + "|Q4K|")]
        for x in series:
            counts = re.findall(r"\bn=(\d+)\b", x)
            if len(counts) != 2 or int(counts[0]) == 0 or int(counts[1]) != 32 * int(counts[0]):
                raise ValueError("invalid sustained workload counts")
        minutes = {x.split("|")[3] for x in series}
        if not {"minute=" + str(i) for i in range(1, 21)}.issubset(minutes):
            raise ValueError("incomplete 20-minute series")
    else:
        required = {("prefill", "17", "Q4K"), ("decode", "4096", "Q4K"), ("decode", "32768", "Q4K")}
    if observed != required or len(rows) != len(required):
        raise ValueError("unexpected stack rows; inspect archived XML")
    (folder / "diagnostics.txt").write_text("\n".join(x for x in lines if x.startswith(("block-selected|", "block-stage", "block-sustained|"))) + "\n")


def thermal_reader(out):
    # Foundation exposes system thermal pressure without elevated permissions.
    source = out / "thermal.m"
    exe = out / "thermal"
    source.write_text('#import <Foundation/Foundation.h>\n#include <stdio.h>\nint main(void) { @autoreleasepool { printf("%ld\\n", (long)[[NSProcessInfo processInfo] thermalState]); } return 0; }\n')
    if capture(["xcode-select", "-p"]) != "unavailable":
        capture(["/usr/bin/clang", "-framework", "Foundation", str(source), "-o", str(exe)])
    return exe if exe.is_file() else None


def record_thermal(path, reader):
    value = capture([str(reader)]) if reader else ""
    label = {"0": "nominal", "1": "fair", "2": "serious", "3": "critical"}.get(value, "unknown")
    with path.open("a") as f:
        f.write(utc() + "," + label + "\n")


def run_phase(repo, folder, backend, phase, reader, timeout):
    cmd, env, xml = job(repo, backend, phase)
    before = xml.stat().st_mtime_ns if xml.exists() else None
    (folder / "command.txt").write_text(shlex.join(cmd) + "\nVK_DRIVER_FILES=" + env.get("VK_DRIVER_FILES", "") + "\n")
    path = folder / "thermal.csv"
    path.write_text("utc,system_thermal_state\n")
    with (folder / "maven.log").open("w") as log:
        proc = subprocess.Popen(cmd, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + timeout * 60
        try:
            while proc.poll() is None:
                record_thermal(path, reader)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("per-stage timeout")
                try:
                    proc.wait(timeout=min(60, remaining))
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            fresh = xml.is_file() and xml.stat().st_mtime_ns != before
            if fresh:
                shutil.copy2(xml, folder / "suite.xml")
            (folder / "maven-result.json").write_text(json.dumps(
                {"exit_code": proc.returncode, "fresh_xml": fresh}) + "\n")
    if proc.returncode or not fresh:
        raise ValueError("Maven exit " + str(proc.returncode) + ", fresh Surefire XML " + str(fresh))
    verify(folder / "suite.xml", folder, backend, phase)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--only", help="comma-separated stage names; includes dependent precision checks")
    parser.add_argument("--out", type=Path, help="new output directory, outside the source tree")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--settle-seconds", type=int, default=60)
    parser.add_argument("--timeout-minutes", type=int, default=90, help="per Maven invocation")
    args = parser.parse_args()
    names = {b + "-" + p for b, p in STAGES}
    if args.list:
        print("\n".join(b + "-" + p for b, p in STAGES))
        return 0
    selected = set(args.only.split(",")) if args.only else names.copy()
    if selected - names or args.settle_seconds < 0 or args.timeout_minutes < 1:
        parser.error("invalid stage or duration; see --list")
    for b, p in STAGES:
        if b + "-" + p in selected and p in {"stack", "soak"}:
            selected.add(b + "-precision")
    repo = args.repo.resolve()
    if not (repo / "nnjava-gpu-primitives/pom.xml").is_file() or sys.platform != "darwin":
        parser.error("requires the NNJava checkout on the M4 Max host")
    if args.out and (args.out.resolve() == repo or repo in args.out.resolve().parents):
        parser.error("keep raw results outside the repository")
    tools = os.environ.get("DYNAMISGPU_TOOLS")
    if not tools:
        parser.error("set DYNAMISGPU_TOOLS to the scripts directory from the pinned DynamisGPU workflow")
    sys.path.insert(0, tools)
    from benchmark_lock import benchmark_lock
    with benchmark_lock():
        return run_baseline(args, repo, selected)


def run_baseline(args, repo, selected):
    if args.out:
        out = args.out.resolve()
        out.mkdir(parents=True, exist_ok=False)
    else:
        out = Path(tempfile.mkdtemp(prefix="dynamisgpu-step5-")).resolve()
    print("Results:", out, flush=True)
    info = {key: capture(cmd, repo) for key, cmd in {
        "commit": ["git", "rev-parse", "HEAD"], "status": ["git", "status", "--short", "--branch"],
        "os": ["sw_vers"], "hardware": ["sysctl", "-n", "machdep.cpu.brand_string"], "maven": ["mvn", "-v"],
        "power": ["pmset", "-g", "batt"], "power_settings": ["pmset", "-g", "custom"]}.items()}
    info.update(start_utc=utc(), stages=sorted(selected), settle_seconds=args.settle_seconds)
    (out / "environment.json").write_text(json.dumps(info, indent=2) + "\n")
    reader = thermal_reader(out)
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    results = {}
    for backend, phase in STAGES:
        name = backend + "-" + phase
        if name not in selected:
            continue
        folder = out / name
        folder.mkdir()
        started = utc()
        if phase in {"stack", "soak"} and results.get(backend + "-precision") != "PASS":
            status, note = "BLOCKED", "dependent unpack conformance did not pass"
        else:
            print(started, name, flush=True)
            try:
                if args.settle_seconds and phase != "precision":
                    time.sleep(args.settle_seconds)
                run_phase(repo, folder, backend, phase, reader, args.timeout_minutes)
                status, note = "PASS", "execution and evidence validated"
                if phase == "selector" and json.loads((folder / "selector-result.json").read_text())["over_1.15"]:
                    status, note = "GATE_MISS", "measured selector GPU regret exceeded 1.15; timings preserved"
            except (OSError, ValueError, KeyError, ET.ParseError, TimeoutError) as exc:
                status, note = "FAILED", str(exc)
            except KeyboardInterrupt:
                status, note = "INTERRUPTED", "supervisor interrupted"
        results[name] = status
        with (out / "manifest.jsonl").open("a") as f:
            f.write(json.dumps(dict(stage=name, start=started, end=utc(), status=status, note=note)) + "\n")
        print(name, status, note, flush=True)
        if status == "INTERRUPTED":
            return 130
    return int(any(s != "PASS" for s in results.values()))


if __name__ == "__main__":
    sys.exit(main())
