#!/usr/bin/env python3
"""Build a local, audited Maven candidate bundle from an immutable Git revision. Does not publish."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET

from benchmark_support import DYNAMISGPU_VERSION
KERNELS_VERSION = ET.parse(Path(__file__).resolve().parents[1] / "pom.xml").findtext(".//{*}properties/{*}dynamismlkernels.version")

from release_support import (check_version, coordinates, digest, load_manifest, rewrite_versions,
                             verify_bundle, write_checksums, write_zip)

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", help="Defaults to the committed candidate version")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ref", default="HEAD", help="Committed source revision; working-tree edits are not packaged")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--metal", action="store_true", help="Run native Metal tests during candidate construction")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()): parser.error("Choose an empty output directory; existing builds are not overwritten")
    commit = subprocess.check_output(["git", "rev-parse", "--verify", args.ref + "^{commit}"], cwd=ROOT, text=True).strip()
    output.mkdir(parents=True, exist_ok=True)
    archive = output / "committed-source.tar"
    with archive.open("wb") as stream:
        subprocess.run(["git", "archive", "--format=tar", commit], cwd=ROOT, stdout=stream, check=True)
    source = output / "source"; source.mkdir()
    with tarfile.open(archive) as content: content.extractall(source, filter="data")
    manifest = load_manifest(source)
    version = args.version or manifest["candidate_version"]
    check_version(version, manifest)
    original_files = sorted(p.relative_to(source) for p in source.rglob("*") if p.is_file())
    changed = rewrite_versions(source, version, manifest, commit)
    staged_manifest = load_manifest(source)
    python_command = [sys.executable, "-m", "unittest", "discover", "-s", "tools", "-p", "test_*.py", "-v"]
    with (output / "python-tests.log").open("w") as stream:
        subprocess.run(python_command, cwd=source, stdout=stream, stderr=subprocess.STDOUT, check=True)
    profiles = "release-bundle,gpu,benchmarks" + (",metal" if args.metal else "")
    timestamp = subprocess.check_output(["git", "show", "-s", "--format=%cI", commit], cwd=ROOT, text=True).strip()
    command = ["mvn", "-B", "-q", "-P" + profiles, "-Dproject.build.outputTimestamp=" + timestamp]
    if args.offline: command += ["-o"]
    command += ["clean", "install"]
    with (output / "build.log").open("w") as stream:
        subprocess.run(command, cwd=source, stdout=stream, stderr=subprocess.STDOUT, check=True)
    # Relative to the staged source (the working directory), so build-info.json does not record the output path.
    consumer_command = ["mvn", "-B", "-q", "-f", "examples/pom.xml", "-Pgpu"]
    if args.offline: consumer_command += ["-o"]
    consumer_command += ["clean", "verify"]
    with (output / "initial-consumers.log").open("w") as stream:
        subprocess.run(consumer_command, cwd=source, stdout=stream, stderr=subprocess.STDOUT, check=True)
    bundle = output / ("nnjava-" + version); bundle.mkdir()
    inventory = []
    for item in manifest["artifacts"]:
        name = item["artifact"]
        if coordinates(source / item["directory"] / "pom.xml") != (manifest["group"], name, version):
            raise ValueError("Staged coordinate mismatch: " + name)
        relative = Path("maven") / manifest["group"].replace(".", "/") / name / version
        destination = bundle / relative; destination.mkdir(parents=True)
        stem = name + "-" + version; files = []
        candidates = [(source / item["directory"] / "pom.xml", destination / (stem + ".pom"))]
        if item["packaging"] == "jar":
            for suffix in [".jar", "-sources.jar", "-javadoc.jar"]:
                candidates.append((source / item["directory"] / "target" / (stem + suffix), destination / (stem + suffix)))
        for origin, target in candidates:
            shutil.copyfile(origin, target)
            files.append(target.relative_to(bundle).as_posix())
            target.with_name(target.name + ".sha256").write_text(digest(target) + "\n")
        if item["packaging"] == "jar":
            description = subprocess.check_output(["jar", "--describe-module", "--file", str(destination / (stem + ".jar"))], text=True)
            if description.split()[0] != item["jpms"] + "@" + version:
                raise ValueError("Packaged JPMS identity mismatch: " + name)
        inventory.append(dict(item, files=files))
    tests = {key: 0 for key in ("tests", "failures", "errors", "skipped")}
    for path in source.glob("*/target/surefire-reports/TEST-*.xml"):
        suite = ET.parse(path).getroot()
        if any(suite.get(key) is None for key in tests):
            raise ValueError(f"Surefire report without its counts: {path}")
        for key in tests: tests[key] += int(suite.get(key))
    # Executed tests, not reported ones: an all-skipped build has no passing test evidence (guards fail closed).
    if tests["tests"] - tests["skipped"] <= 0 or tests["failures"] or tests["errors"]:
        raise ValueError("Candidate build has no passing test evidence")
    if args.metal and tests["skipped"]: raise ValueError("Native candidate qualification must not skip tests")
    shutil.copyfile(source / "LICENSE", bundle / "LICENSE")
    shutil.copyfile(source / "tools/release_install.py", bundle / "install.py")
    shutil.copyfile(source / "tools/release_support.py", bundle / "release_support.py")
    (bundle / "compatibility.json").write_text(json.dumps(staged_manifest, indent=2) + "\n")
    final = "-" not in version
    (bundle / "README.md").write_text(
        (f"# NNJava {version} Maven bundle\n\n"
         f"Release bundle built from source commit {commit}. Read compatibility.json for accepted scopes.\n\n" if final else
         f"# NNJava {version} local Maven candidate\n\n"
         "This candidate is unpublished. Read compatibility.json for accepted scopes and open final-release gates.\n\n") +
        f"Requires Java 25 and Maven. Install the published Vectrix 5.0.0, DynamisGPU {DYNAMISGPU_VERSION} and DynamisMLKernels {KERNELS_VERSION}\n"
        "Maven bundles first.\n"
        "Numerical dependencies are pinned and are not redistributed here.\n\n"
        "Run `python3 install.py` to verify checksums and install NNJava into the local Maven repository.\n"
        "Use `--repository PATH` for another local repository; `--settings FILE` selects Maven settings.\n"
        "Sources and API documentation accompany each modular JAR. source.zip contains the version-staged source and consumers.\n"
        "The optional inference module adds no concrete backend or training/data modules; applications select a provider.\n"
        "Longer Q4_0/FP16 paging is accepted per numerical tier (Q4-FP16-LONG, closed); see compatibility.json.\n"
        "Building this bundle performs no signing, Git tag, remote deployment or publication.\n")
    write_zip(bundle / "source.zip", [(path.as_posix(), source / path) for path in original_files])
    info = {"schema": 1, "version": version, "source_commit": commit, "source_development_version": manifest["development_version"],
            "staged_poms": changed, "dependencies": manifest["dependencies"], "artifacts": inventory,
            "python_command": python_command, "build_command": command, "initial_consumer_command": consumer_command,
            "test_results": tests, "native_metal_tests": args.metal,
            "final_release_eligible": not any(g["required_for_final"] and g["status"] != "closed" for g in manifest["open_gates"]),
            "published": False, "qualification": "Local build and bundle audit; fresh-repository consumer verification is a separate required step"}
    (bundle / "build-info.json").write_text(json.dumps(info, indent=2) + "\n")
    write_checksums(bundle); verify_bundle(bundle)
    archive_path = output / ("nnjava-" + version + "-maven.zip")
    write_zip(archive_path, [(p.relative_to(output).as_posix(), p) for p in bundle.rglob("*") if p.is_file()])
    archive_path.with_suffix(archive_path.suffix + ".sha256").write_text(digest(archive_path) + "  " + archive_path.name + "\n")
    print(json.dumps({"bundle": str(archive_path), "sha256": digest(archive_path), "source_commit": commit,
                      "artifacts": len(inventory), "test_results": tests, "published": False, "final_release_eligible": info["final_release_eligible"]}, indent=2))


if __name__ == "__main__":
    main()
