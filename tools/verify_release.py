#!/usr/bin/env python3
"""Verify a candidate ZIP and run its standalone consumers from a fresh local Maven repository."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

from release_support import digest, extract_zip, load_manifest, verify_bundle


def settings_file(path, repository, cache, candidate):
    root = ET.Element("settings")
    ET.SubElement(root, "localRepository").text = str(repository)
    mirror = ET.SubElement(ET.SubElement(root, "mirrors"), "mirror")
    ET.SubElement(mirror, "id").text = "cached-upstream"
    ET.SubElement(mirror, "mirrorOf").text = "*,!nnjava-candidate"
    ET.SubElement(mirror, "url").text = cache.as_uri()
    profile = ET.SubElement(ET.SubElement(root, "profiles"), "profile")
    ET.SubElement(profile, "id").text = "nnjava-candidate"
    remote = ET.SubElement(ET.SubElement(profile, "repositories"), "repository")
    ET.SubElement(remote, "id").text = "nnjava-candidate"
    ET.SubElement(remote, "url").text = candidate.as_uri()
    ET.SubElement(ET.SubElement(remote, "releases"), "enabled").text = "true"
    ET.SubElement(ET.SubElement(remote, "snapshots"), "enabled").text = "false"
    ET.SubElement(ET.SubElement(root, "activeProfiles"), "activeProfile").text = "nnjava-candidate"
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache-repository", type=Path, default=Path.home() / ".m2/repository",
                        help="Read-only file mirror for already acquired upstream dependencies and Maven plugins")
    parser.add_argument("--metal", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()): parser.error("Choose an empty verification directory")
    output.mkdir(parents=True, exist_ok=True)
    unpacked = output / "bundle"; extract_zip(args.bundle, unpacked)
    children = list(unpacked.iterdir())
    if len(children) != 1 or not children[0].is_dir(): raise ValueError("Expected one versioned distribution directory")
    bundle = children[0]; info = verify_bundle(bundle)
    source = output / "source"; extract_zip(bundle / "source.zip", source)
    manifest = load_manifest(source)
    if manifest["development_version"] != info["version"]: raise ValueError("Bundled source is not version-coherent")
    repository = output / "repository"; repository.mkdir()
    settings = output / "settings.xml"
    settings_file(settings, repository, args.cache_repository.resolve(), bundle / "maven")
    commands = []

    def run(command, log, cwd=source):
        commands.append(command)
        with (output / log).open("w") as stream:
            subprocess.run(command, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, check=True)

    run([sys.executable, str(bundle / "install.py"), "--repository", str(repository), "--settings", str(settings)], "install.log", bundle)
    run(["mvn", "-B", "-q", "-s", str(settings), "-Dmaven.repo.local=" + str(repository), "-f", str(source / "examples/pom.xml"),
         *(["-Pgpu"] if args.metal else []), "clean", "verify"], "consumer-build.log")
    run([sys.executable, str(source / "tools/verify_module_consumers.py"), "--repository", str(repository), "--nnjava-version", info["version"],
         *(["--gpu-metal"] if args.metal else [])], "consumer-jpms.log")
    checks = {}
    jars = []
    for item in info["artifacts"]:
        for name in item["files"]:
            installed = repository / Path(name).relative_to("maven")
            if not installed.is_file() or digest(installed) != digest(bundle / name): raise ValueError("Installed release differs: " + name)
            checks[name] = digest(installed)
        if item["packaging"] == "jar" and item["artifact"] != "nnjava-backend-gpu":
            jars.append(repository / manifest["group"].replace(".", "/") / item["artifact"] / info["version"] / f"{item['artifact']}-{info['version']}.jar")
    group = repository / "org/dynamisengine"
    # The examples' runtime modules from the pinned upstreams: Vectrix, and DynamisMLKernels' CPU kernels
    # (org.dynamisengine.nn.cpu, required by nnjava-backend-vectrix since the kernels moved out of NNJava).
    vectrix, kernels = manifest["dependencies"]["vectrix"], manifest["dependencies"]["dynamismlkernels"]
    jars.append(group / f"vectrix-core/{vectrix}/vectrix-core-{vectrix}.jar")
    jars.append(group / f"dynamis-ml-kernels-cpu/{kernels}/dynamis-ml-kernels-cpu-{kernels}.jar")
    jackson = manifest["dependencies"]["jackson"]
    jars.append(repository / f"com/fasterxml/jackson/core/jackson-core/{jackson}/jackson-core-{jackson}.jar")
    import os
    run(["java", "--module-path", os.pathsep.join(map(str, jars)), "-m", "org.dynamisengine.nn.examples/org.dynamisengine.nn.examples.Examples", "--list"], "examples.log")
    snapshot_paths = [str(p.relative_to(repository)) for p in group.rglob("*SNAPSHOT*")]
    if snapshot_paths: raise ValueError("Fresh consumer resolved snapshot artifacts: " + str(snapshot_paths))
    report = {"schema": 1, "passed": True, "version": info["version"], "bundle_sha256": digest(args.bundle), "source_commit": info["source_commit"],
              "source": "Version-staged source from the bundle, not the working checkout", "fresh_repository": True,
              "installed_artifact_sha256": checks, "snapshot_paths": snapshot_paths,
              "native_metal_consumers": args.metal, "commands": commands,
              "upstream_resolution": "File mirror of acquired dependency/plugin cache; NNJava installed exclusively from the verified bundle",
              "published": False, "final_release_eligible": info["final_release_eligible"]}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"NNJava {info['version']}: {len(info['artifacts'])} artifacts, fresh-repository consumers and examples passed; unpublished")


if __name__ == "__main__":
    main()
