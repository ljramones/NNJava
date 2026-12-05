#!/usr/bin/env python3
"""Verify the NNJava/DynamisGPU boundary against the installed release bundle."""
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from gpu_packages import reserved_declarations

root = Path(__file__).resolve().parents[1]
repository = Path(os.environ["MAVEN_REPOSITORY"]) / "org/dynamisengine"
version = ET.parse(root / "pom.xml").findtext(".//{*}properties/{*}dynamisgpu.version")
exports = set()
reserved_classes = set()
general_kernels = set()
for module in ("api", "kernels", "shaders", "test"):
    artifact = "dynamis-gpu-" + module
    jar = repository / artifact / version / f"{artifact}-{version}.jar"
    descriptor = subprocess.check_output(["jar", "--describe-module", "--file", str(jar)], text=True)
    public_packages = set(re.findall(r"^exports ([\w.]+)$", descriptor, re.M))
    if module in {"api", "kernels"}:
        exports.update(public_packages)
    with zipfile.ZipFile(jar) as archive:
        for entry in archive.namelist():
            path = Path(entry)
            if path.suffix == ".class" and "$" not in path.name and ".".join(path.parts[:-1]) in public_packages:
                reserved_classes.add(path.stem)
            if module == "kernels" and path.suffix == ".spv":
                general_kernels.add(path.stem)

comments = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)
native_packages = re.compile(r"\b(?:org\.lwjgl\.|org\.dynamisengine\.gpu\.(?:metal|vulkan)\.)")
gpu_import = re.compile(r"^\s*import\s+(?:static\s+)?(org\.dynamisengine\.gpu\.[\w.*]+);", re.M)
violations = [f"{source}: declares a package owned by DynamisGPU" for source in reserved_declarations(root)]
for module in root.glob("nnjava-*"):
    gpu_code = module.name in {"nnjava-backend-vectrix-gpu", "nnjava-gguf-metal", "nnjava-gpu-primitives"}
    for source in (module / "src/main").rglob("*"):
        if not source.is_file():
            continue
        reasons = []
        if source.suffix == ".java":
            code = comments.sub("", source.read_text())
            if native_packages.search(code):
                reasons.append("production code refers to a native backend")
            for name in gpu_import.findall(code):
                parts = name.split(".")
                package = ".".join(parts[:next((i for i, part in enumerate(parts)
                                                if part == "*" or part[0].isupper()), len(parts))])
                if package not in exports:
                    reasons.append("production import outside the released compute API: " + name)
            if gpu_code and source.stem in reserved_classes:
                reasons.append("duplicates a DynamisGPU API, kernel or harness type")
        elif source.suffix in {".slang", ".spv", ".metal"} and source.stem in general_kernels:
            reasons.append("duplicates a general DynamisGPU kernel")
        for reason in reasons:
            violations.append(f"{source.relative_to(root)}: {reason}")
if violations:
    sys.exit("\n".join(violations))
print(f"PASS: NNJava kernel ownership against DynamisGPU {version}")
