"""Generate the ML shader artifacts with ShaderBuild from the verified DynamisGPU release."""
import argparse
import filecmp
import os
from pathlib import Path
import subprocess
import tempfile
from xml.etree import ElementTree as ET

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--check", action="store_true", help="compare a separate build to every committed artifact")
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
version = ET.parse(root / "pom.xml").findtext(".//{*}properties/{*}dynamisgpu.version")
jar = Path(os.environ["MAVEN_REPOSITORY"]) / "org/dynamisengine/dynamis-gpu-shaders" / version / f"dynamis-gpu-shaders-{version}.jar"
source = root / "nnjava-gpu-primitives/src/main/slang"
resources = root / "nnjava-gpu-primitives/src/main/resources/org/dynamisengine/nn/gpu/primitives/kernels"
def generate(source, resources, extra):
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        subprocess.run(["java", "-cp", str(jar), "org.dynamisengine.gpu.shaders.ShaderBuild",
                        "--src", str(source), "--kernels", str(source / "kernels.list"), "--out", str(dest), *extra], check=True)
        if args.check:
            comparison = filecmp.dircmp(dest, resources)
            mismatch = set(comparison.left_only + comparison.right_only)
            mismatch.update(name for name in comparison.common_files
                            if not filecmp.cmp(dest / name, resources / name, shallow=False))
            if mismatch:
                raise SystemExit("Shader outputs differ: " + ", ".join(sorted(mismatch)))
        else:
            import shutil
            resources.mkdir(parents=True, exist_ok=True)
            for file in resources.iterdir():
                if file.is_file() and not (dest / file.name).exists():
                    file.unlink()
            for file in dest.iterdir():
                shutil.copyfile(file, resources / file.name)

generate(source, resources, [])
probes = source.parents[1] / "test/slang"
probe_resources = source.parents[1] / "test/resources/org/dynamisengine/nn/gpu/primitives/testkernels"
generate(probes, probe_resources, ["--preserve-float32", "--include", str(source),
                                   "--hash", str(source), "--hash", str(probes), "--manifest", "testkernels.properties"])
