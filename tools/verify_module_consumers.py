#!/usr/bin/env python3
"""Run packaged JPMS consumers after mvn install and consumer compilation."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

parser = argparse.ArgumentParser()
parser.add_argument("--gpu-metal", action="store_true")
parser.add_argument("--nnjava-version", help="Defaults to the repository parent version")
parser.add_argument("--repository", type=Path, default=Path.home() / ".m2/repository")
parser.add_argument("--pretrained-dir", type=Path, help="Opt-in pinned SmolLM2 assets plus independently generated reference")
parser.add_argument("--pretrained-report", type=Path)
parser.add_argument("--pretrained-provider", choices=("vectrix", "vectrix-gpu-exact", "dynamis-gpu-throughput"), default="vectrix")
parser.add_argument("--pretrained-inference", choices=("fp32", "paged-fp16", "paged-fp16-replay"), default="fp32")
parser.add_argument("--simd", action="store_true", help="Use installed SIMD Vectrix artifacts and enable the vector module")
parser.add_argument("--gguf-dir", type=Path, help="Opt-in local Q4_0 model.gguf and independent reference.json")
parser.add_argument("--gguf-report", type=Path)
parser.add_argument("--text-report", type=Path, help="Verify full text workflow using supplied --pretrained-dir or --gguf-dir assets")
args = parser.parse_args()
if (args.gguf_dir or args.gguf_report) and not args.gpu_metal:
    parser.error("GGUF acceptance requires --gpu-metal")
if args.gguf_report and not args.gguf_dir:
    parser.error("--gguf-report requires --gguf-dir")
if args.pretrained_report and args.pretrained_dir is None:
    parser.error("--pretrained-report requires --pretrained-dir")
if args.pretrained_provider != "vectrix" and (not args.gpu_metal or args.pretrained_dir is None):
    parser.error("A GPU pretrained provider requires --gpu-metal and --pretrained-dir")
if args.text_report and args.gguf_dir and args.pretrained_dir is None:
    parser.error("GGUF text acceptance also requires --pretrained-dir for its matching external tokenizer.json")
if args.text_report and not (args.pretrained_dir or args.gguf_dir):
    parser.error("--text-report requires --pretrained-dir or --gguf-dir")
root = Path(__file__).resolve().parents[1]
if args.pretrained_inference != "fp32" and args.pretrained_provider != "dynamis-gpu-throughput":
    parser.error("Paged FP16 inference requires --pretrained-provider dynamis-gpu-throughput")
nnjava_version = args.nnjava_version or ET.parse(root / "pom.xml").getroot().findtext("{http://maven.apache.org/POM/4.0.0}version")
repository = args.repository / "org/dynamisengine"

def artifact(name, version, classifier=""):
    suffix = f"-{classifier}" if classifier else ""
    path = repository / name / version / f"{name}-{version}{suffix}.jar"
    if not path.is_file():
        raise SystemExit(f"Missing installed artifact: {path}")
    return path

def run(module, paths, *arguments, native=False):
    command = ["java"]
    if args.simd:
        command += ["--add-modules", "jdk.incubator.vector"]
    if native:
        # The native Metal jar has no GpuProvider service entry, so resolve the supplied runtime explicitly.
        command += ["--add-modules", "org.dynamisengine.gpu.metal", "--enable-native-access=org.dynamisengine.gpu.metal"]
        # Published shader packages are encapsulated; KernelLibrary reads them
        # from dynamis-gpu-api. Open only these resource packages to that module.
        for shader_module, package in (
                ("org.dynamisengine.vectrix.compute", "org.dynamisengine.vectrix.compute.kernels"),
                ("org.dynamisengine.gpu.primitives", "org.dynamisengine.gpu.primitives.kernels"),
                ("org.dynamisengine.gpu.primitives", "org.dynamisengine.gpu.primitives.metal")):
            command += ["--add-opens", f"{shader_module}/{package}=org.dynamisengine.gpu.api"]
    command += ["--module-path", os.pathsep.join(map(str, paths)), "-m", module, *arguments]
    subprocess.run(command, check=True, cwd=root)

numerics = [artifact(name, "5.0.0-alpha.1", "simd" if args.simd else "") for name in ("vectrix-core", "vectrix-ml")]
jackson_version = ET.parse(root / "nnjava-bom/pom.xml").getroot().findtext(
    "{http://maven.apache.org/POM/4.0.0}properties/{http://maven.apache.org/POM/4.0.0}jackson.version")
if not jackson_version:
    raise SystemExit("The BOM must define jackson.version")
formats = [artifact("nnjava-formats", nnjava_version),
           args.repository / f"com/fasterxml/jackson/core/jackson-core/{jackson_version}/jackson-core-{jackson_version}.jar"]
run("example.nnjava.formats/example.FormatsConsumer",
    [root / "examples/formats-consumer/target/classes", *formats])
training = [artifact(name, nnjava_version) for name in
            ("neuralnetworks", "nnjava", "nnjava-core", "nnjava-nn", "nnjava-transformer",
             "nnjava-data", "nnjava-io", "nnjava-training", "nnjava-generation", "nnjava-backend-vectrix")]
run("example.nnjava.training/example.LibraryConsumer",
    [root / "examples/consumer/target/classes", *training, *formats, *numerics])
with tempfile.TemporaryDirectory(prefix="nnjava-finetuning-consumer-") as temporary:
    run("example.nnjava.finetuning/example.PretrainedFineTuningConsumer",
        [root / "examples/finetuning-consumer/target/classes", *training, *formats, *numerics,
         artifact("nnjava-pretrained", nnjava_version), artifact("nnjava-tokenizers", nnjava_version)],
        "--phase", "self-test", "--model-dir", str(root / "nnjava-integration-tests/src/test/resources/pretrained/tied-llama"), "--output", temporary)
inference = [artifact(name, nnjava_version) for name in
             ("nnjava-core", "nnjava-nn", "nnjava-transformer", "nnjava-io", "nnjava-backend-vectrix")]
run("example.nnjava.inference/example.InferenceConsumer",
    [root / "examples/inference-consumer/target/classes", *inference, *formats, *numerics])
generation = [artifact(name, nnjava_version) for name in
              ("nnjava-generation", "nnjava-core", "nnjava-nn", "nnjava-transformer", "nnjava-backend-vectrix")]
run("example.nnjava.generation/example.GenerationConsumer",
    [root / "examples/generation-consumer/target/classes", *generation, *numerics])
run("example.nnjava.tokenizers/example.TokenizerConsumer",
    [root / "examples/tokenizer-consumer/target/classes", artifact("nnjava-tokenizers", nnjava_version), *formats])
pretrained = [artifact(name, nnjava_version) for name in ("nnjava-pretrained", "nnjava-tokenizers", "nnjava-io")]
pretrained_arguments = ["--self-test"] if args.pretrained_dir is None else [str(args.pretrained_dir.resolve())]
if args.pretrained_report:
    pretrained_arguments.append(str(args.pretrained_report.resolve()))
if args.pretrained_provider == "vectrix":
    run("example.nnjava.pretrained/example.PretrainedConsumer",
        [root / "examples/pretrained-consumer/target/classes", *pretrained, *generation, *formats, *numerics], *pretrained_arguments)
text_modules = [root / "examples/text-consumer/target/classes", artifact("nnjava-inference", nnjava_version), *pretrained, *generation, *formats, *numerics]
run("example.nnjava.text/example.TextWorkflowConsumer", list(dict.fromkeys(text_modules)), "--self-test")
if args.text_report and not args.gguf_dir and args.pretrained_provider == "vectrix":
    run("example.nnjava.text/example.TextWorkflowConsumer", list(dict.fromkeys(text_modules)),
        "safetensors", str(args.pretrained_dir), str(args.pretrained_dir / "tokenizer.json"), str(args.pretrained_dir / "reference.json"), str(args.text_report), "vectrix")
if args.gpu_metal:
    gpu = [artifact(name, nnjava_version) for name in ("nnjava-core", "nnjava-backend-vectrix-gpu")]
    gpu += [artifact("vectrix-gpu", "5.0.0-alpha.1"), *numerics]
    gpu += [artifact(name, "1.17.1") for name in ("dynamis-gpu-api", "dynamis-gpu-primitives", "dynamis-gpu-metal")]
    for provider in ("vectrix-gpu-exact", "dynamis-gpu-throughput"):
        run("example.nnjava.gpu/example.GpuConsumer",
            [root / "examples/gpu-consumer/target/classes", *gpu], provider, native=True)
        training_modules = [artifact(name, nnjava_version) for name in
                            ("nnjava-nn", "nnjava-transformer", "nnjava-data", "nnjava-io", "nnjava-training")]
        run("example.nnjava.gpu.training/example.GpuTrainingConsumer",
            [root / "examples/gpu-training-consumer/target/classes", *training_modules, *formats, *gpu], provider, native=True)
    model_modules = [path for path in generation if path.name != f"nnjava-backend-vectrix-{nnjava_version}.jar"]
    paths = list(dict.fromkeys([root / "examples/pretrained-consumer/target/classes", *pretrained, *model_modules, *formats, *gpu]))
    gguf_directory = args.gguf_dir or root / "nnjava-integration-tests/src/test/resources/pretrained/gguf/q4"
    gguf_arguments = [str(gguf_directory / "model.gguf"), str(gguf_directory / "reference.json")]
    if args.gguf_report:
        gguf_arguments.append(str(args.gguf_report.resolve()))
    run("example.nnjava.pretrained/example.GgufConsumer", paths, *gguf_arguments, native=True)
    if args.text_report and (args.gguf_dir or args.pretrained_provider != "vectrix"):
        if args.gguf_dir:
            directory = args.gguf_dir
            text_arguments = ["gguf", str(directory / "model.gguf"), str(args.pretrained_dir / "tokenizer.json"), str(directory / "reference.json"), str(args.text_report), "dynamis-gpu-throughput"]
        else:
            directory = args.pretrained_dir
            text_arguments = ["safetensors", str(directory), str(directory / "tokenizer.json"), str(directory / "reference.json"), str(args.text_report), args.pretrained_provider]
        text_paths = [root / "examples/text-consumer/target/classes", artifact("nnjava-inference", nnjava_version), *paths[1:]]
        run("example.nnjava.text/example.TextWorkflowConsumer", text_paths, *text_arguments, native=True)
    if args.pretrained_provider != "vectrix":
        report = args.pretrained_report or args.pretrained_dir / f"nnjava-{args.pretrained_provider}.json"
        # Deliberately omit the CPU provider; generation borrows the selected GPU model and device caches.
        model_modules = [path for path in generation if path.name != f"nnjava-backend-vectrix-{nnjava_version}.jar"]
        paths = list(dict.fromkeys([root / "examples/pretrained-consumer/target/classes", *pretrained, *model_modules, *formats, *gpu]))
        run("example.nnjava.pretrained/example.PretrainedConsumer", paths,
            str(args.pretrained_dir.resolve()), str(report.resolve()), args.pretrained_provider, args.pretrained_inference, native=True)
