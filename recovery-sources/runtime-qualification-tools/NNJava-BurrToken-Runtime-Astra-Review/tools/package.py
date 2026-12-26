"""Assemble the portable review archive: patches, bundle, sanitized receipts, identities, trees, checksums."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

W = Path.home() / "Dynamis/AI-extra/split-work/scratch/nnjava-burrtoken-runtime"
HOME = str(Path.home())
NAME = "NNJava-BurrToken-Runtime-Astra-Review"
STAGE = W / "package" / NAME
REVIEW = Path.home() / "Dynamis/AI-extra/tmp/NNJava-BurrToken-Runtime-Review"
REPO = W / "nnjava"
BASE = "ee0cb830bf023b3cd5cbb474de4888ad6b3f932b"
CANDIDATE = "integration/burrtoken-runtime-refresh"
BONLY = "checkpoint/B-burrtoken-only"
SOLE = "integration/burrtoken-sole-encoder"
CANDIDATE_HEAD = "d5203c29d028ccf9b25abdedc60cd379c59f57c5"
ADDENDUM = "NNJava-BurrToken-Sole-Encoder-Addendum.md"
E = W / "evidence"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sanitize(text):
    text = text.replace(str(W), "<workspace>").replace(HOME, "~")
    text = re.sub(r"/(?:private/)?var/folders/[\w/.+-]+", "<system-temp>", text)
    return text


def put(relative, content):
    target = STAGE / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(sanitize(content) if isinstance(content, str) else content)


def copy_text(source, relative):
    put(relative, Path(source).read_text(encoding="utf-8", errors="strict"))


def git(*args, cwd=REPO):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


if STAGE.exists():
    shutil.rmtree(STAGE)
STAGE.mkdir(parents=True)

# Patches and bundle.
for name, ref in (("integration", CANDIDATE), ("checkpoint-B-only", BONLY)):
    out = STAGE / "patches" / name
    out.mkdir(parents=True)
    git("format-patch", "--quiet", "--no-signature", "-o", str(out), f"{BASE}..{ref}")
    for patch in out.iterdir():
        patch.write_text(sanitize(patch.read_text()))
(STAGE / "bundle").mkdir()
git("bundle", "create", str(STAGE / "bundle/nnjava-burrtoken-runtime.bundle"), f"{BASE}..{CANDIDATE}", f"{BASE}..{BONLY}")

# Report.
copy_text(W / "package-src/NNJava-BurrToken-Runtime-Report.md", "NNJava-BurrToken-Runtime-Report.md")

# Receipts.
R = E / "receipts-D"
for name in ("smollm2-parity-scalar.json", "smollm2-parity-vector.json", "smollm2-training-data-scalar.json",
             "smollm2-training-data-vector.json", "hf-oracle-scalar.json", "hf-oracle-vector.json",
             "smollm2-oracle-exchange-scalar.jsonl"):
    copy_text(R / name, f"receipts/parity/{name}")
put("receipts/parity/exchange-identity.json", json.dumps({
    "smollm2-oracle-exchange-scalar.jsonl": sha(R / "smollm2-oracle-exchange-scalar.jsonl"),
    "smollm2-oracle-exchange-vector.jsonl": sha(R / "smollm2-oracle-exchange-vector.jsonl"),
    "identical": sha(R / "smollm2-oracle-exchange-scalar.jsonl") == sha(R / "smollm2-oracle-exchange-vector.jsonl"),
    "note": "Only the scalar file is included; the vector file is byte-identical."}, indent=1) + "\n")

for label in ("A", "C", "Bonly", "D"):
    for run in ("scalar", "simd-gpu", "metal"):
        copy_text(E / f"{label}-{run}-tests.json", f"receipts/tests/{label}-{run}-tests.json")
for label in ("Bonly", "D"):
    for run in ("scalar", "simd"):
        copy_text(E / f"{label}-adapter-{run}-tests.json", f"receipts/tests/{label}-provider-{run}-tests.json")
    copy_text(E / f"{label}-reconcile.json", f"receipts/tests/{label}-reconcile-with-A.json")
for label in ("A", "Bonly", "D"):
    log = E / f"{label}-pytools.log"
    put(f"receipts/tests/{label}-tooling-tests.txt", "".join(log.read_text().splitlines(True)[-3:]))

def conformance_summary(label):
    text = (E / f"{label}-conformance-metal.log").read_text()
    lines = [l for l in text.splitlines() if re.match(r"(Executed \d+ of|exact-tier twin gate|metal-prompt|Exact tier twin gate)", l)]
    device = sorted(set(re.findall(r"METAL:metal:0:[A-Za-z0-9 ]+", text)))[:1]
    extras = sorted(set(re.findall(r"subgroups \d+|FUSED_FMA[=: ]*\w+", text)))
    build = "BUILD SUCCESS" if "BUILD FAILURE" not in text and "BUILD SUCCESS" in text else "BUILD NOT SUCCESSFUL"
    return f"== {label} ({build}; device {device}; {extras})\n" + "\n".join(lines) + "\n"


put("receipts/metal/conformance-summary.txt", "\n".join(conformance_summary(label) for label in ("A", "C", "Bonly", "D")))
copy_text(E / "exact-tier-dumps.json", "receipts/metal/exact-tier-logit-dumps.json")

for name in ("compare.json", "compare-Bonly.json", "compare-D.json"):
    copy_text(E / "route" / name, f"receipts/route/{name}")
for name in ("D-legacy", "D-burrtoken"):
    copy_text(E / "route" / name / "survey/prepared.json", f"receipts/route/{name}-survey-prepared.json")
    copy_text(E / "route" / name / "survey/commands.json", f"receipts/route/{name}-survey-commands.json")
listings = {}
for name in ("A-legacy", "D-legacy", "D-burrtoken", "B-burrtoken-repeat", "A-consumes-burrtoken"):
    d = E / "route" / name / "data-efficiency"
    listings[name] = {p.relative_to(d).as_posix(): sha(p) for p in sorted(d.rglob("*")) if p.is_file()}
put("receipts/route/data-efficiency-file-hashes.json", json.dumps(listings, indent=1) + "\n")
refusals = {}
for name in ("D-neg-noprofile", "D-neg-family", "D-neg-tampered", "D-neg-stalefile"):
    texts = [(E / "route" / f"{name}.log")]
    texts += list((E / "route" / name).rglob("survey.log")) if (E / "route" / name).exists() else []
    found = [l.strip() for t in texts for l in t.read_text().splitlines() if "Exception in thread" in l or ": error:" in l]
    refusals[name] = found[:1]
neg = E / "route" / "B-neg-unknown"
refusals["unknown-provider and wrong-configuration (console)"] = [
    "sentencepiece exit 1 | java.lang.IllegalArgumentException: Unknown tokenizer provider: sentencepiece",
    "utf8-bytes exit 1 | java.lang.IllegalArgumentException: Unknown utf8-bytes configuration setting"]
put("receipts/route/refusals.json", json.dumps(refusals, indent=1) + "\n")

F = E / "final"
for name in ("steps.txt", "commit.txt", "consumer-module-path.log", "consumer-class-path.log", "module-consumers.log",
             "check-adapter-routing.log", "check-gpu-ownership.log", "consumer-runtime.txt"):
    copy_text(F / name, f"receipts/clean-build/{name}")
put("receipts/clean-build/bundles-verified.txt", "\n".join(l for l in (F / "bundles.log").read_text().splitlines() if l.endswith(": OK")) + "\n")
copy_text(F / "scalar-tests.json", "receipts/clean-build/scalar-tests.json")
copy_text(F / "simd-tests.json", "receipts/clean-build/simd-tests.json")
copy_text(F / "dynamis-artifacts.sha256", "identities/clean-repository-dynamis-artifacts.sha256")
copy_text(E / "guard-ledger.txt", "receipts/hardware/guard-ledger.txt")

for path in sorted((E / "deptree").glob("*.txt")):
    copy_text(path, f"dependency-trees/{path.name}")

# Identities and fixtures.
downloads = W / "downloads"
identities = {
    "base": BASE, "candidate": git("rev-parse", CANDIDATE).strip(), "checkpoint_C": git("rev-parse", "b3508ac").strip(),
    "checkpoint_B_only": git("rev-parse", BONLY).strip(),
    "burrtoken": {"version": "2.0.0", "tag": "v2.0.0", "source_revision": "5f89191fe3cada30c327599b179fd2a2f04aced7",
                  "jar_sha256": sha(downloads / "burrtoken-2.0.0/burrtoken-2.0.0.jar"),
                  "maven_bundle_sha256": sha(downloads / "burrtoken-2.0.0/burrtoken-2.0.0-maven.zip"),
                  "conformance_jar_sha256": sha(downloads / "burrtoken-2.0.0/burrtoken-2.0.0-conformance.jar"),
                  "release_sha256sums": (downloads / "burrtoken-2.0.0/SHA256SUMS").read_text().splitlines()},
    "dynamismlkernels": {"version": "0.2.1", "release_commit": "344549eb522df45509ba823bef96aea765861ec9",
                         "replaces": "0.2.1-SNAPSHOT built from 1c6fa85 (ancestor of the release)",
                         "maven_bundle_sha256": "b1542ff336a0ac9e90d463777028ab6a4beb2fd6c84de0e174666af4c23325e6",
                         "release_sha256sums": (downloads / "dmk-0.2.1/SHA256SUMS").read_text().splitlines()},
    "dynamisgpu": {"version": "2.1.0", "maven_bundle_sha256": "19936979a8ec5efbef1b7175d545c3e0a5555b5527296d3f5164f8800e99eed1", "change": "none"},
    "vectrix": {"version": "5.0.0", "maven_bundle_sha256": "b68f1539d3c6d378c284ad8fdbdb80ebe1d355f149e194656d60b039878902c2", "change": "none"},
    "dynamis_parent": {"version": "1.0.1", "maven_bundle_sha256": "255cb2855ca4829ac965c10b99d61c046fd1b9b4b0f46ddaaade1c54ed761bff", "change": "none"},
    "release_discovery_utc": "2026-12-23T23:26:43Z",
}
put("identities/artifacts.json", json.dumps(identities, indent=1) + "\n")
smol = Path(HOME) / ".cache/expresso-bench/nnjava-reference/smollm2-135m/tokenizer.json"
parity = json.loads((R / "smollm2-parity-scalar.json").read_text())
fixtures = {
    "smollm2_135m_tokenizer_json": {"sha256": sha(smol), "source": "reference cache, pinned by tools/pretrained/smollm2-135m.json (revision 93efa2f0)"},
    "burrtoken_definition_id": "burr.bpe.v1:846a403d451d6bfaaa9accc818c6277c5e02389205170d3a08e0f65272b29f96",
    "smollm2_vocab_gguf_from_burrtoken_fixture_script": {"sha256": sha(E / "burr-fixture/smollm2-vocab.gguf"), "note": "generated; not included"},
    "parity_inputs": {"sha256": parity["inputs_sha256"], "count": parity["inputs"], "seed": parity["generated_seed"]},
    "data_efficiency_fixture_json": sha(REPO / "tools/pretrained/data-efficiency-fixture.json"),
    "finetuning_fixture_json": sha(REPO / "tools/pretrained/finetuning-fixture.json"),
    "exact_tier_synthetic_gguf": sha(next((W / "tmp").glob("exact-tier-twin.*/synthetic-llama-q4_0.gguf"))),
    "hf_oracle": "huggingface tokenizers 0.22.2 in the hash-pinned NNJava reference environment (Python 3.12.16)",
}
put("identities/fixtures.json", json.dumps(fixtures, indent=1) + "\n")
environment = {
    "java": subprocess.run(["java", "-version"], capture_output=True, text=True).stderr.splitlines()[0],
    "maven": subprocess.run(["mvn", "-v"], capture_output=True, text=True).stdout.splitlines()[0],
    "os": "macOS " + subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True).stdout.strip(),
    "hardware": "Apple M4 Max, 16 CPUs, 128 GiB", "metal_device": "METAL:metal:0:Apple M4 Max (subgroups 32, FUSED_FMA true)",
}
put("identities/environment.json", json.dumps(environment, indent=1) + "\n")

# Tools used (workspace scripts and the external consumer); BurrToken's fixture script is referenced, not copied.
for name in ("guarded.py", "run-suite.sh", "run-conformance.sh", "run-adapter.sh", "run-pytools.sh", "run-checkpoint.sh",
             "route.py", "route-baseline.sh", "route-branch.sh", "route-extra.sh", "route_compare.py", "rollback-check.sh",
             "clean-final.sh", "deptrees.sh", "reconcile.py", "surefire_summary.py", "hf_oracle.py", "settings.xml", "package.py"):
    copy_text(W / "tools" / name, f"tools/{name}")
copy_text(W / "tools/burr-fixture/DefinitionId.java", "tools/burr-fixture/DefinitionId.java")
put("tools/burr-fixture/README.md", "smollm_fixture.py is BurrToken's own script at 5f89191 "
    "(qualification fixture for SmolLM2); it converted the pinned tokenizer.json to a GGUF vocabulary, which "
    "DefinitionId.java loaded with BurrToken 2.0.0 to obtain the definition ID independently.\n")
for path in sorted((W / "tools/consumer").rglob("*")):
    if path.is_file():
        copy_text(path, "tools/consumer/" + path.relative_to(W / "tools/consumer").as_posix())

# Addendum: BurrToken as NNJava's only BPE encoder, two commits stacked on the candidate.
X = "addendum-sole-encoder"
out = STAGE / X / "patches"
out.mkdir(parents=True)
git("format-patch", "--quiet", "--no-signature", "-o", str(out), f"{CANDIDATE_HEAD}..{SOLE}")
for patch in out.iterdir():
    patch.write_text(sanitize(patch.read_text()))
(STAGE / X / "bundle").mkdir()
git("bundle", "create", str(STAGE / X / "bundle/nnjava-burrtoken-sole-encoder.bundle"), f"{CANDIDATE_HEAD}..{SOLE}")
copy_text(W / "package-src" / ADDENDUM, f"{X}/{ADDENDUM}")
for profile in ("scalar", "simd"):
    copy_text(E / f"F-frozen-{profile}.summary.txt", f"{X}/receipts/parity/frozen-encoder-{profile}.txt")
    for path in sorted((E / f"receipts-F-{profile}").glob("*.json")):
        copy_text(path, f"{X}/receipts/parity/{profile}/{path.name}")
put(f"{X}/receipts/parity/frozen-fixture-identity.json", json.dumps({
    "fixture": "receipts/parity/smollm2-oracle-exchange-scalar.jsonl (in this package, from the candidate qualification)",
    "sha256": sha(R / "smollm2-oracle-exchange-scalar.jsonl"),
    "pinned_in": "FrozenEncoderParityTest.FROZEN_SHA256"}, indent=1) + "\n")
put(f"{X}/receipts/parity/exchange-comparison.json", (E / "F-exchange-comparison.json").read_text())
for run in ("scalar", "simd-gpu", "metal"):
    copy_text(E / f"F-{run}-tests.json", f"{X}/receipts/tests/F-{run}-tests.json")
for run in ("scalar", "simd"):
    copy_text(E / f"F-adapter-{run}-tests.json", f"{X}/receipts/tests/F-provider-{run}-tests.json")
copy_text(E / "F-reconcile.json", f"{X}/receipts/tests/F-reconcile-with-A.json")
put(f"{X}/receipts/tests/F-tooling-tests.txt", "".join((E / "F-pytools.log").read_text().splitlines(True)[-3:]))
put(f"{X}/receipts/metal/conformance-summary.txt", conformance_summary("F"))
copy_text(E / "F-exact-tier-dumps.json", f"{X}/receipts/metal/exact-tier-logit-dumps.json")
copy_text(E / "F-guard-ledger.txt", f"{X}/receipts/hardware/guard-ledger.txt")
copy_text(E / "route" / "compare-F.json", f"{X}/receipts/route/compare-F.json")
copy_text(E / "F-route-steps.txt", f"{X}/receipts/route/route-steps.txt")
copy_text(E / "route" / "E-legacy" / "survey" / "survey.log", f"{X}/receipts/route/defect-E-default-route-survey.log")
FS = E / "final-sole"
for name in ("steps.txt", "commit.txt", "consumer-module-path.log", "consumer-class-path.log", "module-consumers.log",
             "consumer-runtime.txt", "check-adapter-routing.log", "check-gpu-ownership.log"):
    copy_text(FS / name, f"{X}/receipts/clean-build/{name}")
copy_text(FS / "scalar-tests.json", f"{X}/receipts/clean-build/scalar-tests.json")
copy_text(FS / "simd-tests.json", f"{X}/receipts/clean-build/simd-tests.json")
put(f"{X}/identities.json", json.dumps({
    "candidate": CANDIDATE_HEAD, "sole_encoder_branch": SOLE, "head": git("rev-parse", SOLE).strip(),
    "commits": git("log", "--format=%H %s", f"{CANDIDATE_HEAD}..{SOLE}").splitlines(),
    "bundle_prerequisite": CANDIDATE_HEAD + " (the candidate bundle in bundle/ provides it)"}, indent=1) + "\n")

# Narrative files.
for name in ("README.md", "commands.md", "hardware-status.md", "outstanding.md"):
    copy_text(W / "package-src" / name, name)

# Privacy scan before checksums.
problems = []
for path in STAGE.rglob("*"):
    if path.is_file() and path.suffix != ".bundle":
        text = path.read_bytes().decode("utf-8", errors="replace")
        for needle in (str(Path.home().parent) + "/", Path.home().name, "@" + "gmail", "/var" + "/folders/"):
            if needle in text:
                problems.append(f"{path.relative_to(STAGE)}: {needle}")
if problems:
    raise SystemExit("Private data found:\n" + "\n".join(problems))

entries = sorted(p for p in STAGE.rglob("*") if p.is_file())
(STAGE / "SHA256SUMS").write_text("".join(f"{sha(p)}  {p.relative_to(STAGE).as_posix()}\n" for p in entries))

REVIEW.mkdir(parents=True, exist_ok=True)
archive = REVIEW / f"{NAME}.zip"
if archive.exists():
    archive.unlink()
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for path in sorted(p for p in STAGE.rglob("*") if p.is_file()):
        info = zipfile.ZipInfo(f"{NAME}/{path.relative_to(STAGE).as_posix()}", date_time=(2026, 12, 23, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        z.writestr(info, path.read_bytes())
(REVIEW / f"{NAME}.zip.sha256").write_text(f"{sha(archive)}  {archive.name}\n")
shutil.copyfile(STAGE / "NNJava-BurrToken-Runtime-Report.md", REVIEW / "NNJava-BurrToken-Runtime-Report.md")
shutil.copyfile(STAGE / "addendum-sole-encoder" / ADDENDUM, REVIEW / ADDENDUM)
print(json.dumps({"files": len(entries) + 1, "zip": str(archive).replace(HOME, "~"), "zip_sha256": sha(archive)}, indent=1))
