"""Select benchmark runs that need the shared DynamisGPU host lock; keep evidence free of local home paths."""
import atexit
from contextlib import contextmanager
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

# The DynamisGPU release NNJava builds against, read from the root pom so a repin edits one place.
DYNAMISGPU_VERSION = ET.parse(Path(__file__).resolve().parents[1] / "pom.xml").findtext(".//{*}properties/{*}dynamisgpu.version")


@contextmanager
def lock_for_variants(variants):
    if sys.platform != "darwin" or not any(v.startswith("metal-") for v in variants):
        yield None
        return
    default = Path(__file__).resolve().parents[1] / ".ci/gpu-build-tools/scripts"
    source = Path(os.environ.get("DYNAMISGPU_TOOLS", default)) / "benchmark_lock.py"
    if not source.is_file():
        raise FileNotFoundError(f"{source} is missing. Set DYNAMISGPU_TOOLS to the DynamisGPU scripts directory.")
    spec = spec_from_file_location("dynamisgpu_benchmark_lock", source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    with module.benchmark_lock() as fd:
        yield fd


def portable_evidence(directory, home=None):
    """Write the user's home directory as ~ in every UTF-8 text file under directory.

    Evidence directories are committed and published, so recorded classpaths, commands and logs must not carry the
    local home path (.github/scripts/check-no-home-paths.sh fails CI on one). Only the path prefix changes; binary
    files and files that are not UTF-8 are left alone. Returns the number of files rewritten."""
    home = str(home or Path.home())
    if not home or home == "/":
        return 0
    prefix = re.compile(re.escape(home) + r"(?=[/\\\"'\s`)]|$)", re.M)
    changed = 0
    for path in Path(directory).rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        portable = prefix.sub("~", text)
        if portable != text:
            path.write_text(portable, encoding="utf-8")
            changed += 1
    return changed


def portable_evidence_on_exit(directory):
    """Normalize directory with portable_evidence when the process exits, after every writer (including Java workers)."""
    atexit.register(portable_evidence, Path(directory))
