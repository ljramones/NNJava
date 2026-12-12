#!/bin/sh
# Create (or verify) the pinned CPU reference environment and the pinned SmolLM2 checkpoint in a durable location.
#
#   tools/pretrained/setup_reference_environment.sh [DIRECTORY]
#
# DIRECTORY defaults to $NNJAVA_REFERENCE_HOME, else ~/.cache/expresso-bench/nnjava-reference. Temporary directories
# are refused: the environment and the weights are pinned inputs of committed fixtures. The result:
#   DIRECTORY/venv            Python 3.12, installed from reference-requirements.lock with --require-hashes
#   DIRECTORY/smollm2-135m    the checkpoint at the revision and SHA-256s in smollm2-135m.json
#   DIRECTORY/environment.json  versions, the lockfile's and manifest's SHA-256, the checkpoint's revision and hashes
# Run it again to verify an existing environment: nothing is reinstalled when the lockfile is unchanged.
# Installing Torch is heavy disk and CPU work: don't run this during a timing campaign.
set -eu
tools=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
home=${1:-${NNJAVA_REFERENCE_HOME:-$HOME/.cache/expresso-bench/nnjava-reference}}
case "$home" in
  /tmp/*|/private/tmp/*|/var/folders/*|/private/var/folders/*) echo "refusing a temporary directory: $home" >&2; exit 1 ;;
esac
if [ -n "${TMPDIR:-}" ]; then
  case "$home" in "${TMPDIR%/}"/*) echo "refusing a temporary directory: $home" >&2; exit 1 ;; esac
fi
lock="$tools/reference-requirements.lock"
python=${PYTHON312:-python3.12}
mkdir -p "$home"
lock_sha=$(shasum -a 256 "$lock" | cut -d' ' -f1)
if [ ! -x "$home/venv/bin/python" ] || [ "$(cat "$home/venv/.lock-sha256" 2>/dev/null)" != "$lock_sha" ]; then
  rm -rf "$home/venv"
  "$python" -m venv "$home/venv"
  "$home/venv/bin/python" -m pip install --quiet --disable-pip-version-check --no-deps --require-hashes -r "$lock"
  echo "$lock_sha" > "$home/venv/.lock-sha256"
fi
"$home/venv/bin/python" -m pip check
python3 "$tools/fetch_smollm2.py" "$home/smollm2-135m"
"$home/venv/bin/python" - "$tools" "$home" "$lock_sha" <<'EOF'
import hashlib, json, platform, sys
from pathlib import Path
tools, home, lock_sha = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(tools))
from reference_environment import validate_versions
versions = validate_versions()
manifest_path = tools / "smollm2-135m.json"
manifest = json.loads(manifest_path.read_text())
document = {
    "python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
    "requirements": versions, "lock_sha256": lock_sha,
    "checkpoint": {"model": manifest["model"], "revision": manifest["revision"], "files": manifest["files"],
                   "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest()},
}
(home / "environment.json").write_text(json.dumps(document, indent=2) + "\n")
print(f"Reference environment ready: {home} (Python {document['python']}, " +
      ", ".join(f"{k} {v}" for k, v in versions.items()) + f"; {manifest['model']}@{manifest['revision'][:12]})")
EOF
