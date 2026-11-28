#!/usr/bin/env python3
"""Verify a release bundle, then install its POMs/JARs/sources/Javadocs into a local Maven repository."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
sys.dont_write_bytecode = True
from release_support import install_commands, verify_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--repository", type=Path)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    info = verify_bundle(args.bundle)
    commands = install_commands(args.bundle, info, args.repository, args.settings)
    if args.dry_run:
        print(json.dumps(commands, indent=2)); return
    for command in commands:
        subprocess.run(command, cwd=args.bundle, check=True)
    print(f"Installed {len(info['artifacts'])} NNJava {info['version']} artifacts; no remote deployment performed")


if __name__ == "__main__":
    main()
