#!/usr/bin/env python3
"""Preserve verified baseline jars/classes before installing a training optimization."""
import argparse
from pathlib import Path
from qualify_pretrained_finetuning import snapshot_baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    snapshot_baseline(args.summary.resolve(), args.output.resolve())
    print("Preserved verified baseline artifacts in", args.output)


if __name__ == "__main__":
    main()
