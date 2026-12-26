#!/usr/bin/env bash
# CI's tooling unit tests on a tree.
W=<workspace>
cd "$W/$1" && python3 -m unittest discover -s tools -p 'test_*.py' 2>&1 | tail -25
