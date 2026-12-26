#!/bin/sh
set -eu
cd "$(dirname "$0")"
for program in capture tokenize; do
    clang++ -std=c++17 -O2 -Wall -Wextra -Werror -I/opt/homebrew/include -L/opt/homebrew/lib \
        -Wl,-rpath,/opt/homebrew/lib "$program.cpp" -lllama -lggml -lggml-base -o "$program"
done
