#!/bin/sh
set -eu
cd "$(dirname "$0")"
outdir=${1:?output directory required}
mkdir -p "$outdir"
sed 's/constexpr int prompt_size = 4096, decode_steps = 128/constexpr int prompt_size = 512, decode_steps = 64/' ../../step10/reference/tokenize.cpp > "$outdir/tokenize.cpp"
for program in tokenize native; do
    src="$program.cpp"
    if [ "$program" = tokenize ]; then src="$outdir/tokenize.cpp"; fi
    clang++ -std=c++17 -O2 -Wall -Wextra -Werror -I/opt/homebrew/include -L/opt/homebrew/lib -Wl,-rpath,/opt/homebrew/lib "$src" -lllama -lggml -lggml-base -o "$outdir/$program"
done
