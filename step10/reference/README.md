# Llama 3.1 teacher-forced reference

The fixture is for the Step 6 Llama 3.1 8B Instruct Q4_K_M GGUF. Frozen input includes the checkpoint BOS and 4,223 following token IDs from the project documentation. The checkpoint digest, llama.cpp revision, input derivation and compiled library identities are in [source.json](frozen/source.json).

Build on the M4 Max with the Step 6 Homebrew llama.cpp and ggml installation using `./build.sh`. The tokenizer loads only the vocabulary on the CPU. To regenerate and verify the frozen IDs, set `MODEL` to the local GGUF path and run:

```sh
./tokenize "$MODEL" frozen/prompt.txt regenerated-tokens.csv
cmp regenerated-tokens.csv frozen/tokens.csv
```

For a reference capture, call `./capture capture "$MODEL" frozen/tokens.csv "$OUT"` through the DynamisGPU `scripts/with-benchmark-lock.py` wrapper with an existing output directory. Save combined stdout and stderr. A Python controller passing the lock through a child process must inherit the file descriptor in `DYNAMISGPU_BENCHMARK_LOCK_FD` via `pass_fds`. The reference requires Metal on the M4 Max and FP16 K/V. It evaluates 4,096 ordered IDs in eight batches of 512 and consumes the next 128 IDs in single-token decoding steps. Each logit predicts the next token after consuming the zero-based position indicated in its filename. All nine files are contiguous little-endian IEEE binary32 with 128,256 unmodified vocabulary logits. Capture runs can retrieve additional positions within a 512-token batch. The timing protocol requests the final row of each such batch.

```sh
python3 verify_reference.py "$OUT" frozen/tokens.csv --source frozen/source.json --log "$OUT/capture.log"
```

For paired timing after numerical qualification, use `./capture bench "$MODEL" frozen/tokens.csv "$OUT"` under the same lock. The process loads once, prints `ready` and waits for newline-delimited `first`, `warm`, `bench` or `quit`. `first` clears KV, synchronizes, then reports `result first ns` for the first-token call, including the full host logit return. Capture the first call before warm-up to report cold graph use separately from weight loading. Warm and bench execute the same operations. Each trial clears KV, synchronizes, times an empty-context 512-token prefill, returns one complete logit row into a reusable host buffer, clears KV, rebuilds the fixed 4,096-token prefix outside the timer, and times 128 advancing single-token decodes including a full host logit return every step. Each response has the form `result bench pp512_ns decode128_ns [128 individual step durations in ns]`. Clear, model load, warm-up, full-output validation, tokenization and the separate reference capture are outside the timers. There is no sampling. Standard output carries the controller protocol and standard error carries llama.cpp diagnostics.
