# Llama 3.1 8B checkpoint experiment

The executable in this directory runs one Llama 3.1 8B GGUF model with distinct weights for all 32 layers, an advancing FP16 KV cache and a full FP32 vocabulary output. It uses NNJava's checkpoint-specific Metal inference session, `org.dynamisengine.nn.step10.LlamaMetal`. The ordinary route calls the public DynamisGPU primitives on the packed weights. The CPU tensor framework and its generic backend interface are separate from this experiment.

[Measurements and decisions](report.md) · [Frozen accuracy gates](logits-gate.md) · [llama.cpp build and tokenizer](reference/README.md)

## Reproduce on the measurement machine

Use JDK 25, Python 3, Xcode command-line tools, the pinned Homebrew llama.cpp build and the checkpoint named in the report. The benchmark expects a 40-core M4 Max. The original 4.92 GB checkpoint is required separately and is identified by SHA-256. Install the Vectrix Maven artifacts required by DynamisGPU. Build DynamisGPU at `f379e1e` including the native Metal bridge; its five conformance profiles are recorded with the DynamisGPU Step 10 review.

From the NNJava repository root, set `GPU` to that DynamisGPU checkout, `MODEL` to the actual GGUF, and `RUN` to a new result directory.

```sh
(cd step10/reference && ./build.sh)
python3 -B step10/java_build.py "$GPU" "$RUN/classes"
(cd step10 && python3 -B -m unittest test_score.py test_times.py)
/usr/bin/caffeinate -i python3 -B step10/queue.py "$GPU" \
  --ref "$PWD/step10/reference/capture" --model "$MODEL" \
  --tokens "$PWD/step10/reference/frozen/tokens.csv" --out "$RUN"
```

`queue.py` waits for the same advisory lock used by DynamisGPU's device jobs. Each attempt has its own directory. The controller runs both teacher-forced captures before starting any throughput comparison. Both engines must emit their consumed IDs. A failed gate terminates the attempt. The checked-in scorer can be rerun against the two sets of binary32 output files without GPU access.

## Session API and limits

Open `Gguf` on the checkpoint file and construct a `LlamaMetal` session with an open native Metal `GpuDevice` and context capacity. A sequence returned by `sequence()` owns its KV history. `append` checks the starting position against the occupied sequence, accepts up to 512 new token IDs and returns full-vocabulary FP32 bytes for the requested positions. Use one owner per session and await each call before advancing. Close the model, device and file on both success and failure. The DynamisGPU Step 9 report covers the separate replay experiments.

The loader accepts the GGUF v3 tensor representations needed for this model. It preserves packed GGML integer codes and scale values through `GgufBlocks.fromGgml`. Input embedding rows are decoded on the host and rounded to FP16. Final logits use FP32. CPU row tests compare exact dequantized bytes for checkpoint embedding and output rows against the native GGML oracle.

The measured tasks stop after returning a complete logit row. They use a frozen sequence of token IDs; tokenization, chat templating and sampling would be additional application stages. The results cover one checkpoint, one document-derived sequence, and the stated hardware and power conditions.

## Reproduce the qualified prompt route

The Java process starts on the packed route. The opt-in sets `-Dnnjava.step10.allowFp16Reconstruction=true`; the resident server's `direct` command then selects FP16 reconstruction for eligible 512-row layer products. `exact` restores the ordinary path. See [numerical contract and controls](prefill-reconstruction.md).

After a successful ordinary run with its profile, pass its attempt directory to `trial.py`. Both candidate logit comparisons must pass before timing. The `duel.py` run requires four same-session prefill wins and at least a 1.1× aggregate win before it compares the opt-in with llama.cpp. For example, from the NNJava repository root:

```sh
CODE="$PWD"
IDS="$CODE/step10/reference/frozen/tokens.csv"
STOCK="$RUN/attempt-1"
python3 "$GPU/scripts/with-benchmark-lock.py" -- python3 -B step10/trial.py \
  --code "$CODE" --gpu "$GPU" --model "$MODEL" --tokens "$IDS" --stock "$STOCK" --out "$RUN"
python3 -B step10/candidate_results.py "$RUN/candidate-1" "$RUN/candidate-1"
python3 "$GPU/scripts/with-benchmark-lock.py" -- python3 -B step10/duel.py \
  --code "$CODE" --gpu "$GPU" --model "$MODEL" --tokens "$IDS" --stock "$STOCK" \
  --candidate "$RUN/candidate-1" --ref "$CODE/step10/reference/capture" --out "$RUN/optimized-duel-1"
```

## Verify the review archive

```sh
python3 -B step10/verify_archive.py
```

This rebuilds the logit comparisons and timing summaries from the archived evidence and verifies their hashes. The review ZIP includes the contents and code of both local branches.
