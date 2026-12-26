# Bell-foundry replay

The replay starts from the original opaque-ID jobs. It runs both 96-update orders on NNJava’s pinned Llama 3.1 8B checkpoint with a freshly initialized rank-eight adapter. The source distribution follows each student rollout on the same token history. A frozen-model cache keyed by record ID, source/student prompt and complete generated prefix avoids repeated prefill and decode. Java applies the current adapter after retrieving the frozen logits and normalized hidden state.

The job inherits the campaign’s GPU lock. It runs all accelerator work in one JVM. To reproduce the hardware phase in a fresh copy of this folder with an empty `results/` directory, restore the JDK, GGUF and jars listed in `pinned-runtime.json`, run `python3 -B prepare.py`, then pass `python3 -B /absolute/path/to/replay/run.py` to the regular `with-benchmark-lock.py --` launcher. The original Step 28 hardware output directory is optional. The runner validates the bundled reference against `reference-sha256.json` before the new run.

For offline review, run these commands from this folder.

```shell
python3 -B verify.py .
python3 -B summarize.py
```

The compact review preserves the per-state forced logits, exact object probabilities, raw-logit digests, token ledger, cold reference hashes, process usage and source. The large adapter snapshots and eight midpoint logit arrays remain available with the local full capture. When present, the offline verifier additionally checks the adapter bytes and recomputes both candidate logits, greedy token, every candidate above both, and the first-token normalizer directly from each binary array.

The Adam counterfactual applies the original gradient to the original pre-update factors with both moments and optimizer age reset. A case enters this counterfactual only when both records lose on at least one declared diagnostic. In both orders all such cases entered on whole-object probability.

The raw `higher_ids` lists in `margins.tsv` are sorted by decreasing logit. A blank list means that no third vocabulary item outranked both first-piece candidates. `competitors.tsv` gives the tokenizer's UTF-8 pieces in Base64, preserving spaces and punctuation. The two answer objects use `[1206,3183]` for “ clapper” and `[1589,72455]` for “ cradle”. The supplied opening “Ada takes the” uses `[96447,5097,279]`. This probe conditions on that worker and never contributes credit to the generated-answer scorer.
