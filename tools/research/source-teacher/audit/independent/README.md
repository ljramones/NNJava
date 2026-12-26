# Independent Step 26 checks

The verifier recomputes every emitted-prefix hash with big-endian int32 token IDs, including the empty prefix. For each evaluated input prompt and previously emitted answer suffix, the full-vocabulary SHA-256 and greedy top token must agree across all arms that reach that state. The check uses exact token histories, allowing comparisons across different rollouts without treating distinct histories as matched.

The checker reconstructs each decision from the frozen JSD threshold, its position, or the random seed, and verifies the selected top token, probability, EOG handling, both sessions' decode-call counts, per-position time sums and process peak memory. It independently reruns development calibration from the original ledgers. The raw development capture supplies a 128,256-component distribution pair for recomputing softmax and Jensen–Shannon divergence in nats.

Reproduce the finished all-phase report after extracting the complete review tree.

```sh
python3 -B audit/independent/verify_run.py . --phases smoke dev keydev devswitch devrandom fresh keyfresh --out /tmp/step26-independent-check.json
python3 -B audit/independent/freeze_pieces.py . --phases smoke dev keydev devswitch devrandom fresh keyfresh --map audit/independent/final-pieces.json --out /tmp/step26-text-check.json
```

The second command decodes each chat prompt and each generated string from token IDs using the checkpoint's small captured vocabulary subset. Supplying `--gguf` with the original GGUF path and a separate `--map` destination independently rebuilds this subset by reading tokenizer metadata with the Python standard library. Keep the full raw development vector pair in the review tree when rechecking its JSD. The final text and rollout audits are final-text.json and final.json.
