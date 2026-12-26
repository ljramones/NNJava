# NNJava Step 35 review

Open `handoff/report.md` in the ZIP. It includes exact-ID routing and full-answer factual performance as separate outcomes, with links to the per-record ledgers. `control/protocol.md` contains the preregistered decisions, and `control/freeze.json` identifies the fixtures, native binaries and scoring code sealed before generation.

The experiment adds a small research application in `app`. Its public request supplies one ID and one question. The application looks up the revision and source on disk, constructs the reader prompt, and calls NNJava's packaged Metal model. The model, store and timings ran on the original M4 Max. The returned tokens and stops, original prompts, per-call timings, independent direct sources and updated store files are included. Direct control manifests and scoring keys have separate roles. The compact ZIP includes all evidence necessary to re-score. The GGUF model and runtime JARs are pinned by hash.

To reproduce the decision locally without model files, extract the ZIP and run Python 3.11 or newer:

```
python3 -B handoff/verify.py /path/to/NNJava-Step35-review.zip
```

For the on-device run, the original paths and build command are in `control/runtime.json` and `native/pins.json`. The application unit test runs via `python3 -B app/test.py` and uses separate JVMs to test update and restart. The native research protocol is in `native/README.md`. The sibling-text request is an excluded diagnostic. The incremental Git bundle applies on top of NNJava `7793913333617a287f1303ae037e04a7e005db08`.
