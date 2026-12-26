# Step 26 repair-policy re-entry check

This section uses the Step 25 training split and a new, entirely development-only calibration. The four model configurations are the Step 25 recurrent-matrix quantization at two, four and eight passes and its four-pass BF16 diagnostic. All use the same decoder and rubric as Step 25.

Run `fixture.py` to recreate the 192-row calibration and protocol. The 24 problems have two held and two support pairs each. The two folds are disjoint by family. `prior.py` reconstructs the Step 25 development metrics and selects a text-only parsing audit. The blind judgments are in `blind-review.json`. They never change a primary score.

The equal-budget original and reweighted Step 25 heads were already evaluated in Step 25. Its archived controls record the exact byte hashes of the fitted coefficients. `score.py freeze` rehydrates those historical coefficients using only the old inputs and verifies the saved hashes. `fixed-controls.json` contains both verified vectors. During Step 26 scoring, `score.py score` only reads the coefficients and checks those hashes. The calibration does not update either head. The MPS runner `measure.py` reuses the cached LoopFormer setup and writes four action ledgers. Its predictions are committed independently of which policy would use them.
