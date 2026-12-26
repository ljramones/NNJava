# Independent 512-token prefill qualification on the M4 Max

Keep 512-row FP16 weight reconstruction opt-in. The three new English documents came from Moby-Dick, the Apache License and the SQLite C API reference. They are independent of the original Step 10 documentation prompt. The native reference and both NNJava routes used the same checkpoint, tokenizer inputs and FP16 KV.

The reference screened 1,728 token positions before either NNJava arm ran. Each prompt used 512 prefill tokens and 64 advancing inputs after that prefix. We retained 45 full-vocabulary positions overall, including four minimum-margin prefix and four minimum-margin continuation positions for each text. Native FP32 vectors were retained at these positions. The full-input token ledgers matched across all three runs. [Selection](reference-selection.json) · [Paired metrics](scores/metrics.csv)

| Comparison | Gate passes | Same top token | Same top-ten set | Worst KL (nats) | Worst RMS | Worst absolute error |
|---|---:|---:|---:|---:|---:|---:|
| llama-packed | 43 / 45 | 37 | 37 | 0.0217412 | 0.07481 | 0.56330 |
| llama-direct | 43 / 45 | 38 | 38 | 0.0229613 | 0.07579 | 0.56787 |
| packed-direct | 45 / 45 | 44 | 44 | 0.0002209 | 0.00966 | 0.08544 |

| Prompt / phase | Total retained | All three agree | Packed and direct share a reference disagreement | New top-token changes vs native | Restored native top token | Other disagreement |
|---|---:|---:|---:|---:|---:|---:|
| narrative / prefix | 8 | 6 | 2 | 0 | 0 | 0 |
| narrative / decode | 7 | 7 | 0 | 0 | 0 | 0 |
| legal / prefix | 8 | 6 | 2 | 0 | 0 | 0 |
| legal / decode | 7 | 7 | 0 | 0 | 0 | 0 |
| technical / prefix | 8 | 5 | 2 | 0 | 1 | 0 |
| technical / decode | 7 | 6 | 1 | 0 | 0 | 0 |

The top-token comparison is especially sensitive on the deliberately selected close decisions. The number of flips in this sample cannot be interpreted as a natural text error rate. All 21 fixed anchor positions passed the frozen numerical gate on both routes. Both routes passed at 22 of the 24 smallest-margin selections. The maximum packed/direct KL across all 45 positions was 0.000221 nats. [Position-level attribution](scores/top1-attribution.csv)

The predeclared numerical gate failed at two prefix positions for both packed and direct NNJava against llama.cpp. Both models also reversed the two leading tokens at each of those positions. Legal position 388 produced KL 0.02174 and 0.02296 nats, respectively. Technical position 102 produced KL 0.01120 and 0.01234. The cap was 0.01. For the native top token at legal position 388, probability moved from 53.2% in llama.cpp to 43.7% packed and 43.3% reconstructed. [Leading probabilities](scores/failure-probabilities.csv) Every selected post-prefix decode output passed. The controller preserved the results and stopped before timing independent prompts. Step 10’s timing remains specific to its original prompt.

The local NeuralNetworks branch `perf/step12-prefill-qualification` records the native reference at `10cf925` and the NNJava comparison at `6325ed6`. Source, prompt definitions and the pinned numerical scorer are included there. The full local FP32 vectors permit independent rescoring.

The failure note documents both execution graphs and a two-row head-input comparison that would localize the observed logit-gap differences if the sparse native controls confirm them. [Diagnostic design](next-diagnostic.md)

## Prefix output-selection control

The native reference repeated all 24 selected prefix positions at the same 512 input IDs, first returning just the eight selected rows per document, then returning each row on its own. Every native top token remained the same. Across all-output versus sparse or single return, the largest full-vocabulary KL was 0.0000451 nats. Packed and reconstructed NNJava again missed the 0.01-nat cap at exactly the same two positions under both controls. Changing the native output-selection policy does not explain the shared failures. [Control summary](sparse/summary.json) · [Every comparison](sparse/comparisons.csv)

## Where the two token decisions diverge

We captured the normalized 4,096-element vocabulary input at the two failing positions, and decoded both candidate Q6_K vocabulary weight rows in each implementation. The four weight rows matched bit for bit. For both prompts and engines, all 128,256 ordinary logits, observed logits and previous control logits also matched bit for bit within each engine. A common double-precision dot product isolates the change already present in the input from the remaining difference between the two vocabulary products. The native values here come from its single-output control.

| Prompt / position | Native top-two gap | Packed top-two gap | Gap change from the input | Gap change from the head multiply |
|---|---:|---:|---:|---:|
| Apache License / 388 | +0.304054 | −0.126060 | −0.430114 | −0.00000122 |
| SQLite / 102 | +0.003571 | −0.305866 | −0.309437 | −0.00000018 |

Rounding the *native* normalized vector once to FP16 moved its canonical gap by +0.000525 and −0.001151. Both native top-two orderings survived this rounding. The normalized head inputs already account for the two reversals. Earlier residuals, normalizations and attention feed this point. Layer-level diagnosis remains open. [Canonical gaps and control hashes](head/decomposition.json)

## Full-vocabulary check on the two failed positions

The terminal diagnostic read the checkpoint’s complete Q6_K vocabulary head. Each frozen native and packed NNJava activation vector went through the same CPU multiply, with accurately represented FP32 operands, ordered FP64 accumulation and one FP32 rounding per logit. All 128,256 logits from each input enter the comparison. The CPU scores recovered the independently summed two-row checks within the single-output rounding tolerance.

| Prompt | GPU KL between engines | KL using the same CPU head | Native GPU → CPU maximum absolute error | NNJava GPU → CPU maximum absolute error |
|---|---:|---:|---:|---:|
| legal | 0.02163826 | 0.02163806 | 0.00000191 | 0.00000191 |
| technical | 0.01105682 | 0.01105682 | 0.00000149 | 0.00000143 |

The full-vocabulary KL exceeded 0.01 at both positions even with a common vocabulary multiply. The two observed numerical gate failures are already explained by differences in the normalized activations that reach the head. A comparison of layer residuals would locate where the difference emerges. The ordinary outputs and frozen thresholds remain the qualification result. [All eight full-vocabulary comparisons](head/full/comparisons.csv)
