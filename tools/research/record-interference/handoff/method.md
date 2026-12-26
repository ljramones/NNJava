# Design and reproducibility

## Identical state at the observed regression

The original Step 28 adapter serialization saves two trainable factors and an update count. The replay started from the identical seed and reconstructed Adam’s first and second moments by executing the original updates. The training record identifies the source document by the actual prompt and token ledger. The human-readable Step 28 sidecar alone was insufficient to identify sibling A. On the bell pair, A is clapper, B is cradle, and both require Ada.

For each fork the full optimizer state was cloned before taking a new gradient step. Teacher and student frozen features were cached by the actual prefix. The replay checked the base logits, full teacher logits, updated student logits and emitted tokens against the archived A/B run. The new B/A comparison shares the initialization and has its own student trajectories. Caching a frozen prefix saves physical forwards. Every fit still recomputed the adapter output and its gradient at the parameters current for that optimizer step.

## Equal-work grouping

The frozen base model was NNJava’s Llama 3.1 8B Instruct Q4_K_M. The rank-eight output-head adapter has a 4,096-dimensional input and a 128,256-wordpiece vocabulary. Four independent arms started from the same saved parameter bytes for each pair. Seed was 27001, and Adam’s learning rate was 0.02. In A/B alternating training one update saw 12 terms from A and the next saw 12 from B. Joint training saw six terms from each record on both updates. B/A reversed the order. The 24 positions in each two-update block covered the same multiset of side, teacher prefix and target distribution in all four fixed arms. A fixed teacher trajectory includes its end-of-generation token. Its prefix positions cycle across blocks. The logged full-vocabulary KL, its accumulated gradient and each step used the current student parameters.

Every schedule saw 576 loss terms per sibling. Train, midpoint and final checkpoints used 0, 48 and 96 updates. The discovery pair was retained for reproduction. Four fresh document pairs were independently trained from scratch. Each pair shared a worker and differed in its object; only the opaque record ID distinguished sibling prompts. The new fixtures counterbalanced the assignment of object, order and ID. For each pair, a separate evaluation JVM loaded the saved checkpoints and opened an empty KV cache for every response. The model generated from its own first token on the teaching wording, unseen wording and six unrelated questions. It had the ID and a question naming possible workers and objects. The source document was absent.

The scorer extracted fields from generated text without the arm name or the gold answer, then joined the fixed labels by ID. The primary success criterion required both complete assignments on the held-out wording after restart. A/B and B/A are repeated measurements of the same document. Source-teacher text, raw generated text, first incorrect fields, termination, retention, checkpoint SHA-256 values, and actual term and model-forward counts are included. The experiment kept the Step 25, 27 and 28 reserved panels sealed.

## Scope

This is a diagnosis of two-record binding with a small adapter attached to the final model representation. The four development documents measure transfer between the particular teaching and test wordings supplied. Six unrelated prompts give limited coverage of interference elsewhere. Measurements of the two subword margins use a forced common answer opening and score a different capability from generating the whole answer unaided. Resetting Adam for a diagnostic update changes both the stored history and the effective step magnitude.
