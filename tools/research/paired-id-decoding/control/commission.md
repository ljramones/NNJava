# NNJava Step 33 — Can amplifying the ID difference change the complete answer?

Run one read-only diagnostic on Larry’s M4 Max from NNJava `research/step32-record-id-trace` at `6cd54fd5`. Use the pinned Bell inputs, the final B/A whole-object preference head, the final B/A KL head, and the untouched parent. The question is whether the measured ID difference can drive two correct assignments in free generation. Use gain five as specified below. Keep the parent, all weights, and the previous reserved panels frozen.

## Exact intervention

For each target ID, begin with an empty answer and fresh KV sessions for both IDs. For a given wording and answer prefix, obtain the ordinary full-vocabulary logits from A and B using the same head. The prompts differ only in the record ID. If A is the target, decode the argmax of `3*z_A - 2*z_B`. If B is the target, decode the argmax of `3*z_B - 2*z_A`. These formulas preserve the pair mean at any shared prefix and multiply the difference by five.

Feed the target’s chosen token back into both of its contexts, including the comparison context. Generate B’s answer in its own pair of contexts. Once target A and target B choose different tokens, each still needs the other ID evaluated on *its own target prefix*. Comparing logits from two different answer histories would test a different intervention. Apply the rule from token one through natural termination or the original 32-token cap, across the entire vocabulary. Use native tokenizer, precision, stopping rules, and deterministic tie handling. Keep the source, expected objects, answer labels, and forced opening out of free decoding.

## Checks and controls

* Replay ordinary decoding (gain one) on all six Bell wordings. Verify each head’s emitted tokens and stops against Step 32. With two copies of the same ID, gain five should also reproduce ordinary decoding. Log any numerical tie or divergence and the checkpoint identity.
* Before free generation, measure the forced object fork on the final B/A preference head. The predicted gain-five margins for ` cl` minus ` cr` are +0.0278 on A and −0.7634 on B for teaching, and +0.0490 and −0.4744 for clear 1. Report the actual full-vocabulary winner and runner-up. Reproduce ordinary scores on the individual continuation paths before checking the gain-five token choices for the rest of each word, the period, and termination.
* Run gain five on the untouched parent and the matched KL head under the same conditions. The Step 32 ledger already predicts that the KL head can split the two object pieces on the teaching wording. Record the contribution of the trained head at the behavioral endpoint.

## Readout and stopping decision

Freeze the two primary wordings, teaching and clear 1, before running. Success means the same final preference head freely gives Ada/clapper for A **and** Ada/cradle for B on each wording. Use the existing strict whole-assignment scorer blind to gain and head. Report all raw answers, wrong workers, repetitions, echoed IDs, and capped outputs. Show both reversed lists, the second clear wording and no-list results separately. Those are robustness checks on the same Bell pair. Record extra forwards and elapsed time for the paired procedure.

If only the forced fork flips, or either primary wording fails on a complete assignment, close this manipulation without another gain sweep or Bell training round. If free generation succeeds on both primary wordings, compare with the controls. A shared success supports the paired decoding effect. An advantage specific to the preference head also supports a contribution from that loss. Either result remains a diagnosis requiring the contrasting ID at inference. A subsequent learning experiment would have to make and test a separate prediction for one-ID inference on independently taught records.

Return the local commit, replay checks, first token where each adjusted output diverged, forced and free results in separate tables, paired answers and a compact review ZIP. Use the usual M4 benchmark lock. No optimizer steps or successor search are part of this commission.
