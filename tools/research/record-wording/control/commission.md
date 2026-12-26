# NNJava Step 30 — Does a clearer question recover the learned assignment?

Run a read-only evaluation on Larry’s M4 Max from `research/step29-record-interference` at `cfd8829`. Use the saved Step 29 adapters and frozen NNJava model. The decision is whether asking unambiguously for one assignment allows a saved adapter to give both IDs their correct answers after a cold restart. This commission covers inference and scoring only. The reserved Step 25, 27 and 28 panels remain sealed.

## Starting evidence

The final joint B/A arm solved three of four document pairs on teaching wording and zero on unseen wording. Across the four schedules, 17 of 32 final unseen answers mentioned both candidate workers and both objects. In 10 of 16 document-by-schedule comparisons, the generated responses to the two IDs were textually identical after replacing any echoed case ID with a common placeholder. These observations overlap. A response can list everyone and still ignore which record was requested.

## Freeze the questions before inference

Use the four Step 29 document pairs and both IDs. Retain the teaching wording and original unseen wording as anchors. Register two clear variants before inspecting new replies:

1. **Minimal change.** Append to the original unseen question: “For this record, give just one assignment. Name the one assigned person and the one item that person takes.” Keep the candidate lists, their order, and all other prompt text intact.
2. **Independent wording.** Write a separate, natural question that asks for exactly one worker and one item for the supplied ID. Preserve the same names, objects, evidence, and response allowance. Do not supply an example answer, the correct worker, a forced opening, or an object hint.

Use identical question text for siblings apart from the existing ID. For the clear variants also run a sensitivity check with the candidate lists reversed for both siblings; keep option order independent of ID and gold answer. Freeze the exact templates, scoring version, and analysis before running. Record separately whether the source teacher can answer both sides of each template correctly.

## Compare frozen contenders

Use the untouched parent and the final pair-specific adapters for all four training schedules. Declare joint B/A the primary comparison because of its teaching-wording result. The other three schedules show how general any recovery is. Verify adapter hashes against Step 29. Replay the two historical anchor wordings first and check the generated token IDs. Use ordinary greedy decoding, empty KV state for every question, the same output cap, tokenizer and precision, and no document for parent or adapted students. Keep the source teacher separate. Use the normal M4 lock. No new optimizer steps or candidate selection are needed.

Blind the scorer to the template and model arm. Retain Step 29’s strict factual rule: both IDs must produce their own unique correct worker/object assignment for a complete pair. Keep ambiguous and capped responses in the denominator. Score factual assertions and raw mentions separately; listing a candidate in passing and asserting a second assignment are different behaviors.

## Readout and decision

For each document report the actual two answers, whole-pair correctness, worker/object errors, multiple asserted assignments, and whether changing just the ID changed the answer after removing any echoed ID. Report which pairs were rescued or lost between templates. Contrast the saved adapter with its parent on the identical question. Treat the four documents as the independent units. Repeated wordings and schedules improve diagnosis but do not enlarge that sample.

* **Both clear wordings recover the same pairs beyond the parent, across candidate orders.** Question interpretation concealed some learned associations. Report the recovered pairs and commission independent confirmation on new documents before considering a successor.
* **Answers become singular but siblings still receive the same object.** The format improved while record binding is still unreliable. Close the prompt-only experiment. The next learning experiment should target the small ID-specific component in the learned output correction and compare it with the present head at equal work.
* **Results depend on one template or candidate order, or the parent recovers the same pairs.** Report the exact dependency. A gain shared with the parent is evidence about the question; an adapter-specific learning claim requires an advantage over that parent.

Return the local commit, frozen templates, checkpoint identities, blind outputs, pair-level transitions and a compact review packet. Summarize what this test establishes about the four documents; transfer to fresh records and improvement across learner generations are separate decisions.
