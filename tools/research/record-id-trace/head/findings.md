# Bell output-head findings

The normalized fork input, both candidate continuations and the nine serialized heads reproduced the 648 Step 31 per-piece log probabilities exactly. They also reproduced the 216 whole-string log probabilities exactly. Computing the first-piece logit gap from the original two output rows, all 4,096 input values and the eight projected values reproduced the native applied-head result within 0.00000258 logit units across 108 cases.

On teaching wording, the final B/A preference adapter retains a directional signal. The native 4,096-value ID difference is 1.5% of the norm of the mean input. After projection the eight-value ID difference is 9.1% of the norm of the mean projection. A's eight-dimensional row space contains 2.96% of the normalized input difference's squared magnitude. The output row difference aligns with the projected ID difference at cosine 0.946. The native first-piece clapper-minus-cradle contrast separates the IDs by −0.029 in the frozen vocabulary head, +0.187 in the adapter and +0.158 overall. The common contrast is −0.815 in the frozen head, +0.447 in the adapter and −0.368 overall. Clapper's first piece is still 0.289 logit units below the top token on the clapper record.

At B/A update 48, the teaching whole-string clapper-minus-cradle ID contrast was +0.105 and its common component was −0.012. At update 96 the corresponding quantities were +0.301 and −0.328. The common bias toward cradle grew enough to put cradle first on both records. The first-piece contrast between IDs grew from +0.001 to +0.158. None of the 97 fixed steps favored the correct first piece for both IDs in *both* training orders. No checkpoint was selected from that scan.

| Wording, B/A update 96 | Frozen first-piece A−B | Adapter first-piece A−B | Total first-piece A−B | Common first-piece contrast | Common complete-object contrast |
|---|---:|---:|---:|---:|---:|
| Teaching | −0.029 | +0.187 | +0.158 | −0.368 | −0.328 |
| Clear 1 | +0.016 | +0.088 | +0.105 | −0.213 | −0.401 |
| Clear 1, reversed | −0.018 | +0.076 | +0.058 | −0.648 | −0.793 |
| Clear 2 | −0.037 | +0.046 | +0.009 | −0.112 | −0.758 |
| Clear 2, reversed | −0.039 | +0.067 | +0.029 | +0.429 | +0.130 |
| No list | +0.275 | +0.166 | +0.441 | +3.354 | +3.283 |

Only teaching and Clear 1 naturally produced the supplied opening on both IDs for this head. On those wordings alone, the intervals for an ID-independent correction to clapper-minus-cradle are disjoint. Teaching would require +0.289 to +0.447, whereas Clear 1 would require +0.160 to +0.265. On the no-list forced opening, “ bell” won the full vocabulary for both. The first correct pieces ranked 39th for clapper and 905th for cradle. Relative preference over two objects cannot explain that third option or the free answers’ earlier deviations.

Two neutral IDs matched each trained ID's token span. The B/A96 adapter contrast between the trained IDs exceeded every one of the four corresponding neutral cross-length differences on each of the six wordings. The teaching contrast was +0.187 against −0.054 to +0.100 among neutral IDs. On the no-list wording the values were +0.166 versus −0.367 to −0.159. The pattern favors some specificity to the trained IDs beyond the sampled ordinary ID substitutions. The same four neutral IDs were reused across wordings. Only the adapter's two-row contribution was measured in this neutral comparison.
