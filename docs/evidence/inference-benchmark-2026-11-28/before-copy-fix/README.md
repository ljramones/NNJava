# Initial measurements before the layout-copy fix

These three completed timing workers ran on source `f52f93e`: one JVM fork,
one warm-up and three measured requests per prompt size. The checkpoint,
reference, 4 GiB heap, 519-token capacity and eight-token generation budget match
the later comparison. Each worker passed every reference-logit, token and reset
check. `provenance.json` records the benchmark JAR hash.

The six-variant run was stopped before completing its matrix or diagnostics after
identifying scalar-broadcast expansion in GPU layout packing. For this model's
30 layers and nine query heads, a 512-token attention-mask scalar broadcast alone
could encode `30 * 9 * 512 * 512 = 70,778,880` four-byte copies per prefill.

The later implementation packs rank-four-or-lower views into contiguous outputs
with an exact integer-word identity kernel. Floating-point mathematics and
acceptance gates retain their original contracts. The completed post-fix matrix
has two JVM forks. Use these initial observations as a labelled local comparison,
not as a completed multi-fork baseline.
