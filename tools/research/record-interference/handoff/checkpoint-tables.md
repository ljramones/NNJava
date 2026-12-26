# Cold results and work by training schedule

## Fixed trajectories

Cells give the number of correct complete assignments out of two siblings, from source-free generations on unseen wording. A value of 2 solves the pair. A/B and B/A reuse the same document. The first row is the shared, untouched parent.

| Schedule | Order | Adam steps | bell | p1 | p2 | p3 | p4 | Fresh pairs solved |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| start | common | 0 | 0 | 0 | 0 | 0 | 0 | 0/4 |
| alternating | AB | 48 | 1 | 1 | 0 | 1 | 0 | 0/4 |
| alternating | BA | 48 | 1 | 0 | 0 | 1 | 0 | 0/4 |
| joint | AB | 48 | 1 | 0 | 0 | 1 | 0 | 0/4 |
| joint | BA | 48 | 1 | 0 | 0 | 1 | 0 | 0/4 |
| alternating | AB | 96 | 1 | 1 | 0 | 1 | 1 | 0/4 |
| alternating | BA | 96 | 1 | 0 | 0 | 1 | 0 | 0/4 |
| joint | AB | 96 | 1 | 0 | 0 | 1 | 0 | 0/4 |
| joint | BA | 96 | 1 | 0 | 0 | 1 | 0 | 0/4 |

Final checkpoints on the four new documents. There are eight assignments and 24 retention evaluations per row. Each document reuses the same six unrelated questions.

| Schedule | Order | Teaching pairs | Held-out pairs | Correct worker | Correct object | Whole assignment | Natural stop | Retention |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| start | common | 0/4 | 0/4 | 0/8 | 0/8 | 0/8 | 8/8 | 20/24 |
| alternating | AB | 0/4 | 0/4 | 5/8 | 3/8 | 3/8 | 6/8 | 20/24 |
| alternating | BA | 1/4 | 0/4 | 2/8 | 1/8 | 1/8 | 6/8 | 20/24 |
| joint | AB | 0/4 | 0/4 | 3/8 | 1/8 | 1/8 | 7/8 | 20/24 |
| joint | BA | 3/4 | 0/4 | 3/8 | 1/8 | 1/8 | 8/8 | 20/24 |

Paired document effects (joint minus alternating, averaged over orders) were [0, 0, 0, 0]. The exact two-sided sign-flip p was 1.000 across 16 patterns. The paired-document bootstrap interval was [0.0, 0.0], and leave-one-document-out means ranged from 0.000 to 0.000. An empirical interval can collapse when every observed difference is identical. Four documents limit generalization.

The fixed comparison performed 1,920 Adam steps and 23,040 loss-bearing positions. There were 450 independently generated cold answers including the shared starts. The training JVMs ran for 132.3 s in total and the evaluation JVMs for 337.1 s. Peak process memory footprint was 6.88 GiB.

| Phase | Student prefills | Student prefill tokens | Student decodes | Teacher prefills | Teacher prefill tokens | Teacher decodes | Hidden reads |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fit | 10 | 758 | 62 | 10 | 1,027 | 62 | 72 |
| Cold generations | 450 | 30,069 | 2,264 | 0 | 0 | 0 | 2,714 |
| Additional forced-prefix feature captures | 20 | 1,466 | 76 | 0 | 0 | 0 | 20 |
