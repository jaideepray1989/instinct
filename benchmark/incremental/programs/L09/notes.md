# Validation results

Mean NDCG@10 across the six tasks rose from 0.068841 at baseline to 0.081091 after wave 1 and 0.081959 after wave 2. Each task retained its best score so far.

| Catalog | GR | SLM | DNN |
|---|---:|---:|---:|
| Instruments | 0.0587642 (5) | 0.0600683 (5) | 0.0582794 (3) |
| Music | 0.1065094 (2) | 0.1039483 (5) | 0.1041840 (5) |

Numbers in parentheses identify the selected trial.

The Patio pilot showed gains from centered descriptions across all families. Trial 1 reproduced that pattern on Music. On Instruments, only GR improved. The pilot also suggested that combining overlapping signals can hurt. Trial 2 assigned separate weights to the log edge scores. Trial 3 pooled the counts before taking the log and gave more weight to popularity. Trial 2 led on Music and trial 3 led on Instruments across all families in wave 1.

Wave 2 explored those two approaches separately by catalog. On Instruments, trial 5 emphasized shared reviewers and popularity while reducing text and learned weights. On Music, trial 5 increased shared reviewer and reverse edge weights within the additive formula. It improved two families per catalog. Several weights changed together, so these scores cannot isolate a single feature's effect. All results are from validation.
