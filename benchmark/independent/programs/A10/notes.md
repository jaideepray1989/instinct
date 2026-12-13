# Wave 2

All six tasks improved on their own first-round winner in validation NDCG@10.

| Task | First-round winner | Best new trial | Gain |
|---|---:|---:|---:|
| Instruments GR | 2 | 6 | +0.004215 |
| Instruments SLM | 2 | 5 | +0.002568 |
| Instruments DNN | 2 | 5 | +0.003362 |
| Music GR | 3 | 4 | +0.000574 |
| Music SLM | 3 | 4 | +0.001639 |
| Music DNN | 3 | 4 | +0.000591 |

On Instruments, trial 5 combined individual transition windows with a popularity prior. Trial 6 emphasized shared reviewers and brand matches. Both improved all three families. Trial 4 removed the separate same-day signal while shrinking weak links. This bundle lost across families. The comparison does not isolate the same-day effect.

On Music, trial 4 restored more weight to ordered transitions while keeping shared reviewers influential. It won across families. Emphasizing the reviewer graph further in trial 5 or boosting strong text matches in trial 6 fell short of the first-round winner.

The gains reflect selection on validation data. Test performance remains unknown.
