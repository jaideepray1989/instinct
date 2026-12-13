# Wave 2 validation

Trial 5 improved all three Music tasks. It shifted weight from same-date and reverse edges to chronological transitions. The Patio warning motivated this diagnostic. Several weights changed together, so the result does not establish that removing same-date edges helped on its own.

Trial 4 increased the weight on shared reviewers and popularity. It improved two Instruments tasks slightly. Trial 2 retained the lead on Instruments GR. Trial 6 pooled counts with a prior based on history length and item frequency. It did not beat trial 2 in either domain.

| Task | Trial 2 NDCG@10 | Best trial across waves | Change vs trial 2 |
|---|---:|---:|---:|
| Instruments GR | 0.061765 | 2 | 0 |
| Instruments SLM | 0.060628 | 4 | +0.000663 |
| Instruments DNN | 0.060398 | 4 | +0.000661 |
| Music GR | 0.103924 | 5 | +0.002838 |
| Music SLM | 0.103947 | 5 | +0.002812 |
| Music DNN | 0.103401 | 5 | +0.003109 |

These are validation results. Test performance and uncertainty remain unknown.
