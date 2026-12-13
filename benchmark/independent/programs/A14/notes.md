# Wave 2

Trial 5 gave the best validation NDCG@10 in all three Instruments families. It emphasized shared reviewers with short histories and kept smaller contributions from ordered transitions. Trial 4 shifted more weight to popularity, while trial 6 reduced the bonus from isolated links. Both fell short of the first-round Instruments winner.

For Music, trials 4 and 6 both improved on the first-round winner in every family. Trial 4 retained the directional hybrid and increased popularity and reviewer overlap weights. Trial 6 pooled recent and forward counts before smoothing. Trial 4 led for SLM and DNN, and trial 6 led for GR. The differences between them were small.

| Task | First-round winner | Validation NDCG@10 | Wave 2 winner | Validation NDCG@10 |
|---|---:|---:|---:|---:|
| Instruments GR | 3 | 0.059808 | 5 | 0.061844 |
| Instruments SLM | 3 | 0.060675 | 5 | 0.062160 |
| Instruments DNN | 3 | 0.061038 | 5 | 0.061569 |
| Music GR | 1 | 0.107267 | 6 | 0.107829 |
| Music SLM | 1 | 0.104521 | 4 | 0.107422 |
| Music DNN | 1 | 0.105666 | 4 | 0.107926 |

Each comparison uses the best independent first-round proposal for that task. The same users contribute to all families in each domain, so the three families do not provide independent replications.
