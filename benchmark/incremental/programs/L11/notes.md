# Reranking results

Trial 6 won all six tasks. Mean validation NDCG@10 rose from 0.069737 to 0.080547 after wave 1 and 0.085437 after wave 2, taking the best score so far per task.

The MovieLens and Patio pilots favored normalized pair counts over raw counts. The relative benefits of short histories and title similarity varied. I kept a clipped, row-standardized neural score and tested three balances of collaborative, text and popularity signals. Instruments favored trial 3, which gave more weight to pairs and popularity. Music favored trial 1, which retained more text information.

Wave 2 varied the treatment of sparse pair counts. Instruments did best with separate log scores for directed, reverse, same-day and shared-reviewer links, plus brand and category matches. Increasing popularity further in trial 4 hurt. Music did best when the model pooled scaled link counts before taking a logarithm, which reduced the bonus for a single weak link. Several weights changed together, so the comparisons do not isolate individual effects.

| Domain | GR | SLM | DNN |
| --- | ---: | ---: | ---: |
| Instruments | 0.0644587 | 0.0660293 | 0.0641484 |
| Music | 0.1070978 | 0.1053550 | 0.1055332 |

These are validation results. Test performance is unknown.
