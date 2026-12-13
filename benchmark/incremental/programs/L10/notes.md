# L10 validation

The prior ML1M and Patio pilots favored normalized item pairs. They disagreed on the best history length and the value of title similarity. I kept both three- and five-item links and tested how much to weight text, item attributes and popularity alongside the learned logits.

Wave 1 favored a balanced sum for all three Instruments models and a blend that pooled pair and reviewer counts before log scaling for all three Music models. The best mean validation NDCG@10 across the six tasks rose from 0.070388 to 0.084072.

Wave 2 raised the popularity weight in the balanced Instruments blend and tested a pooled variant. Music benefited most from smoothing the pooled counts and giving more weight to directed links and popularity. The mean rose to 0.085469.

| Domain | GR trial / score | SLM trial / score | DNN trial / score |
|---|---|---|---|
| Instruments | 5 / 0.0598348 | 4 / 0.0633407 | 4 / 0.0618548 |
| Music | 6 / 0.1095052 | 6 / 0.1093812 | 6 / 0.1088953 |

Several weights varied together. These comparisons support the blends as a whole. The small gaps on Instruments GR and Music DNN may not persist on test.
