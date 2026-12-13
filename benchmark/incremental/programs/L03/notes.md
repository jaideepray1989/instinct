# L03 validation

Mean validation NDCG@10 across six tasks increased from 0.0704793 at the start to 0.0810826 after wave 1 and 0.0832043 after wave 2. Each task kept its best proposal.

The Patio and MovieLens pilots both favored normalized directed pairs. Title evidence helped more on Patio. I pooled overlapping pair counts before taking the logarithm, then combined them with the reviewer graph, text, metadata, popularity and neural logits. This balanced mix (trial 1) won all six wave 1 comparisons against the starting system and the graph-heavy and text-heavy variants.

Wave 2 varied the balance between neural scores and popularity in trials 4 and 5. Trial 6 emphasized recent directed links and time-weighted titles. Instruments favored the former changes. Music favored trial 1 or 6.

| Task | Best trial | Validation NDCG@10 |
| --- | ---: | ---: |
| Instruments GR | 5 | 0.0568204 |
| Instruments SLM | 4 | 0.0591474 |
| Instruments DNN | 4 | 0.0624009 |
| Music GR | 1 | 0.1084415 |
| Music SLM | 6 | 0.1054518 |
| Music DNN | 6 | 0.1069638 |

These comparisons changed multiple weights together. They do not isolate the effect of any one feature. Test performance remains unknown.
