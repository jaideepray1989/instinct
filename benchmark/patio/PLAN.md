# Patio data selection protocol

The decision is which extra data to supply to an existing reranker. Use the 2014 Patio, Lawn and Garden five-core extract and the frozen per-user, date-grouped split in the native pilot. Predict the next group of distinct reviewed items. Exclude previously seen items. All 962 catalog items are available before masking. This is retrospective, with no point-in-time guarantee for catalog metadata or a global time cutoff across users.

## Screening

Reproduce the pilot mixed score for each GR, SLM and DNN model with seeds 4217, 6761 and 8243. Keep the same five epochs, up to 4,096 training pairs per epoch, batch size 256, AdamW at 0.01, normalized directed pair counts, title cosine and log-popularity. Reuse the trained model within each seed and family. Abort on disagreement with any archived reference NDCG@10 above 1e-8.

Evaluate these fixed inference changes against that reference on validation. Each side signal uses at most five recent observed items. No searches over weights. History timestamps are review dates. Ties carry no ordering evidence. Keep the original deterministic truncation at the five-item boundary for comparability.

| ID | Change |
|---|---|
| mixed | Reference |
| leaf | Add 2 times the fraction of recent items sharing a complete category path |
| brand | Add 2 times the fraction with the same nonempty normalized brand |
| attributes | Add both leaf and brand signals |
| description | Add 3 times cosine similarity to mean recent MiniLM description vector. Center observed descriptions over the catalog. Missing vectors contribute zero |
| intervals | Replace the uniform title centroid with a 90-day half-life centroid, relative to the latest observed review |
| same_day | Add a symmetric within-day training pair score, with each source item's total outgoing mass one per multi-item group before normalization |
| reverse | Add the transposed training transition score |
| graph | Add a score from a normalized two-hop item to reviewer to item walk, fit on training histories only |
| combined | Add leaf, brand, same_day and graph |
| no_pop | Remove the explicit popularity term as a diagnostic |
| no_title | Remove the explicit title term as a diagnostic |

For same_day and reverse use 2 log(1 + 100 times the sum of pair counts normalized by the geometric mean of item counts plus one). For graph use 2 log(1 + 100 times the sum of walk weights). Use binary training incidence, inverse reviewer degree and inverse square root item degrees. The diagnostics cannot win selection. Do not use Amazon related-product lists, sales ranks, review text, target dates, prices or target ratings. None of the six research models is claimed to be reproduced by these tests.

## Confirmation

Average validation NDCG@10 equally over families and seeds, breaking ties by table order. Select one universal winner including the reference. Freeze the validation records and selection with hashes before scoring any final targets. Compare that one policy with mixed on the next held-out date group using five fresh training seeds (9011, 9029, 9041, 9059, 9071). Train only on the original training data. At test time the prefix includes the previous validation group. No model selection by test feedback or per-family switching.

Primary endpoint is the mean paired test NDCG@10 difference over users after averaging families and seeds. Report a 95% percentile interval over 5,000 paired user resamples with seed 2026. Secondary outcomes are Recall@10 and Hit@10. Family splits are descriptive. The interval conditions on the fitted models and this cohort. Publish aggregate confirmation separately, outside the agent graph and experimental memory.
