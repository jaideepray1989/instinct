# Prior implementation guidance

Use as hypotheses. Validate transfer locally.

hstu/time Which timestamp is available when predicting the held-out item? The feature builder inserts the target timestamp immediately after history. Relative time bias uses the next timestamp for each query row. The last history state can therefore depend on the held-out event time. Whether that time is valid depends on when the serving request occurs. Document the serving clock. If only request time is known, validate with that clock or an explicitly defined proxy and label any target-time result separately. Keep history IDs, history times and weights fixed. Vary only the final supplied timestamp across time buckets. Inspect the last query bias and top-k rankings.

sasrec/negative Which items count as training negatives? One random item outside the user training set is paired with each next-item target. Share draws across matched changes. Audit train-history collisions and the ID range.

sasrec/dropout What does the dropout rate hyperparameter change? The shared rate affects embeddings, attention and two feed-forward sites per block. Sweep the shared rate separately from an input-only intervention. Enumerate all dropout sites and disable stochastic layers at inference.

hstu/split Which events become training and evaluation labels? MovieLens events are sorted by time per user. Training drops the final event before selecting its target. Evaluation keeps the final event as the target. The two recipes keep at most 200 past items. The loader exposes training and evaluation datasets. Derive a separate validation cutoff for search. Recompute the reference recipe once under that new protocol before comparing trials. For ordered events A B C D E with distinct timestamps, check that the original train row has history A B C and target D. The evaluation row should have history A B C D and target E.

rqvae/collision Can two items share a semantic ID? The tokenizer counts identical tuples already seen in the batch and previous batches. It appends that occurrence count to each cached code. Measure collisions before adding the extra column. Test a duplicate that crosses a minibatch boundary.

sasrec/loss Which objective is optimized for next-item retrieval? The sum of two binary cross-entropy losses uses raw dot products and ignores padding. Keep scores as logits. Reconstruct the masked objective on a small batch.

hstu/attention Which attention calculation is active in the public HSTU recipe? The encoder defaults to rel_bias. With timestamps, it adds relative bias to per-head query-key products, applies SiLU, divides by the mask width and applies the causal mask. The block gates normalized attention output with U before the output projection and residual addition. When testing a replacement kernel, reproduce the same score transform, denominator, mask, bias and gate. Keep the reference path as the numerical oracle. Compare forward outputs and input gradients at unequal lengths and fixed padded width. Perturb a future item and verify earlier states with timestamps held fixed.

recbole/prefix How does RecBole augment sequential data? Each event after the first yields an earlier prefix and a next item target. Sort by user and event time first. Verify n minus one examples before cuts.

# Auxiliary validation NDCG@10

Three seeds per row, in GR / SLM / DNN order. Same five-epoch budget. Pilot uses ML1M or Amazon Patio. The lr reference is neural alone at 0.01. Mixed is identical to the starting formula in TASK.md. Rows identify the comparison point. Values are absolute scores on other data.

ml1m lr 0.03732 / 0.04885 / 0.02494

ml1m mixed 0.13872 / 0.13292 / 0.13484

patio lr 0.06203 / 0.06350 / 0.05024

patio mixed 0.08034 / 0.07479 / 0.07438

patio recent vs lr 0.07637 / 0.07684 / 0.07176  At LR 0.01, use the last three items for counting and scoring. Divide each directed training pair count by sqrt((1 + prefix count)(1 + target count)). Add 2 log(1 + 100 times the sum of normalized counts) at inference.

ml1m recent vs lr 0.13660 / 0.13238 / 0.13270  At LR 0.01, use the last three items for counting and scoring. Divide each directed training pair count by sqrt((1 + prefix count)(1 + target count)). Add 2 log(1 + 100 times the sum of normalized counts) at inference.

patio long vs lr 0.05781 / 0.05831 / 0.04504  At 0.01, use 20 history items instead of 5.

ml1m long vs lr 0.03391 / 0.03631 / 0.02456  At 0.01, use 20 history items instead of 5.

patio balanced vs lr 0.07420 / 0.07285 / 0.07213  At LR 0.01, use the last five items. Divide each directed training pair count by sqrt((1 + prefix count)(1 + target count)). Add 2 log(1 + 100 times the sum of normalized counts) at inference.

ml1m balanced vs lr 0.14120 / 0.13582 / 0.13954  At LR 0.01, use the last five items. Divide each directed training pair count by sqrt((1 + prefix count)(1 + target count)). Add 2 log(1 + 100 times the sum of normalized counts) at inference.

patio content vs lr 0.07167 / 0.05921 / 0.05904  At 0.01, add 8 times cosine of mean last-5 title vector and candidate title at inference.

ml1m content vs lr 0.04410 / 0.04599 / 0.03717  At 0.01, add 8 times cosine of mean last-5 title vector and candidate title at inference.

patio pairs vs lr 0.07000 / 0.07120 / 0.06692  At 0.01, add 2 log(1 + sum of directed prefix-to-target counts for last 5 items) at inference.

ml1m pairs vs lr 0.12461 / 0.12182 / 0.11905  At 0.01, add 2 log(1 + sum of directed prefix-to-target counts for last 5 items) at inference.

patio pop vs lr 0.05534 / 0.05791 / 0.04529  At 0.01, add 0.6 log(1 + train item count) to the inference logits.

ml1m pop vs lr 0.03821 / 0.05154 / 0.02735  At 0.01, add 0.6 log(1 + train item count) to the inference logits.
