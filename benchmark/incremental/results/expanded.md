# Prior implementation guidance

Use as hypotheses. Validate transfer locally.

patio/intervals Can elapsed time between review dates improve recency weighting? TiSASRec learns interval attention. A fixed decay can test whether review gaps have predictive value. Replace the title centroid with a 90-day half-life average anchored to the latest visible review. Do not use the timestamp of the event being predicted.

patio/combined Should I combine every relationship and product attribute at once? The features can overlap. Additive scores can count the same affinity more than once. Combine category, brand, same-day links and two-hop graph features as a fixed bundle. Inspect the individual changes and keep the bundle separate from single-field effects.

patio/same_day How should simultaneous reviews and basket ties be treated? Reviews on one date do not establish purchase order or a shared shopping basket. Add symmetric co-review counts within each training date, with one unit of outgoing weight per source. Keep ties in one split. Exclude validation and test items from the edge construction.

patio/description Which additional product data should I try beyond short titles? UniSRec motivates semantic transfer from description text. Frozen MiniLM vectors give a simple local test. Add three times the cosine between a candidate description and the recent description centroid. Center available catalog vectors, give missing descriptions zero weight and keep review text out.

patio/brand Should a repeated manufacturer or brand receive a boost? Brand affinity can be tested independently of category. Missing brands are unknown. Add twice the fraction of recent items with the same nonempty normalized brand. Mask missing brands and compare to the same candidate pool.

patio/leaf Does the leaf category capture product intent? Amazon taxonomy paths can distinguish products with similar names. A common root alone carries little signal. Add twice the fraction of recent items sharing a complete category path. Count a match only once when products have multiple category paths.

patio/graph Can LightGCN style graph neighbors find products through shared reviewers? Two hops through a reviewer can connect different items. Degree normalization reduces the influence of prolific users. Add a fixed normalized two-hop walk over training-only reviewer and item incidence. Exclude the diagonal and mask seen products. A learned graph model requires another experiment.

patio/no_pop Can we remove the item popularity prior? An explicit prior may duplicate popularity already encoded in the trained weights or the pair counts. Remove the explicit log popularity term while preserving normalized pair scoring. This diagnostic removes only one source of popularity bias.

# Auxiliary validation NDCG@10

Three seeds per row, in GR / SLM / DNN order. Same five-epoch budget. Pilot uses ML1M or Amazon Patio. The lr reference is neural alone at 0.01. Mixed is identical to the starting formula in TASK.md. Rows identify the comparison point. Values are absolute scores on other data.

ml1m lr 0.03732 / 0.04885 / 0.02494

ml1m mixed 0.13872 / 0.13292 / 0.13484

patio lr 0.06203 / 0.06350 / 0.05024

patio mixed 0.08034 / 0.07479 / 0.07438

patio combined vs mixed 0.07695 / 0.07224 / 0.07341  Combine category, brand, same-day links and two-hop graph features as a fixed bundle.

patio same_day vs mixed 0.07626 / 0.07336 / 0.07277  Add symmetric co-review counts within each training date, with one unit of outgoing weight per source.

patio intervals vs mixed 0.07988 / 0.07397 / 0.07547  Replace the title centroid with a 90-day half-life average anchored to the latest visible review.

patio graph vs mixed 0.07706 / 0.07510 / 0.07381  Add a fixed normalized two-hop walk over training-only reviewer and item incidence.

patio description vs mixed 0.08272 / 0.07746 / 0.07722  Add three times the cosine between a candidate description and the recent description centroid.

patio brand vs mixed 0.07953 / 0.07422 / 0.07439  Add twice the fraction of recent items with the same nonempty normalized brand.

patio attributes vs mixed 0.07951 / 0.07477 / 0.07567  Add separate brand and category matches before testing learned fusion or self-supervised pretraining.

patio no_pop vs mixed 0.08029 / 0.07488 / 0.07631  Remove the explicit log popularity term while preserving normalized pair scoring.

patio recent vs lr 0.07637 / 0.07684 / 0.07176  At LR 0.01, use the last three items for counting and scoring. Divide each directed training pair count by sqrt((1 + prefix count)(1 + target count)). Add 2 log(1 + 100 times the sum of normalized counts) at inference.

ml1m recent vs lr 0.13660 / 0.13238 / 0.13270  At LR 0.01, use the last three items for counting and scoring. Divide each directed training pair count by sqrt((1 + prefix count)(1 + target count)). Add 2 log(1 + 100 times the sum of normalized counts) at inference.

patio leaf vs mixed 0.08074 / 0.07490 / 0.07468  Add twice the fraction of recent items sharing a complete category path.

patio long vs lr 0.05781 / 0.05831 / 0.04504  At 0.01, use 20 history items instead of 5.
