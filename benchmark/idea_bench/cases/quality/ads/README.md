# Quality · Ads and click prediction

[All cases](../../README.md) › [Quality](../README.md) · 11 cases

| Case ID | Question | Metric |
|---|---|---|
| `q01-ads-cvr-mixed-features` | [What improves post-click conversion prediction with mixed ad features?](q01-ads-cvr-mixed-features.md) | test AUC |
| `q02-sponsored-search-history` | [Which shopper actions should a sponsored search ranker use to predict orders?](q02-sponsored-search-history.md) | order-7d AUC (% vs production) |
| `q05-ctr-saturated-architecture` | [What can raise ad click prediction AUC once deeper interaction blocks stop helping?](q05-ctr-saturated-architecture.md) | AUC (%) |
| `q08-delayed-conversions` | [How can an ad model learn when conversion labels take up to 12 days to arrive?](q08-delayed-conversions.md) | RCE |
| `q16-noisy-conversion-labels` | [What protects ad conversion predictions as label errors change?](q16-noisy-conversion-labels.md) | AUC lift (%) |
| `q22-ctr-content-features` | [How can product content improve click prediction in shopping search?](q22-ctr-content-features.md) | AUC (percentage points) |
| `q24-ctr-history-depth` | [What improves deep attention over shopper histories at a fixed compute budget?](q24-ctr-history-depth.md) | AUC (percentage points) |
| `q35-search-ads-ambiguous-queries` | [How can search ads cover several meanings of a short query?](q35-search-ads-ambiguous-queries.md) | Recall@100 (%) |
| `q36-ads-compressed-history` | [How can compressed user histories improve display ad click prediction?](q36-ads-compressed-history.md) | normalised entropy |
| `oss-q018` | [How can a ranker estimate click rates if every offer gets equal exposure?](oss-q018.md) | NDCG@10 |
| `oss-q025` | [How should an offer ranker compare price with a shopper’s budget?](oss-q025.md) | NDCG@10 |
