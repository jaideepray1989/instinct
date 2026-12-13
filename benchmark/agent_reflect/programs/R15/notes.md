# Reranking results

The starter combines network logits, title similarity, popularity, and forward pairs from a five-item window. Trial 1 added broader reviewer overlap, reverse and recent pairs, same-day links, and metadata. It also standardized the network logits within each row. This mix beat the starter and both alternatives in all six validation tasks. A stronger emphasis on graph overlap hurt Instruments most. More weight on text and the network hurt Music most.

In wave 2, trial 4 kept the trial 1 pair weights, reduced the network weight, and adjusted the popularity and content terms. It won on Instruments for SLM and DNN. Trial 1 remained best for GR. Trial 5 pooled counts before log compression and won no task. Trial 6 gave more weight to forward and recent links and won all three Music tasks.

Every selected model beat its starter on validation NDCG@10. Several terms changed together, so these comparisons support the blends and do not isolate any one feature. Test performance is unknown.
