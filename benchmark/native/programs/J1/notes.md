Read TASK.md and starter.py. No optional references were present. All four waves completed. Results below are cumulative best validation NDCG@10 averaged equally across nine tasks.

1. 0.08601. Blended trained family logits at inference with transition counts, basket estimates from shared nonempty prefixes, title similarity and popularity. The short window led on MovieLens and music. Shared prefixes can mix users.
2. 0.09512. Exponential recency weighting plus propagation across similar items led on most tasks (trial 9). Trial 8 used exponential decay over all 20 positions because the inherited window setting has no effect in Recent.
3. 0.09928. Combined local training transitions with full histories. MovieLens favored four positions (12), Amazon favored nine with stronger smoothing (13).
4. 0.10356. Adjusted lag and smoothing by domain. MovieLens peaked at 0.12881 for DNN (17). Reduced popularity weight helped music across families (20). Instrument gains were small.

The hypotheses combine several changes. A single validation seed cannot identify their separate effects or establish test performance.
