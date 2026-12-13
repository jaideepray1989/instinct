# Wave 2 validation

Trial 6 improved Music NDCG@10 in all three families. It pooled forward and recent counts before taking logs, blended in the graph and raised the neural weight. Trial 4 adjusted the first-round winners. Trial 5 emphasized shared reviewers and gave a bonus for close text matches. Both also improved Music across families.

| Task | First-round winner | NDCG@10 | Best new trial | NDCG@10 | Change |
|---|---:|---:|---:|---:|---:|
| instruments/gr | 3 | 0.061143 | 4 | 0.060636 | −0.000507 |
| instruments/slm | 3 | 0.061902 | 4 | 0.062056 | +0.000154 |
| instruments/dnn | 3 | 0.062814 | 6 | 0.062879 | +0.000065 |
| music/gr | 1 | 0.105457 | 6 | 0.109956 | +0.004500 |
| music/slm | 1 | 0.105049 | 6 | 0.108593 | +0.003545 |
| music/dnn | 1 | 0.104311 | 6 | 0.108809 | +0.004498 |

Instruments shows no consistent improvement across families. Retain trial 3 for Instruments GR. The small gains for SLM and DNN need a held-out check. Each trial changed multiple weights, so these results cannot isolate any one factor.
