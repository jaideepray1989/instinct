# J2 experiments

Consulted the task, starter and local protocol. No additional references were present. Each hybrid combines learned family logits with training-only item affinity and frequency terms. The affinity table is fixed and pooled with decaying history weights.

1. Centered title similarity and popularity alone helped little on music. Adding normalized pair counts lifted NDCG@10 to .082 on music and .116 on movies. The movies favored shorter effective history, instruments favored a balanced score.
2. Tested directionality, longer windows and popularity estimated from targets. Forward-weighted long windows improved music to .097, with little improvement on instruments (.064). Movies still favored the symmetric first-wave kernel.
3. Tested whether items sharing a prefix provide extra within-group information. Also varied the weight on an item's target-to-popularity ratio to identify items more often seen later.
   Trial 15 led all nine tasks. The combination of recent directed pairs and symmetric evidence helped movies (.122), while moderate same-prefix weight and target correction worked on both Amazon domains (.065 and .102).
4. Blended recent directed counts into longer-window scores and varied smoothing and same-prefix strength. Movies reached .126. Music trial 19 improved all three families (.107–.110). Larger neural weight on instruments yielded no consistent gains. Best scores use one validation seed. These joint changes do not isolate individual effects.
