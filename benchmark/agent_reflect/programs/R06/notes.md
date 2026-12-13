# Reranking notes

The pooled review relationships in trial 2 beat the starter and the other first-wave trials on all six validation tasks. I combined pair counts before taking the logarithm to limit double counting and retained a separate signal from shared reviewers. This trial changed several weights, so its gains do not isolate a graph effect.

The Patio results motivated adding centered descriptions to the starter. This helped every Music model and two Instruments models. Instruments SLM regressed. Against trial 2, reducing the description weight from 0.85 to 0.15 improved all three Instruments models. This variant (trial 4) won Instruments. Increasing the weight to 2.35 on Music helped GR and DNN slightly and hurt SLM slightly.

Trial 5 won Music across all three models. It favored forward and recent transitions, gave more weight to popularity and blended in time-decayed titles. The comparison does not separate these changes. Trial 6, which relied more on shared reviewers and less on popularity, also improved on trial 2 for Music but lost ground on Instruments. All conclusions concern validation only.
