# Validation findings

The Patio description probe improved all model families. Adding centered descriptions to the starter in trial 1 improved Music NDCG@10 by 0.0041 to 0.0059. Only DNN improved on Instruments. Trial 2 led all six wave 1 comparisons. It standardized each user's neural logits and combined a stronger popularity prior with directed pairs, graph neighbors, and text. Trial 3 put more weight on text and scored lower across all six.

On Music, raising only the description weight in trial 4 relative to trial 2 gave mixed results. Trial 6 won for all three heads. It pooled directed counts before taking the logarithm, increased graph weight, and reduced the neural and title weights. Those changes were tested together, so the gains cannot be attributed to any one of them.

The Patio graph results varied by family. On Instruments, adding the graph to trial 4 in trial 5 improved all three heads by 0.0032 to 0.0050. Trial 5 led on SLM. Trial 6 led on GR and DNN, with the DNN margin under 0.00002. These are validation comparisons only.
