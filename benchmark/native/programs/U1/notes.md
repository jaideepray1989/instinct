I used study.md and outcomes.md for the auxiliary MovieLens 1M and Patio results. Balanced directed counts consistently improved over the faster learning rate alone. I also checked RecBole and SASRec for prefix windows and splits, OneRec for codes and ColBERT for masked maximum similarity.

1. I combined each trained starter with normalized directed transitions and varied decay, reverse edges, title similarity and popularity. Trial 3 led MovieLens across families (0.116–0.125). Trial 5 led music (0.103–0.107). The instruments SLM starter still led its task.
2. I tested shorter decay for movies, longer memory for Amazon, different target popularity weights and two-hop diffusion.
   Two-hop diffusion helped instruments (0.057–0.062) but hurt music. Music DNN trial 8 timed out. Trial 10 led all music tasks and two movie tasks with lower learning rate and recipe 10.
3. I kept diffusion only on instruments. I tested whether targets that rarely appear in prefixes have higher future demand. I also added edges between targets sharing a multi-event prefix and a second graph with a longer memory.
   The frequency ratio alone did little. Trial 13 with co-target links led instruments (0.059–0.062). Trial 15 combined all three changes and led movies (0.128–0.133) and music (0.111–0.113).
4. I tested stronger co-target weights, edges between early items in short prefixes and removal of the mean title vector before cosine scoring.
   Early edges helped movies in trial 18 but hurt both Amazon domains at full weight. Centering helped instruments. Stronger co-target edges worked well on music. Mean best validation NDCG@10 rose from 0.03484 at baseline to 0.09190, 0.09651, 0.10085 and 0.10255 by wave. These are single-seed validation selections. Small differences need independent refits.
