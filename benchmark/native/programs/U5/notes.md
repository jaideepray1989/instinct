Read study and outcomes for the ML1M and Patio experiments on learning rate, balanced counts and mixed title scores. Consulted SASRec on splits, OneRec on item coding and ColBERT on max similarity. All trials retain the starter neural family with full-softmax learning. Additional item statistics only affect inference.

Wave 1 used lr .01 with normalized transition counts and title cosine. Reverse evidence with time decay (trial 3) worked well for movies (.119–.121) and music (.099–.102), compared with .032–.067 and .016–.018 for the starter. Instruments favored longer windows and near-symmetric evidence (.051–.052). 
Wave 2 therefore tests simultaneous targets as additional edges, target vs last-prefix frequency, and centered or smooth maximum title scores.

Trial 6 improved movies to .123–.125 and instruments to .058–.061. Music stayed close to trial 3. A strong target-to-prefix frequency prior hurt movies. Wave 3 tests two-hop diffusion from top neighbors, a prior from mean target position in the training sequence, and alternative time windows. The diffusion step excludes self-links.

Wave 3 diffusion helped music (.105–.107 at trial 12), but stronger diffusion hurt movies and showed no clear benefit on instruments. The history-position prior helped only the movie SLM over trial 6. Wave 4 therefore compares stronger diffusion and broader context on music, more neural or text evidence on instruments, and direct associations with or without position bias on movies.

Wave 4 trial 16 won on movies. Trial 17 won on music and on instruments except SLM, which preferred trial 20. The nine-task mean best NDCG@10 progressed from .03527 at baseline to .09061, .09478, .09698 and .09931. All 180 fits completed. These are selection scores for one seed. Similar short prefixes can also create false basket edges, since only the last four IDs are matched.
