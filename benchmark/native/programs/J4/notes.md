Read TASK.md, starter.py and protocol.py. No optional references supplied. All models keep the trainable family network and add fixed training-set item statistics to its logits.

Wave 1. Bidirectional item associations and popularity lifted all nine starter scores. Trial 4 added centered title similarity and stronger recency. It won eight tasks. Music SLM preferred two-hop links (0.09356).
Wave 2. Tested stronger titles, short memory, directed transitions, tied labels and second-order links with titles.
Wave 2 results. High title weight hurt all domains. Directed transitions were strong for music (GR 0.09806). Short memory improved MovieLens SLM to 0.11844. No consistent gain from paired labels.
Wave 3. Reduced title weight. Tested stronger collaborative links, two alternative normalizations, local ID information and cooccurrence within histories. Music used a partly directed kernel.
Wave 3 results. Trial 11 improved all music models to 0.1056–0.1091. Log lift hurt performance. History cooccurrence helped MovieLens GR (0.12528) but exceeded the CPU limit for all three music fits in trial 15.
Wave 4. Scaled collaborative weight by domain, highest for music and lowest for instruments. Varied smoothing, direction and recency. Limited the history cross product to a smaller MovieLens sample.
Wave 4 results. Trial 18 led all MovieLens fits and 16 led all music fits. Instruments winners varied by family. All final-wave fits completed. Mean of task-wise best validation NDCG@10 at trials 1, 5, 10, 15, 20 was 0.03518, 0.09087, 0.09272, 0.09751, 0.09979. Single-seed differences remain uncertain.
