# Validation results

The mean NDCG@10 across the six tasks rose from 0.070388 at the start to 0.076743 after wave 1 and 0.081431 after wave 2. These means use the best score so far for each task.

The Patio trials favored centered description similarity. The effects of graph and recency features varied by model. Wave 1 kept description and title similarity and varied the balance of popularity, directional links and shared reviewers. The popularity-heavy proposal 3 trailed proposals 1 and 2 on every task. Proposal 2 led for all three Music models.

Wave 2 tested stronger forward links in Music, pooling edge strengths before log compression, and a stronger shared-reviewer graph. Pooling in proposal 5 won across Music. It reduces the relative advantage of an isolated link over several links. Instruments had different winners by model. The proposals changed several weights together, so the scores do not isolate individual effects.

| Domain | GR | SLM | DNN |
| --- | --- | --- | --- |
| Instruments | 4 (0.0575796) | 1 (0.0615326) | 6 (0.0596047) |
| Music | 5 (0.1058979) | 5 (0.1013456) | 5 (0.1026248) |

Each cell shows the winning trial and its validation NDCG@10. Test performance is unknown.
