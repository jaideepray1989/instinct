# L16 validation

The mean of the best NDCG@10 per task rose from 0.070479 at baseline to 0.077847 after wave 1 and 0.080205 after wave 2. The mean uses the six task scores printed by the evaluator.

The Patio pilot favored centered descriptions in all three families. Leaf category gave smaller gains. Same-day links and the full bundle often hurt. Trial 1 kept the baseline weights and added description, category and brand matches. It won wave 1 on Music. On Instruments, trial 2 won with more popularity weight and pooled pair counts. I pooled the counts before taking the logarithm because several windows overlap. Trial 3 favored text and penalized popularity. It lost to baseline in all six tasks.

In wave 2, increasing only the trial 2 popularity coefficient from 0.85 to 1.55 helped Instruments GR and SLM but reduced DNN slightly. SLM did best with more neural and forward weight in trial 5. Music favored trial 6 across families. It combined stronger pair and category weights with a small share of reverse and graph counts. Several weights changed together, so these tests cannot isolate the cause of that gain.

| Domain | Family | Baseline | Best trial | Validation NDCG@10 |
|---|---|---:|---:|---:|
| Instruments | GR | 0.0418161 | 4 | 0.0565927 |
| Instruments | SLM | 0.0534136 | 5 | 0.0619057 |
| Instruments | DNN | 0.0483492 | 2 | 0.0589711 |
| Music | GR | 0.0963456 | 6 | 0.1038752 |
| Music | SLM | 0.0911695 | 6 | 0.0994918 |
| Music | DNN | 0.0917816 | 6 | 0.1003920 |

Selection used validation only. Test scores remain unknown.
