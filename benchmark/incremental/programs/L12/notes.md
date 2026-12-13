# Validation findings

Mean validation NDCG@10 over six tasks rose from 0.06873 to 0.07748 after wave 1 and 0.08174 after wave 2, retaining the best score per task at each stage.

The Patio evidence favored adding centered descriptions to the starting model. Trial 1 helped every Music family and hurt every Instruments family. Trial 2 pooled the overlapping directed and shared-reviewer counts before log compression. It led wave 1 on five tasks. The original Instruments SLM still led on the sixth.

Wave 2 kept the pooled counts. On Music, trial 5 combined more description weight with a smaller contribution from the network. On Instruments, trial 6 gave more weight to popularity. Trial 5 kept the original SLM logit scale and emphasized recent pairs and category matches.

| Domain | Family | Start | Selected trial | NDCG@10 |
|---|---|---:|---:|---:|
| Instruments | GR | 0.0441099 | 6 | 0.0565361 |
| Instruments | SLM | 0.0519491 | 5 | 0.0589317 |
| Instruments | DNN | 0.0443818 | 6 | 0.0545173 |
| Music | GR | 0.0937501 | 5 | 0.1076129 |
| Music | SLM | 0.0879431 | 5 | 0.1061877 |
| Music | DNN | 0.0902432 | 5 | 0.1066378 |

Later trials varied several weights together. The results do not isolate each effect. Music SLM gained just 0.00011 over trial 2. Test performance remains unknown.
