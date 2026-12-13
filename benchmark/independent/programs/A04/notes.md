# A04 validation

Trial 6 improved validation NDCG@10 in all six tasks. It combined recent and older directional evidence with reviewer overlap before taking the log. It also increased the popularity weight and rewarded strong description matches in music. The comparisons below use each task's best first-round score, including the starting model.

| Task | Earlier trial | Earlier best | Trial 6 | Gain |
|---|---:|---:|---:|---:|
| Instruments GR | 1 | 0.060634 | 0.064165 | 0.003531 |
| Instruments SLM | 3 | 0.060101 | 0.062409 | 0.002308 |
| Instruments DNN | 3 | 0.058271 | 0.058971 | 0.000700 |
| Music GR | 2 | 0.104616 | 0.106321 | 0.001706 |
| Music SLM | 3 | 0.102781 | 0.105841 | 0.003059 |
| Music DNN | 3 | 0.102449 | 0.106005 | 0.003555 |

Trial 4 retained directional agreement and increased the weight on music descriptions. It improved all three music tasks and Instruments GR. Trial 5 emphasized reviewer overlap. It improved all music tasks but lost ground across instruments. These trials changed several weights together, so they cannot identify which signal caused the gains. Test performance remains unknown.
