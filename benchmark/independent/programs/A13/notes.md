# Wave 2

Each task improved on its first-round validation winner. Instruments used trial 3 as its reference. Music used trial 1.

| Task | Reference NDCG@10 | Best trial | Best NDCG@10 | Gain |
|---|---:|---:|---:|---:|
| instruments/gr | 0.059808 | 4 | 0.060600 | +0.000793 |
| instruments/slm | 0.060675 | 5 | 0.062494 | +0.001819 |
| instruments/dnn | 0.061038 | 5 | 0.061746 | +0.000708 |
| music/gr | 0.107267 | 6 | 0.107723 | +0.000455 |
| music/slm | 0.104521 | 6 | 0.108058 | +0.003537 |
| music/dnn | 0.105666 | 6 | 0.108241 | +0.002575 |

Trial 4 raised the popularity weight and reduced the weight of text and learned scores. Trial 5 emphasized shared reviewers and discounted edges to items with few reviews. Both improved all three instrument models. Trial 6 pooled forward counts across two history windows and scored reviewer overlap separately. It won across music models and lost to the first round across instrument models.

The proposals change several weights together. These results support the combinations on validation. Individual feature effects and test performance remain unknown.
