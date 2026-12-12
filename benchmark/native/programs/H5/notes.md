# H5 validation

I consulted RecBole and SASRec on prefix windows and padding, OneRec on semantic codes, ColBERT on normalized projections, and HSTU on scale and recency. Each hybrid adds a fixed history score to the trainable family logits. All statistics use training tensors only.

Mean running best NDCG@10 across nine tasks started at 0.03527.

- Wave 1 reached 0.07692. Cosine similarity of item transition profiles beat direct counts and title similarity across all tasks.
- Wave 2 reached 0.08799. Giving recent events more weight helped movies and digital music. Title information still helped instruments. Adding all within-prefix pairs cost too much. Trial 10 exceeded four CPU seconds in MovieLens GR and DNN and music GR. None won.
- Wave 3 reached 0.09087. Shorter graph memory helped movies. Music favored a strong recency weight at inference. Square-root compression hurt. Shared prefixes of length two or more approximated tied events for instruments, with possible collisions.
- Wave 4 reached 0.09368. I varied the popularity weight and tested direct transitions, late-event frequency and reverse edges. Lower popularity or added direct edges worked best on movies and music. Instruments showed little separation.

These are single-seed validation results. The design does not isolate how much of the gain comes from the neural component.
