# Speculative decoding: performance evidence

## slm-p10 — Choose a decoding architecture for a 1.7B assistant

[Mainardi et al., *An Empirical Study of Speculative Decoding for Small Language Models*](https://aclanthology.org/2026.eacl-long.255.pdf), retrospective EACL 2026, §§3–4, Table 1 (SmolLM2-1.7B, Speedup). Normalized autoregressive wall time is the **1.00×** reference. Kangaroo **1.16×**, Lookahead **1.15×**, EAGLE-2 **1.81×**, prompt lookup **1.34×**. One A5500 24 GB, FP16, greedy, batch 1, mean of three runs over six SpecBench tasks (480 prompts). EAGLE-2 combines a trained feature-level layer and a confidence-ranked tree. Its measured 1.0 ms draft-token step vs. Kangaroo’s 1.7 ms is separate evidence (Appendix D, Table 6); the wall-clock comparison is of tuned systems, not a matched draft-size, training-cost or tree-budget ablation.

## slm-p11 — Place the split in a self-speculative semantic parser

[Elhoushi et al., *LayerSkip*](https://arxiv.org/html/2404.16710v4), retrospective arXiv v4, §6.2 and Table 6 (TOPv2, self-speculative rows). The same 1.5B, 24-block parser takes **29 ms/token** at exit 18, **22** at exit 12 and **18** at exit 6, all at **82.9%** exact match. The timings use H100 GPUs, greedy decoding, eight speculations and 1,000 sampled test items with 80 generated tokens. Only the fixed draft depth changes. The separate autoregressive checkpoint (36 ms/token, 85.9% exact match) is not the reference. The faster unverified exit is excluded because it changes output quality.

## slm-p12 — Allocate a fixed draft tree using branch-local scoring

[Zheng et al., *DForkTree*](https://arxiv.org/html/2611.12356v2), arXiv v2, 2026-11-12, §§4–5 and Table 2(a–e), Qwen3.5-4B. With the same BF16 block drafter, 64 nodes, 23 draft positions, tree search and hybrid verifier, measured tok/s are **515** for raw draft marginals, **531** with raw n-gram log-probability, **543** with bigram PMI, **550** with uniformly weighted trigram PMI and **554** with stronger trigram weighting after a fork. RTX 5090, SGLang 0.5.22, greedy, thinking off, batch one and 2,048 new tokens maximum. The lead over fixed-weight trigram is a point estimate, not a statistically resolved difference (Appendix B). The count table affects only tree scores; it is neither a learned embedding memory nor a target-weight change.

## slm-p13 — Rebalance width and depth of a standalone drafter

[Yan et al., *Decoding Speculative Decoding*](https://arxiv.org/html/2402.01528v4), retrospective arXiv v4, §§3 and 4.1, Tables 1–2 (temperature 1.0, MMLU). The **65B verifier is fixed**. The 12-block 1.3B draft gets **22.99 tok/s**; full-width 3-block (543M) and 5-block (796M) drafts get **20.54** and **24.32 tok/s**. All scored drafters are pruned from the same 7B parent using 0.4B RedPajama tokens and no separate recovery fine-tune. The DeepSpeed timings use four A100s (80 GB each), batch one, five-shot question prompts with open-ended output and temperature-1 sampling. Parameter counts differ; use the measured complete geometries rather than attributing gains solely to layer count. The extra-fine-tuned comparator is not the baseline.
