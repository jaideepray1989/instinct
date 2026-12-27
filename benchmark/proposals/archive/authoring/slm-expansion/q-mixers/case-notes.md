# Hybrid mixer quality cases

## slm-q07 — Where the recurrent mixer uses short convolution

[Cheng et al., *How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?*](https://arxiv.org/html/2612.01267v2), first posted 2026-12-01, v2 §3.2 Table 1 (Total), Fig. 3, App. A.1 tier 3. In the eight-layer 3:1 recurrent/global proxy, overall held-out Web+Python PPL is **87.9 ± 0.9** for scalar GDN with four taps, **87.4 ± 0.5** for KDA, **88.2 ± 0.6** for GDN-2, and **82.0 ± 0.7** for the scalar two-tap query-split mixer. The same optimizer, corpus order, 1,200 steps and five seeds make this a direct comparison of mixer variants. The proxy is width 256; these are not the larger-model results or the gate counts at 9B. Parameter and FLOP matching are not established. The winner couples filter width and placement, so it does not isolate their individual effects.

## slm-q08 — How to assign a fixed local-attention budget

[Chen et al., *ConSA: Controllable Sparsity in Hybrid Attention via Learnable Allocation*](https://arxiv.org/html/2606.18056), 2026-06-16 (retrospective), §§4–5, Table 1 (1.7B, 50% sparsity, Average), App. B and D.3. The paper reports **46.45** for fixed layer alternation, **47.31** for fixed head allocation, **49.06** for learned head masks with a separate quota in each layer, **48.13** for learned head masks with one global quota and **47.74** for learned whole-layer masks. The checkpoint, target sparsity, 512-token window and 101B-token continuation budget match. The 0%-sparse dense row is outside the comparison. The aggregate includes general benchmarks and Chinese generation; gains are not uniform across tasks. Equal tokens do not imply equal FLOPs or replication across training seeds.

## slm-q09 — How to fuse two parallel mixers

[Bae et al., *Hybrid Architectures for Language Models: Systematic Analysis and Design Insights*](https://arxiv.org/html/2510.04800v3), first posted 2025-10-06 (retrospective), v3 App. 10 Table 7, App. 11 and App. 22.1 Table 18 (DCLM NLL). At 0.95B non-embedding parameters and 13 layers, unnormalized addition scores **2.720**, normalized addition **2.714**, unnormalized subtraction **2.715**, and normalized subtraction **2.712**. These cells hold the two branch types, separate value and output projections, absence of a learned fusion scale, and 60B-token pretraining budget constant. The 0.002 difference from the runner-up is a point estimate for this setup, not cross-seed evidence or a general rule favoring subtraction.

## slm-q10 — How to stabilize an independently gated delta update

[Zhang et al., *Stable Gated DeltaNet-2: Understanding and Mitigating Recurrent State Instability*](https://arxiv.org/html/2611.34051v1), 2026-11-25, §4.1 and §5.1, Table 2 (Hybrid Setting, Average). Nine-task zero-shot average scores: **49.91** for asymmetric GDN-2, **50.29** for decay clipping, **49.68** for shrinking erase-gate deviations, and **50.53** for symmetric erasure with decay-regulated residual writing. These are matched 20-layer, 3:1 hybrids with the same one-epoch 64K training recipe and final checkpoint step. This endpoint is general downstream accuracy, not RULER; the winning variant does not also win WikiText perplexity. The comparison uses one designated seed pair. The tied-scalar KDA row is outside the stipulated independent erase/write controls.
