# Edge SLM performance cases

## slm-p06 — Compact the same dense parent for phone CPU decoding

[MobileLLM-Flash, arXiv v2, 2026-04-27](https://arxiv.org/html/2603.15954v2), §§3.3, 4.1–4.2, Tables 5–6. In the 4K decode column, the 1.8B untied parent reaches **25.69 tok/s**, a tied 1.4B full-stack descendant reaches **34.01**, and the 650M descendant with a narrower 13-layer trunk and eight global-attention sites reaches **60.74**. All timings come from the same Galaxy S25 CPU, four threads, XNNPACK and W4A8 export regime. The nine-task pretrained means are 56.20%, 55.06% and 48.57%, respectively; the 350M descendant (95.55 tok/s, 45.46%) fails this case's 48% floor. This is a same-parent comparison of complete configurations at different model sizes, not matched quality or an isolated pruning effect. The cited version is retrospective.

## slm-p07 — Match a small convolution-heavy decoder's weight encoding to the deployment compiler

[How Weight Encoding Affects Language Model Placement and Performance on the Apple Neural Engine, arXiv v2, 2026-09-23](https://arxiv.org/html/2608.22110v2), §§3–5, Tables 2, 3 and 5. On the 27.943M q25 architecture with CPU+ANE permitted, dense FP16 takes **1.458 ms**, symmetric INT8 **0.770 ms**, and ternary linear weights exported as two-bit palette indices **0.638 ms**. Same M1, permission, fixed input, warm measurement and FP16 compute; the independently trained exports are matched in architecture and training volume, not learned weights. The dense artifact has no observed ANE traffic while both compressed exports do. This is an encoding-and-placement effect under an unchanged deployment policy. No stateful decode, cold-start or equal-language-quality claim.

## slm-p08 — Avoid redundant preparation in ternary CPU prefill

[RegLUT, arXiv v1, 2026-12-05](https://arxiv.org/html/2612.08817v1), §§4.5, 4.7, 5.3 and Fig. 7; [authors' pinned experiment log](https://github.com/oadtq/reglut/blob/5f2bc5351fb02aecdb2807e70358ff0adb47f38c/results/m1/share_summary.json), `cells` entries under `t6|N512`. Falcon3-1B, 512 prompt tokens and six M1 Pro threads: **383.175 tok/s** with neither sharing mode (`sh0`), **549.215** with activation quantization shared (`sh1`), **502.608** with lookup-table construction shared (`sh2`), and **704.714** with both (`rl`). This is a same-kernel, fixed-arithmetic ablation. The rates do not describe batch-one generation or account for one-time model repacking.

## slm-p09 — Pipeline shared projections of a looped decoder without changing its prediction policy

[LOON, arXiv v1, 2026-12-03](https://arxiv.org/html/2612.05572v1), §§3.2–3.4, 5.1–5.4 and Table 2's `Decode` column. With Ouro-1.4B on OnePlus 15, four-round greedy CopyLoop and Q4_0 weights, joint attention reaches **19.50 tok/s**, direct writes to a per-round native attention layout reach **22.41**, and adding projection weight preparation overlapped with matrix execution reaches **25.55**. These are cumulative configurations on one phone with fixed generation policy; the winning result does not identify the pipeline's standalone effect. The subsequent intermediate-readout optimization is outside this case.
