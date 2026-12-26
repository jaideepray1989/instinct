# Small decoders: context and readout quality

## slm-q15 — Where to apply rotary positions

- **Primary:** Enouen and Galhotra, [*Shifting Mechanisms: How Positional Encoding Choice Shapes In-Context Retrieval*](https://arxiv.org/html/2609.38530v1), 2026-09-29, Table 4 (32K, Overall), Appendix A.3/A.5 and Table 8.
- **Published scores:** 43.3 all-global RoPE; 45.7 alternating 128-token local and global RoPE; **53.9** same alternation, RoPE only in the local layers. Computed gains: +2.4 and +10.6 points.
- **Comparison:** 665M checkpoints, matched initial 16K stage and 32K continuation, 500 RULER items per task. The September authors evaluated these checkpoints themselves; the architecture and original checkpoints were already in [Qiao et al.](https://arxiv.org/abs/2606.15378) in June (retrospective provenance). The aggregate gain does not extend to discriminating closely competing keys (Table 5), and dropping global RoPE is isolated only within the alternating pattern.

## slm-q16 — Preserve evidence outside the recurrent state

- **Primary:** Li et al., [*History Replays Itself: Unleashing Long-Context Capability in Linear Attention*](https://arxiv.org/html/2610.15715), 2026-10-11, Table 4 (RULER @ 1M, both reader columns), §6.3 and Appendix C.
- **Published scores:** 1.7% plain frozen; 1.7% adaptation alone; 58.4% native sparse archive/replay with adapted readout; **59.8%** frozen archive/replay. Computed gains: 0.0, +56.7 and +58.1 pp, respectively.
- **Comparison:** Same 1.3B Gated DeltaNet checkpoint and six synthetic retrieval tasks, 100 fixed items per task. Both replay arms replay at most one note; the two adapter runs use matching adaptation data and budget. The close replay-arm ranking is only a point estimate and does not hold across all tasks. The higher headline number uses a different replay count.

## slm-q17 — Reuse latent computation across adjacent tokens

- **Primary:** Hao et al., [*Dual-Slot: From Serial Loops to Parallel Slots in Language Models*](https://arxiv.org/html/2610.25086v1), 2026-10-18, Table 3 (1B, Pile PPL), §3, §4.3, and Appendix A.
- **Published perplexities:** 7.25 single-pass dense; 7.06 two-stage staggered loop; **7.00** paired latent and prediction slots using the preceding latent output. Computed reductions: 0.19 and 0.25 perplexity points.
- **Comparison:** Approximately 202B tokens and 2,048-token sequences in the dense 1B comparison; single-pass and paired variants have identical physical parameter counts. The staggered comparator is retrained at matched nominal scale and budget. Internal compute differs; the narrow quality lead is not established across independent training seeds.

## slm-q18 — Read spatial information out of a frozen small language decoder

- **Primary:** Khalid and Arif, [*Small Vision-Language Models See More Than They Say: Label-Free Self-Teaching from Their Own Attention*](https://arxiv.org/pdf/2612.08398), 2026-12-04, Table 1 (Qwen3.5-2B, CV-Bench Relation), Table 3 (in-domain) and Appendix A Table A2 (label-free letter correction).
- **Published accuracies:** 77.7% frozen; 87.5% pseudo-labeled letter offsets; 90.6% label-free rank-8 LoRA; **91.8%** attention-supervised hidden vector at the decoder answer slot. Computed gains from displayed cells: +9.8, +12.9 and +14.1 pp.
- **Comparison:** One 2B multimodal checkpoint, 650 relation items scored by letter likelihood across five folds, with no gold labels used by the selected arms for fitting or selection. Calibration sees all non-test pseudo-labels, while the slot uses a held-out pseudo-labeled validation slice. Parameter budgets are unequal and the lead over label-free LoRA is a point estimate. This concerns the decoder's readout of named-object relations, not the vision tower or open-ended generation.
