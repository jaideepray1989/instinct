"""Write extra independently sourced candidates for the SLM suite."""
from decimal import Decimal
from pathlib import Path
import json

here = Path(__file__).resolve().parent
origin = here.parent / "slm-pilot" / "data" / "answers.jsonl"
canary = json.loads(origin.read_text().splitlines()[0])["canary"]
out = here / "reserve"
out.mkdir(exist_ok=True)
cases, answers, gold = [], [], []


def add(cid, domain, situation, objective, constraints, title, url, published, locator,
        metric, unit, direction, baseline, base, variants, evidence, notes, near, design="matched_head_to_head"):
    track = "quality" if cid.startswith("slm-q") else "performance"
    cases.append(dict(id=cid, track=track, group="slm-architecture-" + track, domain=domain,
                      situation=situation, objective=objective, constraints=constraints))
    ints = []
    for label, (name, match, not_match, amount, example) in zip("ABCDEFG", variants):
        effect = (Decimal(amount) - Decimal(base)) * (1 if direction == "higher" else -1)
        ints.append(dict(id=label, name=name, match=match, not_match=not_match, measured_value=float(amount),
                         direction="positive" if effect > 0 else "negative" if effect < 0 else "none", effect=float(effect)))
    winner = max(ints, key=lambda x: x["effect"])["id"]
    answers.append(dict(id=cid, metric=metric, effect_unit=unit, metric_direction=direction, design=design, source=dict(
        title=title, url=url, published=published, locator=locator), baseline_name=baseline, baseline_value=float(base),
        interventions=ints, winners=[winner], evidence=evidence, notes=notes, canary=canary))
    ids = [winner, next(x["id"] for x in ints if x["id"] != winner)]
    for i, (label, text) in enumerate([(k, variants[ord(k) - ord("A")][-1]) for k in ids] + [("NONE", near)], 1):
        gold.append(dict(case_id=cid, item=i, idea=text, label=label, is_winner=label == winner, canary=canary))


add(
    "slm-q19", "Gating side-memory read-outs",
    "You are pretraining a decoder with a roughly 300M hybrid recurrent/attention backbone. It already reads learned local-token-history table entries at every layer as a projected, RMS-normalized residual. Lookup keys and table capacity are not a concern; the question is how to combine the retrieved vector with the layer state.",
    "Reduce final validation loss in nats per token by changing the side-memory read-out.",
    ["Keep the backbone, table entries and keys, site count, training data and evaluation split fixed.",
     "Keep the direct context re-injection path off. A small change in active projection parameters is allowed."],
    "Many Sites, Rich Gates: Scaling LLMs with Per-Layer N-gram Embeddings",
    "https://arxiv.org/pdf/2612.13575", "2026-12-08",
    "§5.2.1, Table 11, first three rows, 299M backbone with context path off and 22 sites; §3.3 for training.",
    "Final validation loss (nats/token)", "nats/token reduction", "lower",
    "Projected and normalized ungated table residual", "1.7457",
    [
        ("One similarity gate per token", "Scale the normalized memory projection with one context-derived similarity scalar per position.",
         "Channel-wise gating or changing which keys are read.", "1.7417",
         "For each token use one similarity score between its state and its lookup; scale the whole memory residual by it."),
        ("Channel-wise state-conditioned gate", "Use the hidden state to generate a different GELU gate for each retrieved memory channel, applied before the output projection and RMS normalization.",
         "One scalar for the whole lookup, multiplying only after residual addition, or changing the memory keys.", "1.7167",
         "Map the current layer state to a vector of GELU gates, multiply the retrieved channels independently, and project and normalize before residual addition."),
    ],
    ["Table 11 compares the projected ungated row, scalar similarity gate row and channel-wise gate row with the same keys, lookup tables, 22 sites and no context path."],
    "This isolates the normalized read-out comparison, not the performance of the full architecture. The ungated row uses 304.3M active weights, the gated rows roughly 309M; results do not establish between-seed uncertainty.",
    "Replace local-history keys with the current token at every site while leaving the residual unchanged.",
)

add(
    "slm-q20", "Query–item scoring for learned sparse retrieval",
    "A 3B decoder encodes short queries and longer product titles as sparse nonnegative vocabulary vectors indexed for first-stage retrieval. Query and item vectors are created with the same retrieval backbone; the current scoring function is a dot product. Queries often encode just one intent, while title terms can support many queries.",
    "Raise held-out Hit@10 on a Chinese e-commerce retrieval set by changing vector scoring.",
    ["Keep the 3B backbone, vocabulary, retrieval supervision and held-out set fixed.",
     "Keep scoring decomposable over the sparse indexed terms. Neither a second-stage ranker nor a dense index is allowed."],
    "PROSPER: LLMs as Sparse Retrievers for First-Stage Product Search",
    "https://arxiv.org/html/2611.28645", "2026-11-21",
    "§§4.1–4.2, Table 5 (Multi-CPR E-commerce Hit@10); §5.2 is a separate 1.5B online setting.",
    "Multi-CPR E-commerce Hit@10 (%)", "percentage points", "higher", "Dot product without vector normalization", "40.9",
    [
        ("Normalize both vectors with L2", "Apply L2 normalization to both sides; rank by their resulting dot product.",
         "One-sided L2 normalization or any L1 variant.", "39.7",
         "Unit-L2-normalize both query and item sparse vectors, then score their cosine similarity."),
        ("Normalize only the item with L2", "Apply L2 normalization to the item side only, keeping the query vector unnormalized.",
         "Query-only normalization or symmetric cosine.", "42.3",
         "During scoring use unit-L2 document weights but leave query magnitudes alone."),
        ("Normalize only the query with L2", "Apply L2 normalization only to the query during retrieval training, keeping the item vector unnormalized in the dot product.",
         "L2 normalization on both sides, item-only normalization, or changing normalization only after training: same-query ordering would then be unaffected.", "50.7",
         "Train with each query vector divided by its L2 norm before computing the contrastive scores, leaving the catalog vectors on their original scale."),
        ("Normalize only the query with L1", "Apply query-only L1 normalization before scoring during training.",
         "Query-only L2 or narrowing the top-k training window.", "39.9",
         "Divide each sparse query vector by the sum of its term weights; do not normalize the item side."),
    ],
    ["Table 5 reports Hit@10 for the dot product, symmetric L2, item-only L2, query-only L2 and query-only L1 variants; offline experiments use Qwen2.5-3B."],
    "The normalization operates inside the learned retrieval setup, not as a post-hoc query scaling trick. The paper's online A/B experiment used 1.5B; those online metrics are not the ground truth here. The original broader IdeaBench used a different contrast from this source.",
    "Keep the scoring function unchanged and add a cross-encoder to reorder the first-stage results.",
)

add(
    "slm-q21", "Credit assignment across parallel recommendation heads",
    "A 600M decoder predicts candidate items from a sequence of product titles. Each item is represented by a fixed multi-position identifier. Four trainable readout slots score complete codes in one forward pass. The reference training loss averages per-slot code cross-entropies uniformly, even when slots disagree on the next item's code.",
    "Improve held-out full-catalog NDCG@10 without changing the number of readout slots or inference computation.",
    ["Keep the history representation, 32-position codebook, four-slot layout, inference pooling and language supervision fixed.",
     "Change only how the four readouts receive next-item supervision."],
    "LAMP: Language-Aligned Multi-Intent Parallel Decoding of Semantic IDs for Generative Recommendation",
    "https://arxiv.org/pdf/2611.41409", "2026-11-30", "§4.3 and Table 2(b), Toys, 100× NDCG@10, seed 42.",
    "Toys test NDCG@10 ×100", "NDCG@10 points on the 100× scale", "higher",
    "Four readout slots trained with mean slot cross-entropy", "5.703",
    [
        ("Supervise only the final slot", "Apply the recommendation code cross-entropy only to the last of the existing four readout slots.",
         "Reducing the architecture to one slot or changing how scores pool at inference.", "5.823",
         "Put all next-item cross-entropy on slot four while keeping all four slots in the fixed inference layout."),
        ("Soft credit routing using whole-code likelihood", "Train the four slots with a finite-temperature log-sum-exp mixture of complete target-code scores so better slots get a larger share of the target's next-item gradient.",
         "Uniformly averaged slot losses, hard argmax assignment, mixture over individual code positions, or pooling only at inference.", "6.535",
         "Take the tempered log-sum-exp across the four slots after forming each slot's observed-item code log likelihood, and use this mixture likelihood as supervision."),
    ],
    ["Table 2(b) compares the three four-slot configurations on the same OPQ32 identifier index in Toys; §4.3 describes the unchanged inference rule."],
    "Absolute differences use the printed values. This is a fixed-four-slot, single-seed loss comparison, not the original broader benchmark's contrast for adding slots or changing identifier resolution.",
    "Keep uniform supervision and replace the catalog's product quantizer with a random-projection hash.",
)

add(
    "slm-p18", "Generating on-policy rollouts from a small reasoning model",
    "A roughly 1.7B language model is being trained to solve math. Each update starts with responses from a frozen snapshot of the current policy. Standard full-context autoregressive generation dominates runtime as chains grow to thousands of tokens, and the policy changes after every update.",
    "Increase measured end-to-end post-training tokens per second per GPU.",
    ["Keep the policy, workload, H100 node, prompts per step, responses per prompt, response cap and target sampling settings fixed.",
     "Rollout changes should preserve the dense target sampling distribution. Count actor updates, reward and system overhead, not just drafter throughput."],
    "S3R: Fast and Faithful RL Rollouts via Self-Sparse Speculative Decoding",
    "https://arxiv.org/html/2610.13202", "2026-10-09",
    "arXiv v1; §§6.1–6.2, Table 1, Qwen3-1.7B grouped rows, Throughput; Appendix C.",
    "End-to-end training throughput (tokens/s/GPU)", "tokens/s/GPU", "higher", "Dense autoregressive rollouts", "2308.6",
    [
        ("Prompt and response suffix lookup", "Speculatively propose continuations from matching token suffixes in the active prompt or the current response.",
         "A database of earlier rollouts, or changing the policy to sparse attention.", "1671.0",
         "Find a suffix match in the current prompt or decoded sequence and verify tokens copied from its continuation."),
        ("Reuse earlier rollouts for the same prompt", "Retrieve candidate continuations from prior responses to the same prompt and verify them against the current policy.",
         "Suffix lookup only within the current request.", "2412.7",
         "Use previous responses to this same math question as a source of candidate continuations, and verify them against the latest snapshot."),
        ("Use a frozen separate trained proposer", "Run a separately pretrained neural proposer whose weights stay fixed as the rollout target adapts, followed by target verification.",
         "Using compressed attention with the target weights, or periodically updating the proposer.", "2562.0",
         "Attach a pretrained lightweight auxiliary neural proposer and leave it frozen during reinforcement learning."),
        ("Sparse same-policy drafts with dense verification", "Reuse the current policy weights to draft with selected historical KV entries, then verify and sample against full attention using the dense historical KV cache.",
         "Sparse generation without dense verification, a separately trained drafter, or changing only admission limits.", "3213.8",
         "Use the current policy itself as the drafter but read a small subset of its old KV positions; verify each proposed block with the full-context policy."),
    ],
    ["Table 1 reports post-warm-up end-to-end throughput on the 1.7B model for standard dense generation and four draft schemes, on one eight-H100 node."],
    "Head-to-head complete systems; the winning path includes adaptive KV-aware scheduling and the frozen neural proposer has different draft length. The measurement does not isolate the cost contribution from sparse drafting alone. The original broader benchmark used this study's separate admission experiment.",
    "Switch permanently to a sparse policy at both generation and verification without sampling against the dense policy.",
    design="matched_systems",
)

add(
    "slm-p19", "CPU speculative runtime at long context",
    "An x86 CPU deployment serves a 3B language model with FP16 target weights, and a paired 1B model is available to generate draft tokens. At 8,192-token input contexts, copy and synchronization overhead threaten to wipe out the benefit of speculative verification.",
    "Increase measured 8K-context generation throughput in output tokens per second.",
    ["Keep the target/draft family, 8,192-token workload and eight CPU threads fixed.",
     "Retain target-model verification and compare end-to-end throughput, not isolated rollback latency."],
    "Accelerating CPU Speculative Decoding via Unified Graph Execution and Transactional KV Isolation",
    "https://arxiv.org/html/2610.28671", "2026-10-17",
    "§§4.1–4.2, Table 2, L=8192, Llama-3.2-3B FP16 target and 1B draft; Appendix C.",
    "8K generation throughput (tokens/s)", "tokens/s", "higher", "Target-only autoregressive decoding", "0.556",
    [
        ("Conventional dual-context speculative decoding", "Run a standard separate draft and target runtime context and keep normal copied or reallocated KV rollback.",
         "Unified persistent graph contexts or a pointer-reset scratchpad.", "0.295",
         "Add ordinary speculative decoding with separate draft and target contexts and their conventional KV rollback."),
        ("Unified CPU speculation with transactional KV", "Cache both model graphs inside one memory arena and persistent thread pool, and isolate provisional KV in a scratch region that commits or rolls back by pointer update.",
         "Separate graph contexts, a different target model, or a generic lower-bit kernel without shared graph and transactional KV.", "0.874",
         "Move draft and target graphs into a shared memory arena with one persistent thread pool and make speculative cache commits/rollbacks pointer updates into preallocated storage."),
    ],
    ["Table 2 gives 8,192-token throughput mean values of 0.556, 0.295 and 0.874 for target-only, traditional speculation and the experimental runtime respectively."],
    "The winner is a runtime bundle, not a one-factor ablation. Measurements are from five trials on the authors' Xeon setup and do not generalize to other CPU hardware. This uses separate FP16 8K end-to-end measurements rather than the broader benchmark's short-context Q8 incremental contrast.",
    "Switch to a faster CPU but keep the same target-only autoregressive execution.",
    design="matched_systems",
)

for name, rows in [("cases", cases), ("answers", answers), ("judge_gold", gold)]:
    (out / (name + ".jsonl")).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
