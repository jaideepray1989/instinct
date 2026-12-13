You are optimizing a real next-item recommender. Read brief1.md before coding and brief2.md after scoring wave 1. Develop the strongest generalizable reranking function for each task. Maximize mean validation NDCG@10 at a fixed budget with strong early progress. Test results will be computed separately. All available inputs and training are identical across researchers.

Targets are Amazon Musical Instruments ("instruments", 900 items, 811 validation users) and Amazon Digital Music ("music", 3568 items, 4788 validation users). Given earlier review history, predict distinct items reviewed on the next review date. Score the full catalog excluding seen items. Tied review timestamps are grouped. Each domain has three families. "gr" is a two-token decoder, "slm" uses a learned projection of frozen title vectors and "dnn" is a neural collaborative MLP. Each uses the same fixed five-epoch training process. Start from an existing hybrid. You can change how the provided signals are transformed, weighted, gated or combined, per task. Retain a nonzero learned contribution. No new data, fitting or gradient updates.

Create wave1.py and run ./run 1 to see scores of your first three proposals. Only after seeing them write wave2.py and run ./run 2 for three further proposals. You must do both waves. The evaluator automatically selects the best single validation score for each task across all six proposals and the starting model. First wins ties. An invalid score consumes a slot. Do not edit a submitted wave. Each wave must be self-contained with only torch and/or math imports. Each implements

    import torch
    def score(trial, domain, family, f):
        # trial = 1,2,3 for wave 1, then 4,5,6 for wave 2
        return f["base"] + 0.5 * f["category"]  # example syntax only

Return full float logits [B,N]. Each f value is float32 [batch,items]. All are read-only. No need to train. The same program is used at refit. Use vectorized deterministic torch operations over each row independently. No loops over users/items, batch statistics, in-place changes to inputs, randomization, I/O or global caches. Torch tensors are on CPU. Rowwise statistics across candidates are fine. Scores must be finite everywhere. No manual masking. The runner masks seen items.

* neural = unadjusted network logits. base = neural + 2*forward + 5*title + 0.3*pop.
* title, desc = cosine similarity between mean of the last five product text vectors and each candidate. Frozen MiniLM. title_c and desc_c center each vector table over its observed catalog before normalizing and computing cosines. Missing descriptions have zero vectors. There are 695 descriptions on Instruments and 2470 on Music. Missing titles share a placeholder.
* category and brand = fraction of last five products matching a candidate's full category path or nonempty brand. Brand exists for 794 Instruments and 429 Music products.
* forward = log1p(100 times sum of normalized training pair counts from latest five products to candidate). Normalize by geometric mean of training counts plus one. recent uses three products at both training and scoring. reverse uses transposed five-product counts.
* same_day and graph = log1p(100 times summed normalized training edges from latest five items). same_day uses undirected same-date co-reviews. graph uses shared reviewers with inverse degree weighting.
* decay = title with 90-day half-life at latest observed event. pop = log1p(item training count). length = number of valid items in the five-item prefix.

For each wave N write planN.json before scoring. Choose the main idea of one designated trial per task. The two other trials are free to explore independently. You can use one entry for all six cells with "*" or override it per task using "music/gr", "music/slm", "music/dnn", "instruments/gr", "instruments/slm", "instruments/dnn". Use absolute trial numbers 1 to 3 then 4 to 6. Each entry needs a choice (see brief), a reason and validation check. Example format for abstaining from a specific focus (still implement all trials):
{"*":{"trial":1,"choice":null,"why":"No single idea fits the proposed joint change.","check":"Compare all six validation scores to the starter."}}
Use a non-null choice when applicable. The runner validates the plan before scoring. Correct formatting errors and retry if necessary. Never modify scored plans or programs. Do not include sources or trials you did not use.

Work only in the assigned directory. Use only ./run for scoring. Never inspect the runner, parent or sibling files, other experiments or network. Do not contact other agents or use git. Save a short notes.md describing which evidence informed your changes and what validation showed. No need to ask for permission. Work efficiently.
