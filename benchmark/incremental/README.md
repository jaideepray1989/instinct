# Does the Patio expansion help GPT develop better recommenders?

**Keep the original KB for this task.** With the same six attempts, agents using the expanded KB produced rerankers with **4.25% lower held-out NDCG@10**. All nine matched pairs favored the original KB when averaged over six tasks and five fresh training seeds. The expansion also slowed early progress.

| Measure | Original KB | Expanded KB | Relative change |
|---|---:|---:|---:|
| **Test NDCG@10 after six attempts** | **0.07441** | **0.07124** | **−4.25%** |
| Test NDCG@10 after three attempts | 0.07142 | 0.06929 | −2.98% |
| Mean best validation NDCG@10 over attempts 1 to 6 | 0.08294 | 0.07873 | −5.07% |
| Test Recall@10 after six attempts | 13.10% | 12.68% | −3.21% |
| Test hit rate@10 after six attempts | 14.59% | 14.16% | −2.96% |

NDCG@10 rewards correct products near the top of the first ten results. The primary change was **−0.00316** in absolute NDCG@10. The 95% bootstrap interval was **[−0.00440, −0.00199]** across agent pairs. A broader sensitivity analysis resampling pairs, refit seeds and users within each domain gave **[−0.00503, −0.00132]**. Both intervals use 10,000 draws. The exact two-sided paired sign-flip test gave **p = 0.0039** (2 of 512 sign patterns).

The independent unit is the agent pair. We averaged equally across tasks and seeds within each session before comparing pairs. Relative changes use the difference of means divided by the original mean. Only the six-attempt test NDCG@10 endpoint was primary. All other results are descriptive. See [pair scores](results/pairs.csv) and [full estimates](results/summary.json).

## What changed

Each of 18 fresh native GPT coding sessions received the same [task](TASK.md), [instructions](PROMPT.txt) and one retrieved packet. Sessions had no parent conversation history. Each pair shared its validation seed, feature tensors, trained models, feedback schedule and scoring budget. The [assignment](results/assignment.json) used shuffled session IDs. Sessions worked in separate folders on a shared host with isolation by instruction.

| Corpus or retrieval step | [Original packet](results/original.md) | [Expanded packet](results/expanded.md) |
|---|---|---|
| Available implementation evidence | Eight existing graphs | Same eight plus [Patio evidence from six papers and six repositories](../patio/knowledge/README.md) |
| Available experiment memory | 162 MovieLens 1M and Patio pilot observations | Same 162 plus 108 Patio validation observations |
| Retrieved L2 implementation guides | Eight original guides | Eight Patio guides |
| Retrieved comparisons | Twelve pilot comparisons | Three of the same pilot comparisons and nine new Patio comparisons |
| Common reference scores | Four | Same four |

[Retrieval](provision.py) used the same query, lexical index, ranking procedure and number of slots. Packet lengths differed (5,769 and 5,155 bytes). All eight guides and nine of twelve comparisons changed. This measures the combined effect of the corpus expansion and the evidence it displaced at a fixed retrieval budget. It cannot separate the value of the papers, repositories, retrieval ranking and experiment memory.

## Where the difference appeared

The shared starting validation score was 0.06953. After the first proposal, mean best validation NDCG@10 was 0.08058 with the original KB and 0.07315 with the expansion. The original KB after three attempts (0.08238) still beat the expanded KB after six (0.08128). The same ordering held on test across both domains and all three model families at six attempts.

| Held-out NDCG@10 at six attempts | Original KB | Expanded KB | Relative change |
|---|---:|---:|---:|
| Musical Instruments | 0.05062 | 0.04919 | −2.82% |
| Digital Music | 0.09820 | 0.09329 | −4.99% |
| GR, two-token decoder | 0.07438 | 0.07164 | −3.69% |
| SLM, learned projection of frozen title vectors | 0.07446 | 0.07146 | −4.04% |
| DNN, collaborative MLP | 0.07438 | 0.07063 | −5.03% |

**Exploratory code check.** All 18 agents used centered descriptions in their first proposal. Seven of nine expanded-KB agents used the exact weight of 3 from Patio across all tasks. Zero original-KB agents did. Only two expanded-KB agents used the shared-reviewer graph across all tasks in their first proposal, compared with all nine original-KB agents. By the final selection, all 18 used the graph and none retained that exact description weight across all tasks.

[The diagnostic](behavior.py) checks how scores change when an input is set to zero on the first 64 validation rows per task. It compares logits with an absolute tolerance of 0.0001. [Per-task flags](results/behavior.csv) and [session counts](results/behavior.json) describe the submitted code. This pattern is consistent with agents initially following Patio's specific recipe. The experiment cannot establish which choice caused the final gap. The first three proposals were submitted together, so the first proposal is an ordering diagnostic.

## Scope and controls

* The [2014 Amazon five-core data](https://snap.stanford.edu/data/amazon/productGraph/) supplied 811 Musical Instruments users (900 products) and 4,788 Digital Music users (3,568 products). The last two review dates per user supplied validation and test. All items from the same date stayed together. Evaluation ranked the full catalog with previously seen products masked.
* Both target domains were excluded from the packets and memory, along with prior agent programs and test scores. Benchmark authors had previously used these domains. The uncertainty intervals condition on these two domains, one temporal split, one query and the native GPT sessions available for this run. They do not measure variation across new domains or model versions.
* Each agent wrote three deterministic PyTorch proposals per task, saw validation scores and wrote three more. The same trained network, normalized item transitions, title and popularity starter, and optional signals including descriptions were available in both arms. Agents controlled the reranking formula. Training stayed fixed at five epochs. This measures progress per proposal in a reranking search. It does not measure optimizer convergence, full architecture search, a KB-free condition or direct gains on Patio.
* The [plan and packets](https://github.com/jaideepray1989/modelgrove/commit/9cd536c9b525566bba2fb5fbb409ce55634ee07e) preceded the agent runs. We [locked the programs and validation winners](https://github.com/jaideepray1989/modelgrove/commit/456c045c2e02cd66c535b8e29a718bfdacb4d65e) before test scoring. Selection kept the highest validation score per task, including the starter, with ties going to the earliest trial. All 648 task-level proposals succeeded. The 108 starting scores matched within pairs. All 756 validation records replayed with zero absolute error.
* Both checkpoints were evaluated on the same five fresh refits per task. The ten compressed hit archives contain the count of relevant products per user and rank bit masks for the selected models. Bit zero is rank one. The archives omit user identifiers, raw reviews and item names. [Audit hashes](results/audit.json) link those files to the [selection](results/selection.json).

## Reproduce the comparison

From the repository root, use Python 3.12 and NumPy from the [benchmark environment](../requirements.txt). The offline analysis needs no data downloads, Torch, API key or agent calls. The tests independently decode the primary metric from the hit masks and check the stored estimates, assignments, selections and packets.

```bash
cd benchmark/incremental
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest test_incremental -v
python analyze.py
```

For a full CPU replay of the archived [programs](programs), use a fresh disposable checkout on Linux with PyTorch, NumPy, transformers, accelerate and safetensors from the same environment. The shared fetch script also downloads assets used by other benchmarks. The commands preserve the published results in the disposable checkout before writing the new outputs. The scripts refuse to overwrite an existing test archive.

```bash
cd benchmark
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
bash fetch.sh
python prepare.py
git diff --exit-code -- results/datasets.json
cd incremental
python packs.py
python matrix.py val
cmp .work/val.json results/validation_inputs.json
python refit.py val
python behavior.py
python matrix.py test
cmp .work/test.json results/test_inputs.json
mkdir .work/published
mv results/hits-*.npz results/audit.json .work/published/
python refit.py test
python -m unittest test_incremental -v
python analyze.py
```

Input checksums can vary across numerical environments. Stop on a mismatch before comparing the results. A fresh set of GPT sessions would be a new experiment. The archived programs and scores support deterministic replay of the decisions made in this experiment.
