# Reproduce the recommendation study

The [pre-training protocol](PROTOCOL.md) specifies the endpoints. The [selection lock](results/lock.json) records the input hashes and distinct finalists before the test run. All commands below run from `benchmark/` in a ModelGrove checkout.

## Audit the results offline

Use Python 3.12 with NumPy. The first command independently decodes each test hit mask, reconstructs the selected models and checks their scores against the individual refits. It recomputes the tables and intervals. No weights, original datasets, API keys or GPU are needed.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python analyze.py
python diagnostics.py
```

For the OpenEvolve replay and neural network tests, install the full environment below. Run the replay with a fixed hash seed because OpenEvolve samples from Python sets.

```bash
python3.12 -m venv .work/venv
source .work/venv/bin/activate
python -m pip install -r requirements.txt
PYTHONHASHSEED=0 python -m unittest -v test_benchmark.py
```

## Run the full experiment

Use a separate checkout for a new run. The script rewrites the result files. Use Linux, Git, curl, sha256sum and the Python environment above. The fitting pool uses fork. Set WORKERS to reduce concurrency. Inputs are downloaded to .work and verified against [SHA-256 digests](inputs.sha256). Review the upstream terms before downloading. Raw data and pretrained weights are not redistributed.

```bash
WORKERS=7 bash run.sh
```

The reference run used Python 3.12.16, PyTorch 2.6.0+cpu, Transformers 4.52.4, NumPy 2.5.5 and OpenEvolve 0.4.1 at the exact revision in requirements.txt. Replays use stored floating-point scores. Refitting on a different CPU or runtime may change rounding, ties and paths. Fresh runs regenerate hashes because per-fit durations change. For the original results, use the committed lock and data.

## Public inputs

| Dataset | Raw events | Eligible users | Items | Training pairs | Test positives | Items without titles |
|---|---:|---:|---:|---:|---:|---:|
| [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) | 100,000 | 943 | 1,682 | 93,732 | 2,148 | 0 |
| [Amazon Musical Instruments](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) | 10,261 | 811 | 900 | 3,228 | 1,112 | 4 |
| [Amazon Digital Music](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) | 64,706 | 4,788 | 3,568 | 42,949 | 5,367 | 898 |

GroupLens at the University of Minnesota collected MovieLens 100K. See F. Maxwell Harper and Joseph A. Konstan (2015), [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872). The [100K usage license](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt) permits research under specified conditions and requires separate permission to redistribute the dataset or use it commercially.

The Amazon inputs are the 2014 5-core review files and catalog metadata. See J. McAuley, C. Targett, J. Shi and A. van den Hengel (SIGIR 2015), [Image-Based Recommendations on Styles and Substitutes](https://cseweb.ucsd.edu/~jmcauley/pdfs/sigir15.pdf).

A rating counts as an event even if the rating is low. The target is the next set of interacted items. Repeated pairs retain their earliest timestamp. Tied timestamps form a group. Items within a historical group are ordered by item ID for truncation and sequence encoding. There is no within-group next-item supervision. Users need at least two training groups plus a validation group and a test group. Each training target uses a strictly earlier prefix. Missing titles use a shared unknown string. The model never receives user reviews or review summaries.

These are custom splits on real datasets. User-specific time cutoffs allow other users' later events in training. The candidate catalog and titles are transductive. Amazon eligibility removes many users with short timestamp histories, particularly in Musical Instruments. The two Amazon categories can share users. A global time split and a serving candidate set would answer different questions.

## Model programs

All models learn from fresh initialization using negative log likelihood over the catalog. The GR decoder directly outputs log probabilities. The other models use cross entropy on logits. Inputs keep the last 5 or 20 items. Short histories are masked. Prior items are removed from the evaluation list using the complete prefix. Training keeps the full softmax denominator. The optimizer is AdamW with default weight decay 0.01. The batch sampler has its own seed, so changing a layer does not change the sampled examples.

| Family | Base | Edit 3 | Edit 4 |
|---|---|---|---|
| GR | Predict a group and a conditional slot, then rank exact joint probabilities | Balanced semantic IDs from five median cuts on random projections of title vectors | GRU history encoder |
| SLM | Frozen [MiniLM-L6](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) title features, learned projection plus item IDs, dot-product scoring | Cosine scoring with temperature 0.1 | Two-layer GELU projection |
| DNN | Mean item history, GELU tower, separate output table | Tie input and output item weights | Residual normalized layer |

Read recipe IDs as five bits, with the least significant bit numbered zero. Bits 0 to 2 expand history to 20, enable 0.3 dropout and raise the learning rate from 0.003 to 0.01. Bits 3 and 4 are shown above. The GR model uses 32 possible first tokens, with invalid slots masked. It scores every legal two-token ID. The GRU, if enabled, reads the final valid hidden state. These are small controlled implementations. No upstream model checkpoint is used for GR or DNN. The SLM encoder stays frozen. MiniLM also supplies the optional semantic grouping and hybrid KB retrieval.

## How the harness works

[OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve/tree/45c483e456c2bff496af2b524965a3ca699ad94e) manages one island, a three-program elite archive, MAP-Elites cells, parent sampling and incumbent selection. The feature axes are score and active edit count. We use its Python ProgramDatabase API with a custom loop and cached evaluator. The default parallel controller and open-ended code rewriting are outside this test.

Each program is a constructor for one valid recipe. [Qwen2.5-Coder-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct) supplies a fixed edit prior for each task and context. Each prompt describes the same base model and five edits. Five cyclic permutations balance answer positions. The code reads the logits of the five single-letter answers at the assistant's first token. The model sees no experiment scores. Validation feedback influences parent selection through OpenEvolve. A fixed prior cannot learn from a failed proposal.

For the KB arm, ModelGrove retrieves three L2 playbooks from all eight graphs using hybrid search. L1 contributes to ranking. The prompt includes each action and its first evidence card's claim and limitation. The no-KB arm receives the same task and options without notes. The placebo receives cards from a query on index storage and latency. One loss card overlaps the GR and DNN retrievals, so the placebo is imperfect. Uniform mutation drops the prior. Uniform random search draws from all remaining recipes independent of parent.

All paths start with recipe 0. For the other 15 trials, the evolutionary arms sample a parent and consider unseen candidates at minimum Hamming distance. For a proposed child c from parent p, the log weight is the dot product of (bits(c) minus bits(p)) and the centered logit vector divided by 0.35. Common Gumbel noise, indexed by path, trial and candidate, randomizes the choice. This biases both adding and removing edits. The code queries the validation table only after choosing. Fitting every recipe once per seed makes counterfactual searches cheap and gives a common ceiling. Counting a trial means evaluating a three-seed recipe. Compute cost varies by recipe and prompt length.

## Scoring and uncertainty

Rank all unseen items. Use binary relevance, log base two discounts and the ideal top ten for each user's number of targets. Recall divides retrieved targets by all targets. Hit rate indicates at least one match. Average over users, paired fresh refits and search paths, then weight each model and dataset equally. No test result selects a recipe. The validation winner across all 32 is an exhaustive reference, never a test oracle.

AUBC is the arithmetic mean of the running best validation NDCG@10 through the specified trial, including the start. To reach 90%, a path must recover 90% of the validation gap from start to the exhaustive best in its cell. A miss costs one more than the budget. An already optimal start succeeds on trial one. The validation epoch curves use the fresh refits of the budget-eight selections. They are conditional on validation selection and do not establish faster gradient convergence for a fixed model.

The primary paired percentile intervals use 4,000 draws with a fixed validation grid. For discovery, resample the 32 paired path indices jointly across cells. For test NDCG, also resample five refit indices and users with replacement. Share the user draws across models and methods within each dataset. Path and refit indices are crossed. The intervals exclude variability in the original validation fits, retraining on new datasets, new prompts and encoders. Three datasets do not support precise population inference. Leave-one-dataset-out results check sensitivity. Model and cell contrasts are exploratory with no multiplicity correction.

An additional validation-only check uses 512 new path seeds per cell and prompting arm. It reports Monte Carlo standard errors of paired mean differences across paths with the fitness grid fixed. It has no role in test selection.

## Additional diagnostics

After measuring the main results, we ran [a restricted search](architecture.py) with fixed training settings. It uses the same parent policy, edit priors and validation scores. It removes unavailable recipes and starts each search at the corresponding training settings with all remaining bits off. The six slices per cell consist of two fixed learning rates and four learning-rate by dropout pairs. We average each type of slice equally over settings, cells and 512 common seeds. These are validation checks only. [Raw paths summarized by seed](results/architecture.csv.gz) contain the running mean and last incumbent score. The restricted search changes the space size, the fraction explored and the start.

[Edit effects](results/edits.csv) report the mean difference for switching each bit on across all 16 combinations of the remaining bits, and the single-edit change from the baseline. The probabilities are the softmax of the averaged rotation logits at the configured temperature. They correspond to the first mutation. [Changed decisions](results/decisions.csv) count different validation winners in paired paths.

The compressed hit files are [MovieLens](results/hits-ml100k.json.gz), [Instruments](results/hits-instruments.json.gz) and [Music](results/hits-music.json.gz). Each has a vector of target counts per eligible user, popularity hits and one vector for each model, recipe and seed. Bit zero represents rank one. No IDs or review text are included.

To regenerate the chart after recomputing the tables, run `python figure.py`. To rerun the exploratory restricted search from saved validation scores, use `PYTHONHASHSEED=0 python architecture.py` with the full environment.
