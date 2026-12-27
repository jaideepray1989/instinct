"""Replay recommendation logs, measure repository search, and simulate ranking tasks.

A replicate is a training seed in the logs, a complete repository in search,
or an independent data draw in the simulations. Alternatives always share it.
"""

import gzip
import hashlib
import json

import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import normalize

_REPOS = ("colbert", "onerec", "pygaggle", "rqvae", "splade")
ASSETS = (
    *(f"{repo}{suffix}.json" for repo in _REPOS for suffix in ("", "-queries")),
    "minilm.json.gz",
    "source-index.json.gz",
    "memory-grid.jsonl.gz",
    "memory-pilot.jsonl.gz",
    "memory-patio.jsonl.gz",
)
_SEEDS = (38, 430, 1957, 2004, 6619)


def _case(
    slug,
    domain,
    situation,
    constraints,
    baseline,
    variants,
    miss,
    notes,
    *,
    scores,
    protocol,
    metric,
    goal,
):
    # Each row is one paired experiment, in order baseline, A, B, ...
    values = np.asarray(scores, dtype=float)
    if (
        values.shape != (len(scores), len(variants) + 1)
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"Invalid measurements for {slug}")
    return {
        "slug": slug,
        "domain": domain,
        "situation": situation,
        "objective": goal,
        "constraints": constraints,
        "metric": metric,
        "higher": True,
        "protocol": protocol,
        "baseline": (baseline, values[:, 0].tolist()),
        "variants": [(*v, values[:, j].tolist()) for j, v in enumerate(variants, 1)],
        "miss": miss,
        "notes": notes,
    }


def _logged(assets):
    """Join recorded validation scores by dataset, model, recipe and seed."""
    logs = {}
    for name in ("grid", "pilot", "patio"):
        with gzip.open(assets / f"memory-{name}.jsonl.gz", "rt", encoding="utf8") as f:
            for row in map(json.loads, f):
                edit = row["config"]["recipe" if name == "grid" else "edit"]
                key = (name, row["dataset"], row["model"], edit, row["seed"])
                if (
                    key in logs
                    or row["metric"] != "ndcg@10"
                    or row["direction"] != "max"
                ):
                    raise ValueError(f"Unexpected logged trial {key}")
                logs[key] = row["score"]

    def recorded(name, dataset, *arms):
        seeds = (209, 331, 547) if name == "grid" else (4217, 6761, 8243)
        return {
            "scores": [
                [logs[name, dataset, m, edit, s] for m, edit in arms] for s in seeds
            ],
            "protocol": (
                f"Real logged validation, no retraining. modelgrove/assets/memory-{name}.jsonl.gz, "
                f"dataset {dataset}, (model, recipe or edit) in baseline then label order {arms}, "
                f"seeds {seeds}. Five training epochs. Rank unseen items across the catalog for "
                "each user's penultimate timestamp group. Final group reserved for test."
            ),
            "metric": "NDCG@10",
            "goal": "Maximize validation NDCG@10 averaged over three training seeds.",
        }

    yield _case(
        "starter",
        "Next-item ranker family",
        "A movie service averages the last five item embeddings and uses a GELU user tower with "
        "a separate linear score for every movie. Movie titles are available. Any rating counts as an event.",
        [
            "Use width 32, AdamW at 0.003, five epochs and the same five-event history.",
            "Score the full unseen catalog. Change the model family as a unit.",
        ],
        "Mean history, one GELU layer, independent output table",
        [
            (
                "Two-token item code",
                "Predict an ID-ordered group followed by a conditional slot from mean history.",
                "A flat item softmax or groups learned from text.",
                "Partition IDs into 32 groups, then combine group probabilities with slot probabilities within each group.",
            ),
            (
                "Shared title and ID tower",
                "Add a linear projection of frozen MiniLM titles to item IDs on both sides and use a mean-history dot product.",
                "A title-only model or title fusion just at inference.",
                "Represent each film by ID plus projected MiniLM text, then dot its vector with the average watched vector.",
            ),
        ],
        "Keep the ID-only tower but replace its average with attention pooling.",
        "MovieLens 100K. Parameter counts and access to title information differ. This compares full starter designs.",
        **recorded("grid", "ml100k", ("dnn", 0), ("gr", 0), ("slm", 0)),
    )

    yield _case(
        "tower",
        "Collaborative tower parameter allocation",
        "A musical equipment recommender averages five recent product IDs, applies a 32-wide GELU layer "
        "and scores items with an independent readout. Few product pairs repeat in the review histories.",
        [
            "Keep input features, pooling and the five-item window fixed.",
            "Use AdamW at 0.003 with the same minibatch and epoch budgets.",
        ],
        "Independent embedding and output matrices, one hidden layer",
        [
            (
                "Item weight tying",
                "Use the input embedding matrix as the output layer weights.",
                "Tie only the biases or initialize separate weights identically.",
                "Share one trainable parameter tensor for product lookup and scoring.",
            ),
            (
                "Residual tower",
                "Add a residual linear, GELU and layer normalization block after the hidden layer.",
                "Deepen the network without a skip connection.",
                "Add a normalized nonlinear transform of the user state back to that state before readout.",
            ),
        ],
        "Introduce a bottleneck factorization of the independent output matrix.",
        "Amazon Musical Instruments. The two architectural changes have opposite effects on parameter count. Seed orderings vary.",
        **recorded("grid", "instruments", ("dnn", 0), ("dnn", 8), ("dnn", 16)),
    )

    yield _case(
        "codes",
        "Generative retrieval architecture",
        "An instrument catalog is indexed by a balanced 32-way coarse code followed by an item slot in "
        "ID order. Averages of five recent item vectors feed both predictors. Users may review tools and accessories in sequence.",
        [
            "Keep the two-token factorization and full catalog scoring.",
            "Keep the history length, width 32 and AdamW learning rate 0.003.",
        ],
        "ID-order codes with mean history pooling",
        [
            (
                "Semantic grouping",
                "Assign balanced codes by title similarity instead of item ID order.",
                "Insert text vectors into the sequence encoder without changing the codes.",
                "Reorder the leaves by title semantics before assigning balanced coarse groups.",
            ),
            (
                "Gated recurrent summary",
                "Replace the mean with the last valid hidden state from a GRU.",
                "Use an LSTM, a moving average or a GRU in the decoder only.",
                "Run the purchases in order through a GRU and feed its final valid state to both heads.",
            ),
        ],
        "Use attention over the five item embeddings to construct the user state.",
        "Amazon Musical Instruments. A GRU also adds parameters. Balanced title groups depend on the catalog snapshot.",
        **recorded("grid", "instruments", ("gr", 0), ("gr", 8), ("gr", 16)),
    )

    yield _case(
        "text-head",
        "Text-aware matching geometry",
        "A movie retrieval model adds projected frozen title vectors to ID embeddings. The projection "
        "is linear. Candidate and mean history vectors share this table and are scored by inner product.",
        [
            "Keep frozen title features, ID lookup and the last five films.",
            "Keep width 32, AdamW at 0.003 and the training budget fixed.",
        ],
        "Single linear projection and dot product",
        [
            (
                "Nonlinear projection",
                "Use two linear layers separated by GELU to project the title.",
                "Apply the nonlinear transform only after pooling history.",
                "Give the shared title mapping a hidden GELU layer before adding the ID term.",
            ),
            (
                "Normalized softmax",
                "Use cosine of pooled history and candidate with temperature 0.1 at train and evaluation time.",
                "Normalize the title term alone or rescale logits only at serving.",
                "Train with unit user and item vectors and multiply their dot product by ten before softmax.",
            ),
        ],
        "Learn a scalar gate on the title contribution using the item frequency.",
        "MovieLens 100K. Normalizing vectors also changes training logit scale. This shares the text starter with the family comparison.",
        **recorded("grid", "ml100k", ("slm", 0), ("slm", 16), ("slm", 8)),
    )

    yield _case(
        "movie-prior",
        "Inference priors for film retrieval",
        "A two-token movie decoder predicts a group and slot from the last five ratings. You can "
        "adjust its joint log scores using training histories and counts before unseen movies are ranked.",
        [
            "Use the same MovieLens 1M decoder recipe trained at learning rate 0.01.",
            "Keep the five-item history and the full candidate set. No metadata.",
        ],
        "Unadjusted joint log scores",
        [
            (
                "Global log frequency",
                "Add 0.6 times log one plus the training count for each movie.",
                "Subtract popularity or use frequency only for sampling.",
                "Boost each output by 0.6 times log1p of its training frequency.",
            ),
            (
                "Directed pair votes",
                "Add twice log1p of the summed raw prefix-to-target counts from the last five items.",
                "Symmetric co-view counts or marginal normalization.",
                "Count how often each recent film preceded a candidate in training and add 2 log(1 + total count).",
            ),
            (
                "Balanced pair votes",
                "Divide each directed count by the geometric mean of one-plus endpoint frequencies and add twice log1p of 100 times the normalized sum.",
                "Sum raw counts first or use only the last three prefix items.",
                "Scale each transition vote by both ends' smoothed inverse square-root frequencies, sum over five movies and add 2 log(1 + 100 times that sum).",
            ),
        ],
        "Subtract the log count of each candidate to penalize blockbusters.",
        "This is a retrospective screen on validation users. The scale factor changes along with normalization.",
        **recorded(
            "pilot",
            "ml1m",
            ("gr", "lr"),
            ("gr", "pop"),
            ("gr", "pairs"),
            ("gr", "balanced"),
        ),
    )

    yield _case(
        "catalog",
        "Catalog metadata for garden product ranking",
        "A garden merchandise ranker adds normalized directed pair counts, title cosine and log "
        "popularity to a collaborative MLP. The last five products form the visible profile. "
        "Many catalog fields are incomplete and the model cannot be retrained.",
        [
            "Add one score from catalog metadata without using reviews as text.",
            "Keep the trained network, current score terms and candidate mask fixed.",
        ],
        "Mixed DNN score with titles, pairs and popularity",
        [
            (
                "Category path",
                "Add twice the share of recent items matching the full category path.",
                "Match only the root department or individual words.",
                "Award two points times the fraction of the prefix with exactly the candidate's category hierarchy.",
            ),
            (
                "Description centroid",
                "Add three times cosine to the recent centroid of centered, normalized MiniLM descriptions, using zeros for missing text.",
                "Replace the title channel or use lexical overlap.",
                "Keep title scores and add a weight-three cosine between the product and recent description vectors from frozen MiniLM, centered and normalized with empty rows zeroed.",
            ),
            (
                "Brand",
                "Add twice the fraction of recent products with the same nonempty normalized brand.",
                "Count missing brands as matches or train brand embeddings.",
                "Boost by two times the recent share of products made by that brand, skipping blank brands.",
            ),
        ],
        "Append the category to the title before encoding the title vectors again.",
        "Amazon Patio. Historical availability of these metadata snapshots is unknown. These are validation scores for the DNN only.",
        **recorded(
            "patio",
            "patio",
            ("dnn", "mixed"),
            ("dnn", "leaf"),
            ("dnn", "description"),
            ("dnn", "brand"),
        ),
    )


def _ndcg(relevant, scores, k=10):
    """Binary gain, ties broken by input column, masked scores contribute zero."""
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    hits = np.take_along_axis(relevant & np.isfinite(scores), order, axis=1)
    weights = 1 / np.log2(np.arange(k) + 2)
    ideal = np.cumsum(weights)[np.minimum(k, relevant.sum(axis=1)) - 1]
    if not relevant.any(axis=1).all():
        raise ValueError("No relevant candidate")
    return np.mean((hits @ weights) / ideal)


def _search_scores(assets):
    with gzip.open(assets / "source-index.json.gz", "rt", encoding="utf8") as f:
        source = json.load(f)
    with gzip.open(assets / "minilm.json.gz", "rt", encoding="utf8") as f:
        vectors = json.load(f)
    all_codes = np.vstack(
        [source[r]["rows"][k]["vec"] for r in _REPOS for k in sorted(source[r]["rows"])]
    )
    all_codes = normalize(all_codes)
    centers = normalize(all_codes.reshape(len(_REPOS), 14, -1).mean(axis=1))

    for i, repo in enumerate(_REPOS):
        path = assets / f"{repo}.json"
        graph = json.loads(path.read_text(encoding="utf8"))
        rows = source[repo]["rows"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != source[repo][
            "graph_digest"
        ] or set(rows) != set(graph["l2"]):
            raise ValueError(f"Source cache mismatch for {repo}")
        labels = json.loads(
            (assets / f"{repo}-queries.json").read_text(encoding="utf8")
        )
        queries = [q["query"] for q in labels]
        ids = sorted(rows)
        targets = np.array([[k in q["required"] for k in ids] for q in labels])
        books = [graph["l2"][k] for k in ids]
        cards = [
            [
                graph["evidence"][e["target"]]
                for e in graph["edges"]
                if e["relation"] == "supported_by" and e["source"] == k
            ]
            for k in ids
        ]
        parents = [
            " ".join(
                graph["l1"][e["source"]]["question"]
                for e in graph["edges"]
                if e["relation"] == "routes_to" and e["target"] == k
            )
            for k in ids
        ]

        def lex(docs, queries=queries, **kwargs):
            tfidf = TfidfVectorizer(**kwargs)
            doc_matrix = tfidf.fit_transform(docs)
            return (tfidf.transform(queries) @ doc_matrix.T).toarray()

        def score(*matrices, targets=targets):
            return [_ndcg(targets, np.where(m > 0, m, -np.inf), 3) for m in matrices]

        questions = [b["question"] for b in books]
        full = [
            " ".join(b[t] for t in ("question", "answer", "action", "check"))
            for b in books
        ]
        question_answer = [b["question"] + " " + b["answer"] for b in books]
        question_steps = [
            " ".join(b[t] for t in ("question", "action", "check")) for b in books
        ]
        code = [rows[k]["bag"] for k in ids]
        titles = [" ".join(c["title"] for c in group) for group in cards]
        claims = [" ".join(c["claim"] for c in group) for group in cards]
        paths = [
            " ".join(s["path"] for c in group for s in c["spans"]) for group in cards
        ]
        qvec = normalize(
            [vectors[hashlib.sha256(q.encode()).hexdigest()] for q in queries]
        )
        dvec = normalize([rows[k]["vec"] for k in ids])
        # Fixed 384 bits per document payload. Four-bit codes use a global step.
        int4 = np.clip(np.rint(dvec[:, :96] * 40), -8, 7)
        dense = qvec @ dvec.T
        sparse = lex(code)
        routes = lex(parents)
        ranks = [
            np.argsort(np.argsort(-s, kind="stable"), kind="stable") + 1
            for s in (dense, sparse)
        ]
        rrf = sum(
            np.where(s > 0, 1 / (10 + r), 0) for r, s in zip(ranks, (dense, sparse))
        )
        global_targets = np.zeros((len(labels), len(all_codes)), dtype=bool)
        global_targets[:, i * 14 : (i + 1) * 14] = targets
        pooled = qvec @ all_codes.T
        gate = qvec @ centers.T
        top = np.argsort(-gate, axis=1, kind="stable")
        adjacent = np.repeat(
            (top[:, :2, None] == np.arange(len(_REPOS))).any(axis=1), 14, axis=1
        )
        hard = np.where(
            np.repeat(top[:, :1] == np.arange(len(_REPOS)), 14, axis=1), pooled, -np.inf
        )
        yield {
            "fields": score(lex(questions), lex(question_answer), lex(question_steps)),
            "analyzer": score(
                lex(full),
                lex(full, stop_words="english"),
                lex(full, analyzer="char_wb", ngram_range=(3, 5)),
            ),
            "tf": score(sparse, lex(code, sublinear_tf=True), lex(code, binary=True)),
            "enrich": score(
                sparse,
                *(
                    lex([x + " " + y for x, y in zip(code, extra)])
                    for extra in (titles, paths, claims)
                ),
            ),
            "bits": score(
                qvec[:, :12]
                @ normalize(dvec[:, :12].astype(np.float32).astype(float)).T,
                qvec[:, :96] @ normalize(int4).T,
                qvec @ np.where(dvec >= 0, 1.0, -1.0).T,
            ),
            "fusion": score(
                dense,
                rrf,
                normalize(np.maximum(0, dense), norm="max")
                + normalize(sparse, norm="max"),
            ),
            "routing": score(
                routes, (routes + lex(questions)) / 2, (routes + lex(claims)) / 2
            ),
            "pool": [
                _ndcg(global_targets, m, 3)
                for m in (
                    hard,
                    pooled,
                    np.where(adjacent, pooled, -np.inf),
                    pooled + 0.5 * np.repeat(gate, 14, axis=1),
                )
            ],
        }


def _search(assets):
    rows = list(_search_scores(assets))

    def measured(name):
        return {
            "scores": [r[name] for r in rows],
            "metric": "NDCG@3",
            "goal": "Maximize mean binary NDCG@3, giving each repository equal weight.",
            "protocol": (
                "Real ModelGrove fixtures in modelgrove/assets. 100 issue titles and authored probes "
                f"from {', '.join(_REPOS)}, in order. Each required playbook earns binary gain. "
                "Within-repository experiments keep only positive scores. Pooling ranks all eligible "
                "documents. Ties use repository order then ID. TF-IDF uses scikit-learn defaults "
                "unless specified, fitted to the documents only. MiniLM uses cached vectors."
            ),
        }

    yield _case(
        "fields",
        "Playbook indexing fields",
        "Each repository has 14 playbooks. A TF-IDF cosine index of their short questions must "
        "answer technical support queries. There is room to add one section of each playbook.",
        [
            "Keep the tokenizer, IDF weighting and cosine scorer fixed.",
            "Use only the playbook's own fields. Return up to three hits.",
        ],
        "Index the question alone",
        [
            (
                "Explanation",
                "Append the answer to the question before vectorization.",
                "Append the validation steps or external documentation.",
                "Index the prompt together with the playbook's answer as one text.",
            ),
            (
                "Procedure",
                "Append both action and check fields to the question.",
                "Include the explanatory answer as well.",
                "Add the recommended operation and its verification instructions to the searchable question.",
            ),
        ],
        "Append only tokens from the linked source file paths.",
        "Field lengths vary. Gains can reflect new vocabulary or changed length normalization.",
        **measured("fields"),
    )

    yield _case(
        "analyzer",
        "Technical vocabulary matching",
        "Support queries mix natural language with short technical identifiers. A lowercase word "
        "TF-IDF index searches the question, answer, action and check of each playbook together.",
        [
            "Change only the text analyzer for documents and queries.",
            "Use cosine similarity. Do not add metadata or expand queries.",
        ],
        "Default word unigrams without a stop list",
        [
            (
                "Function-word filtering",
                "Remove the scikit-learn English stop words before computing word TF-IDF.",
                "Filter terms by corpus frequency or keep character features.",
                "Enable the built-in English stop list in the word analyzer.",
            ),
            (
                "Character fragments",
                "Use word-boundary character n-grams of lengths 3 through 5 in place of word features.",
                "Use bigrams of words or character n-grams across whitespace.",
                "Pad each word and vectorize its three-, four- and five-character windows.",
            ),
        ],
        "Split identifiers at underscores and case changes before word tokenization.",
        "Character features change the vocabulary size. Index memory is outside this score.",
        **measured("analyzer"),
    )

    yield _case(
        "tf",
        "Source term frequency saturation",
        "A code search tool ranks bags of tokens from linked source spans using TF-IDF cosine. "
        "A helper name can occur dozens of times in one implementation.",
        [
            "Keep source spans, the default word analyzer and smoothed inverse document frequency.",
            "Use one term-frequency transform on both queries and code.",
        ],
        "Linear term counts",
        [
            (
                "Sublinear TF",
                "Replace positive counts by one plus their natural log.",
                "Cap at one or apply the log to document frequency.",
                "Give repeated terms diminishing weight via 1 + ln(count) before IDF.",
            ),
            (
                "Boolean TF",
                "Use binary presence instead of counts before applying IDF.",
                "Remove IDF or use a logarithm.",
                "Count each observed token once per text while retaining its rarity weight.",
            ),
        ],
        "Take the square root of each term count before multiplying by IDF.",
        "The cache already tokenizes code. No inference about parsing or ordering follows from these bags.",
        **measured("tf"),
    )

    yield _case(
        "enrich",
        "Index augmentation for code search",
        "Each index row contains a bag of tokens from source spans. Natural-language queries often "
        "describe behavior without naming a function. Linked evidence records can supply one extra field.",
        [
            "Concatenate the new text with the code before fitting the word TF-IDF index.",
            "Use cosine scoring and leave the query unchanged.",
        ],
        "Source tokens only",
        [
            (
                "Evidence headings",
                "Append all linked evidence titles to the source text.",
                "Append the full evidence claims.",
                "Enrich each code row with the short headings of its evidence cards.",
            ),
            (
                "Repository paths",
                "Append the file path from each cited span.",
                "Index line numbers or extract more code from the file.",
                "Include the relative source paths of the citations as searchable text.",
            ),
            (
                "Evidence assertions",
                "Append each linked card's claim to the source text.",
                "Add only titles or constraints on the claims.",
                "Concatenate the linked statements of what the code does with its token bag.",
            ),
        ],
        "Add the question from the parent topic to each code document.",
        "Manually written cards can share language with authored queries. Claims and titles have different lengths.",
        **measured("enrich"),
    )

    yield _case(
        "bits",
        "Compressed code embeddings",
        "Source chunks and queries have 384-dimensional unit MiniLM embeddings. A document cache "
        "currently stores the first twelve coordinates as 32-bit floats, normalizing that slice for scoring.",
        [
            "Spend at most 384 payload bits per code vector. Use no per-vector side data.",
            "Keep full precision on the query side and rank by dot product. No fitting on relevance labels.",
        ],
        "First 12 dimensions at float32 storage precision",
        [
            (
                "Four-bit prefix",
                "Use the first 96 coordinates, round after multiplying by 40, clip to signed four-bit integers and normalize the decoded slice.",
                "Learn a separate scale per row or use the entire embedding.",
                "Quantize the first quarter with a shared step of 0.025 to integer codes -8 through 7, then score their unit direction.",
            ),
            (
                "Sign code",
                "Keep the sign of every embedding component and score against the full query vector.",
                "Rotate the features first or binarize the query too.",
                "Represent each of the 384 document coordinates with a single plus or minus bit, leaving query magnitudes intact.",
            ),
        ],
        "Fit a twelve-component PCA basis on the code vectors and store projected floats.",
        "This simulates payload constraints, not packing or latency. Cached decimal inputs and float64 arithmetic are used for scores.",
        **measured("bits"),
    )

    yield _case(
        "fusion",
        "Sparse and dense score fusion",
        "A source search service ranks code by MiniLM cosine. A second index provides word TF-IDF "
        "cosine with many zero scores. The service can combine the two lists before display.",
        [
            "Keep both indexes fixed and ignore nonpositive channel scores.",
            "Fuse at query time without training or labels.",
        ],
        "Dense cosine only",
        [
            (
                "Reciprocal ranks",
                "Sum reciprocal one-based ranks with offset ten over positive matches in both lists.",
                "Use raw score magnitudes or reciprocal rank without the offset.",
                "Give a hit at rank r a vote of 1/(10+r) from each matching channel and sum votes.",
            ),
            (
                "Peak scaling",
                "Divide each channel's positive scores by its query maximum, then sum with equal weights.",
                "Fuse unscaled scores or standardize by variance.",
                "Scale each list so its best hit receives one, preserving empty lists as zeros, then add.",
            ),
        ],
        "Use the geometric mean of the two positive cosine scores for each code hit.",
        "The candidate pool is small. The reciprocal offset has a large impact relative to list length.",
        **measured("fusion"),
    )

    yield _case(
        "routing",
        "Disambiguating playbooks within a topic",
        "An assistant represents each playbook by its parent topic questions, using TF-IDF cosine. "
        "Children of the same topic frequently tie. You have room for one separate child-level index.",
        [
            "Average the current route score and one new TF-IDF cosine with equal weight.",
            "Keep the routing links and all candidate playbooks.",
        ],
        "Parent questions alone",
        [
            (
                "Playbook questions",
                "Use the playbook's own question as the second indexed text.",
                "Add its answer or concatenate directly onto the parent.",
                "Build an independent question-only child index and average its score with the topic score.",
            ),
            (
                "Evidence claims",
                "Use the concatenated claims from the child's linked evidence cards in the second index.",
                "Use linked titles or source tokens alone.",
                "Retrieve against each child's supporting assertions and blend that cosine equally with the parent signal.",
            ),
        ],
        "Build the second index from the playbook's suggested action alone.",
        "The parent-only control is sensitive to tie order. The links are manually curated.",
        **measured("routing"),
    )

    yield _case(
        "pool",
        "Repository selection for pooled code search",
        "Five codebases share a support tool. It routes a query to the single closest repository "
        "by cosine to its normalized mean code vector, then ranks its 14 source chunks by MiniLM cosine.",
        [
            "Reuse the five centroids and existing 70 chunk vectors.",
            "Do not supply repository hints. Return exactly three results.",
        ],
        "Nearest centroid then within-repository ranking",
        [
            (
                "Global search",
                "Rank all 70 chunks by query similarity alone.",
                "Apply a repository-specific bonus or restrict the pool.",
                "Drop centroid routing and take the top three cosines over the entire code collection.",
            ),
            (
                "Two routes",
                "Take both nearest centroids and rank their combined chunks by cosine.",
                "Return separate quotas or mix in centroid scores.",
                "Search the 28 chunks from the two most similar codebases and merge on raw cosine.",
            ),
            (
                "Soft prior",
                "Rank every chunk by its cosine plus half the cosine of its repository centroid.",
                "Prune repositories before scoring or use an unweighted sum.",
                "Keep the global pool and give each hit a bonus of 0.5 times its repository's query affinity.",
            ),
        ],
        "Reserve one result from each of the nearest three repositories.",
        "Only the originating codebase has labeled positives. Other repositories may have useful unjudged answers.",
        **measured("pool"),
    )


def _compare(target, *scores):
    return [_ndcg(target, s) for s in scores]


def _top(scores, k):
    order = np.argsort(-scores, axis=1, kind="stable")
    return np.argsort(order, axis=1) < k


def _trend(rng):
    # Each row is a marketplace. The new mix persists for the evaluation day.
    old, new = rng.lognormal(size=(2, 100, 80))
    rates = np.where(np.arange(30)[:, None, None] < 24, old, new)
    days = rng.poisson(rates)
    future = rng.poisson(new)
    smooth = np.average(days, axis=0, weights=0.8 ** np.arange(29, -1, -1))
    return _compare(future > 3, days.sum(axis=0), days[-1], smooth)


def _transitions(rng):
    # Each state has a small set of likely successors and occasional resets.
    edges = rng.integers(0, 120, size=(120, 4))
    history = [rng.integers(0, 120, 1500)]
    for _ in range(5):
        next_id = edges[history[-1], rng.integers(0, 4, 1500)]
        history.append(
            np.where(rng.random(1500) < 0.2, rng.integers(0, 120, 1500), next_id)
        )
    counts = np.zeros((120, 120))
    np.add.at(counts, (np.concatenate(history[:-2]), np.concatenate(history[1:-1])), 1)
    q = history[-2]
    y = np.eye(120, dtype=bool)[history[-1]]
    return _compare(
        y, np.broadcast_to(counts.sum(0), y.shape), counts[q], (counts + counts.T)[q]
    )


def _drift(rng):
    centers = rng.normal(size=(2, 400, 12))
    items = normalize(rng.normal(size=(160, 12)))
    history = np.repeat(centers, [17, 3], axis=0) + rng.normal(0, 1.8, (20, 400, 12))
    target = _top(centers[1] @ items.T, 10)
    recent = np.average(history, axis=0, weights=0.6 ** np.arange(19, -1, -1))
    return _compare(
        target, *(h @ items.T for h in (history.mean(0), recent, history[-1]))
    )


def _actions(rng):
    users = rng.normal(size=(360, 10))
    products = normalize(rng.normal(size=(180, 10)))
    events = rng.choice([0, 1, 2], size=(360, 40), p=[0.8, 0.15, 0.05])
    strength = np.array([0.1, 0.7, 1])[events]
    vectors = users[:, None, :] * strength[:, :, None] + rng.normal(size=(360, 40, 10))
    target = _top(users @ products.T, 10)

    def profile(weights):
        return np.einsum("nh,nhd->nd", np.array(weights)[events], vectors) @ products.T

    return _compare(target, profile([1, 1, 1]), profile([0, 0, 1]), profile([1, 4, 8]))


def _exposure(rng):
    p = rng.beta(2, 12, size=(200, 140))
    exposures = rng.integers(20, 601, size=p.shape)
    clicks = rng.binomial(exposures, p)
    future = rng.binomial(500, p)
    return _compare(
        _top(future, 10), clicks, clicks / exposures, (clicks + 10) / (exposures + 70)
    )


def _neighbors(rng):
    user = rng.normal(size=(450, 5))
    item = normalize(rng.normal(size=(110, 5)))
    ratings = np.clip(
        3
        + rng.normal(size=(450, 1))
        + user @ item.T
        + rng.normal(0, 0.25, size=(450, 110)),
        1,
        5,
    )
    seen = rng.random(ratings.shape) < 0.4
    observed = ratings * seen
    target = _top(np.where(seen, -np.inf, ratings), 10)

    def predict(x):
        z = normalize(x)
        sim = np.maximum(0, z @ z.T)
        np.fill_diagonal(sim, 0)
        sim *= _top(sim, 30)
        return np.where(seen, -np.inf, (sim @ x) / np.maximum(sim @ seen, 1e-8))

    centered = [
        (observed - observed.sum(a, keepdims=True) / seen.sum(a, keepdims=True)) * seen
        for a in (1, 0)
    ]
    return _compare(target, predict(observed), *(predict(x) for x in centered))


def _cold(rng):
    metadata = rng.normal(size=(600, 18))
    latent = metadata @ rng.normal(size=(18, 12)) + rng.normal(size=(600, 12))
    users = rng.normal(size=(200, 12))
    old, new = metadata[:450], metadata[450:]
    warm = latent[:450]
    index = np.argsort(-(normalize(new) @ normalize(old).T), kind="stable")
    nearest = warm[index[:, 0]]
    neighbors = warm[index[:, :10]].mean(1)
    mapped = Ridge(alpha=10).fit(old, warm).predict(new)
    target = _top(users @ latent[450:].T, 10)
    return _compare(target, *(users @ x.T for x in (nearest, neighbors, mapped)))


def _late(rng):
    passages = normalize(rng.normal(size=(200 * 8, 32))).reshape(200, 8, 32)
    indices = rng.integers(0, 200, 360)
    spans = rng.random((360, 8)).argsort()[:, :3]
    query = passages[indices[:, None], spans] + rng.normal(0, 0.36, size=(360, 3, 32))
    query = normalize(query.reshape(-1, 32)).reshape(query.shape)
    sim = (query.reshape(-1, 32) @ passages.reshape(-1, 32).T).reshape(360, 3, 200, 8)
    target = np.eye(200, dtype=bool)[indices]
    mean = normalize(query.mean(1)) @ normalize(passages.mean(1)).T
    return _compare(target, mean, sim.max(3).sum(1), sim.max(axis=(1, 3)))


def _coverage(rng):
    # Shared category-level popularity shocks result in many near-duplicates.
    category = rng.integers(0, 24, size=360)
    utility = rng.normal(size=(280, 24))
    wanted = _top(utility, 5)
    scores = utility[:, category] + rng.normal(0, 0.4, size=(280, 360))

    def coverage(penalty):
        s = scores.copy()
        selected = np.zeros_like(wanted)
        row = np.arange(len(scores))
        for _ in range(10):
            j = s.argmax(1)
            picked = category[j]
            selected[row, picked] = True
            s[row, j] = -np.inf
            same = category == picked[:, None]
            if penalty is None:
                s[same] = -np.inf
            else:
                s -= penalty * same
        return (selected & wanted).sum(axis=1).mean() / 5

    return [coverage(c) for c in (0, 0.5, None)]


def _vectors(rng):
    # Candidate generation for exact top-10 cosine neighbors.
    docs = normalize(rng.normal(size=(800, 20)))
    queries = normalize(rng.normal(size=(240, 20)))
    pivots = normalize(rng.normal(size=(32, 20)))
    sims = queries @ docs.T
    entries = docs @ pivots.T
    lookup = queries @ pivots.T

    def probe(write, read):
        candidate = _top(lookup, read) @ _top(entries, write).T
        return np.where(candidate, sims, -np.inf)

    return _compare(_top(sims, 10), probe(1, 1), probe(2, 1), probe(1, 2))


def _cooccurrence(rng):
    # Small coherent baskets mixed with large, broadly sampled browsing sessions.
    groups = rng.permutation(180) // 15
    choice = rng.integers(0, 12, size=(750, 1))
    small = (groups == choice) & (rng.random((750, 180)) < 0.27)
    broad = rng.random((250, 180)) < rng.uniform(0.1, 0.45, size=(1, 180))
    x = np.vstack((small, broad)).astype(float)
    pairs = x.T @ x
    weighted = x.T @ (x / x.sum(1, keepdims=True).clip(min=1))
    cosine = normalize(x.T) @ normalize(x.T).T
    for m in (pairs, weighted, cosine):
        np.fill_diagonal(m, -np.inf)
    same = (groups[:, None] == groups) & ~np.eye(180, dtype=bool)
    return _compare(same, pairs, weighted, cosine)


def _features(rng):
    # Rerank offers for shoppers with known spending profiles.
    price = rng.uniform(0, 1, (800, 70))
    budget = rng.uniform(0, 1, (800, 1))
    quality = rng.normal(size=(800, 70))
    p = expit(quality - 6 * np.abs(price - budget))
    clicks = rng.binomial(1, p)
    features = [price, np.broadcast_to(budget, price.shape), quality]
    target = _top(p[600:], 10)

    def score(add):
        x = np.stack(features + add, axis=2)
        model = LogisticRegression(max_iter=200).fit(
            x[:600].reshape(-1, x.shape[2]), clicks[:600].ravel()
        )
        return model.decision_function(x[600:].reshape(-1, x.shape[2])).reshape(200, 70)

    return _compare(
        target, score([]), score([price * budget]), score([np.abs(price - budget)])
    )


def _negatives(rng):
    # Logits from two channels. Near-duplicates have good lexical scores only.
    n = 1600
    x = rng.normal(size=(n, 61, 2))
    x[:, :11, 0] += 4
    x[:, 0, 1] += 2
    train = x[:1200]
    target = np.broadcast_to(np.arange(11) == 0, (400, 11))

    def rank(j):
        negative = train[np.arange(1200)[:, None], j]
        feat = np.vstack((train[:, 0], negative.reshape(-1, 2)))
        y = np.arange(len(feat)) < 1200
        model = LogisticRegression().fit(feat, y)
        return model.decision_function(x[1200:, :11].reshape(-1, 2)).reshape(400, 11)

    sample = rng.random((1200, 60))
    uniform = sample.argsort(axis=1)[:, :4] + 1
    hard = np.argsort(-train[:, 1:, 0], axis=1)[:, :4] + 1
    easy = sample[:, 10:].argsort(axis=1)[:, :4] + 11
    return _compare(target, rank(easy), rank(hard), rank(uniform))


def _simulated():
    def simulate(fn, design, metric="NDCG@10"):
        return {
            "scores": [fn(np.random.default_rng(s)) for s in _SEEDS],
            "metric": metric,
            "protocol": (
                f"Synthetic simulation with paired NumPy seeds {_SEEDS}. {design} "
                "All alternatives see the same draw. Rank ties use ascending candidate index."
            ),
        }

    yield _case(
        "trend",
        "Nonstationary bestsellers",
        "A daily storefront orders 80 products per market by sales over the previous 30 days. "
        "Demand shifts across campaigns and daily counts are sparse. The goal is to surface products "
        "that will sell more than three units tomorrow.",
        [
            "Use only the 30 observed daily counts, without campaign dates.",
            "Apply a common rule to all products and markets.",
        ],
        "Total units over the full window",
        [
            (
                "Latest day",
                "Rank by yesterday's unit count alone.",
                "Combine several recent days or include longer-term counts.",
                "Discard all but the final day's sales before sorting products.",
            ),
            (
                "Exponential weighting",
                "Use a weighted average with a factor of 0.8 per day of age.",
                "A fixed recent window or linear age discount.",
                "Give yesterday weight one and multiply the weight by 0.8 for each additional day back.",
            ),
        ],
        "Rank by the median of the last seven daily counts.",
        "One abrupt shift favors methods that adapt to recent data. Tomorrow has the new demand regime.",
        goal="Maximize NDCG@10 against the products selling more than three units the next day.",
        **simulate(
            _trend,
            "100 markets, Poisson sales with lognormal rates redrawn after day 24. Binary target on independent day 31.",
        ),
    )

    yield _case(
        "flow",
        "Session continuation",
        "A next-click suggestion list uses global frequencies of page destinations. Sessions "
        "navigate a catalog of 120 pages with repeated paths and occasional jumps.",
        [
            "Use only the first five clicks of each session to collect counts.",
            "At prediction use at most the current page. Revisits are allowed.",
        ],
        "Global training destination counts",
        [
            (
                "Forward links",
                "Rank by observed one-step destination counts from the current page.",
                "Combine inbound and outbound counts or skip intermediate pages.",
                "Look up the row for the current page in a directed adjacent-click table.",
            ),
            (
                "Undirected links",
                "Add outgoing and incoming counts of adjacent page pairs.",
                "Keep only one direction or use session-level co-occurrence.",
                "Give every neighboring pair a vote in both directions, then read the current row.",
            ),
        ],
        "Give a vote to every pair of pages appearing anywhere in the same session.",
        "The walk has no intent state beyond the current page. This is a continuation task with shared sessions.",
        goal="Maximize NDCG@10 for the sixth click given the fifth click in each session.",
        **simulate(
            _transitions,
            "1,500 six-click sessions. Each step chooses one of four fixed successors or resets with probability 0.2. Predict the held-out sixth click.",
        ),
    )

    yield _case(
        "profile",
        "User intent drift",
        "A feed ranks candidates by dot product with the average of 20 chronological event vectors. "
        "Each event is noisy and users sometimes switch interests near the end of the session.",
        [
            "Do not retrain the item embeddings or change dot-product scoring.",
            "Use a fixed history weighting rule without switch annotations.",
        ],
        "Uniform mean over 20 events",
        [
            (
                "Geometric history",
                "Average the vectors with weight 0.6 raised to event age.",
                "An unweighted short window or a learned gate.",
                "Give each event 60% of the weight of its more recent neighbor and normalize.",
            ),
            (
                "Last action",
                "Use only the final event vector as the profile.",
                "Blend it with a longer summary.",
                "Discard the running mean and query directly with the most recent item.",
            ),
        ],
        "Use the componentwise median of all 20 history vectors.",
        "A fixed late change and Gaussian noise define this workload. The event weights are not transferable estimates.",
        goal="Maximize NDCG@10 for the ten items most aligned with each user’s current interest.",
        **simulate(
            _drift,
            "400 users, 160 items, 12 dimensions. Gaussian preference changes after 17 events with additive noise SD 1.8. Positives are the latent current top ten.",
        ),
    )

    yield _case(
        "signals",
        "Multi-action personalization",
        "A commerce feed sums item vectors from 40 past interactions per shopper and ranks unseen stock "
        "by dot product. Most interactions are views, with some saves and a few purchases.",
        [
            "Use only past action type and the existing vectors.",
            "Apply one fixed nonnegative scalar per action type. Do not change candidate scoring.",
        ],
        "All events receive unit weight",
        [
            (
                "Purchase filter",
                "Sum the item vectors only for purchases.",
                "Include views or saves at any positive weight.",
                "Keep bought items alone and give each of their vectors equal weight.",
            ),
            (
                "Graded feedback",
                "Use weights 1, 4 and 8 for views, saves and purchases.",
                "A purchase-only filter or learned action weights.",
                "Let one save count as four views and one purchase count as two saves.",
            ),
        ],
        "Average the three action-specific centroids with equal weight across action types.",
        "Event strength is part of the simulator. A zero purchase profile produces an index-order tie.",
        goal="Maximize NDCG@10 for the ten products most aligned with each shopper’s underlying preferences.",
        **simulate(
            _actions,
            "360 users with 80/15/5 percent action probabilities. Gaussian history vectors have preference multipliers 0.1/0.7/1 plus unit noise. Score latent top ten of 180 items.",
        ),
    )

    yield _case(
        "exposure",
        "Click-through estimation",
        "A dashboard sorts offers by total clicks despite different numbers of impressions. "
        "The next traffic window will give equal exposure to every offer within a market.",
        [
            "Use only aggregate clicks and impressions for each offer.",
            "Retain all candidates. Do not collect extra impressions.",
        ],
        "Order by raw click totals",
        [
            (
                "Empirical rate",
                "Divide observed clicks by impressions with no pseudocounts.",
                "Smooth with a prior or use a confidence bound.",
                "Use the observed fraction clicked for each offer, without regularization.",
            ),
            (
                "Prior smoothing",
                "Rank by (clicks + 10) divided by (impressions + 70).",
                "A raw ratio or a lower posterior quantile.",
                "Add a Beta(10,60) prior and order by the posterior mean click probability.",
            ),
        ],
        "Rank by the lower Wilson confidence bound on click rate.",
        "Traffic volume is independent of true rate. This does not address selection into exposure.",
        goal="Maximize NDCG@10 for the ten most clicked offers per market in the equal-traffic window.",
        **simulate(
            _exposure,
            "200 markets with 140 offers, Beta(2,12) probabilities, 20–600 impressions each. Positives are the ten largest click totals in a separate 500-impression window per offer.",
        ),
    )

    yield _case(
        "ratings",
        "Rating offsets in collaborative filtering",
        "A film recommender selects 30 users by positive cosine on observed stars with missing ratings "
        "filled by zero. It ranks unseen films by a similarity-weighted average among neighbors who rated "
        "each film. Some viewers use a narrow range near five stars.",
        [
            "Keep 30 neighbors, cosine and the per-film denominator.",
            "Change the observed rating representation before similarity and aggregation. Leave missing entries zero.",
        ],
        "Raw one-to-five ratings",
        [
            (
                "User residual",
                "Subtract each user's observed mean before similarity and score with those residuals.",
                "Change only the final prediction or subtract movie means.",
                "Center each viewer's rated entries on their personal average in both neighbor selection and scoring.",
            ),
            (
                "Item residual",
                "Subtract each film's observed mean before similarity and score residuals without adding it back.",
                "Center by viewer or restore movie popularity at scoring.",
                "Remove the mean for each movie column and use deviations throughout, including the final ranking.",
            ),
        ],
        "Standardize each viewer's observed ratings to zero mean and unit variance.",
        "Missingness is random and the simulation contains explicit user offsets. This scores ranking rather than star prediction error.",
        goal="Maximize NDCG@10 for each viewer’s ten highest-rated unseen films.",
        **simulate(
            _neighbors,
            "450 users, 110 films, five latent dimensions, Gaussian user offsets and clipped noisy ratings. Reveal 40% independently. Positives are each user's ten highest hidden ratings.",
        ),
    )

    yield _case(
        "cold",
        "Cold-start item factors",
        "A recommender has 12-dimensional collaborative factors for existing products. New products have "
        "only 18 metadata features. Each new item currently copies the factor of its closest warm item by metadata cosine.",
        [
            "Learn from warm items only. Keep user factors fixed.",
            "Rank only new items by dot product in the existing factor space.",
        ],
        "Nearest metadata neighbor",
        [
            (
                "Local average",
                "Average vectors of the ten nearest warm items by metadata cosine.",
                "Use a similarity-weighted mean or train a parametric map.",
                "Take the simple mean factor over the ten closest metadata matches.",
            ),
            (
                "Ridge map",
                "Fit multi-output linear ridge regression with alpha 10 from raw metadata to warm item vectors.",
                "Estimate scores directly per user or fit a nonlinear embedding.",
                "Regress the collaborative coordinates on the original features with an L2 penalty of ten and apply the map to new items.",
            ),
        ],
        "Interpolate the top ten warm factors with weights proportional to positive metadata cosine.",
        "The synthetic relationship is linear plus noise. The comparison does not cover domain shift between warm and cold items.",
        goal="Maximize NDCG@10 for the ten new products with highest true user affinity.",
        **simulate(
            _cold,
            "Train on 450 items, hold out 150. Random linear projection plus Gaussian residual generates factors. For 200 users label the true top ten cold items.",
        ),
    )

    yield _case(
        "late",
        "Token interaction for passage retrieval",
        "A retriever compares normalized mean vectors for three-token queries and eight-token passages. "
        "Only some passage tokens address the query, and each token already has a unit embedding.",
        [
            "Keep the 32-dimensional token encoder and return a single ranking.",
            "Score all 200 passages per query without training.",
        ],
        "Cosine of the mean query and passage vectors",
        [
            (
                "Per-query-token maxima",
                "For each query token take its best passage token dot product, then sum over the query.",
                "Use a single global maximum or reverse the direction of reduction.",
                "Let each query word vote with its strongest match anywhere in the passage and add all three votes.",
            ),
            (
                "Best pair",
                "Use the largest single cosine across all query and passage token pairs.",
                "Aggregate multiple token matches.",
                "Return the maximum entry of the entire interaction matrix as the passage score.",
            ),
        ],
        "For each passage token take its best query match, then add over passage positions.",
        "All three query terms originate in the relevant passage. Cost of storing and comparing tokens is excluded.",
        goal="Maximize NDCG@10 for finding the single relevant passage per query.",
        **simulate(
            _late,
            "360 queries from three distinct positions of a random target passage with independent Gaussian noise SD 0.36 followed by normalization. Only the generating passage is relevant.",
        ),
    )

    yield _case(
        "variety",
        "Category diversity in a recommendation slate",
        "A ten-slot storefront sorts by noisy relevance scores. Near-duplicates often occupy several "
        "slots. A shopper benefits from seeing at least one product from each of five preferred categories.",
        [
            "Use only candidate scores and category IDs. Never display an item twice.",
            "Fill ten slots greedily without changing the first item.",
        ],
        "Greedy ranking without a diversity adjustment",
        [
            (
                "Cumulative discount",
                "Subtract 0.5 from each remaining item's score whenever its category is selected.",
                "Apply the penalty once only or exclude all repeats.",
                "Lower each candidate by half a point per earlier slot occupied by its category.",
            ),
            (
                "Category exclusion",
                "Exclude a category from later slots after its first appearance.",
                "Penalize repeat categories but still permit repeats within the ten slots.",
                "Take the top item, remove every item in that category and repeat until ten categories appear.",
            ),
        ],
        "Apply a one-time discount of half a point to categories already represented, regardless of count.",
        "This utility rewards distinct categories only. It says nothing about conversion or the value of a second relevant item.",
        goal="Maximize the fraction of each shopper's five preferred categories covered in ten slots.",
        **simulate(
            _coverage,
            "280 shoppers, 360 products, 24 categories. Latent top five categories are relevant. Item scores include Gaussian noise SD 0.4.",
            "category recall@10",
        ),
    )

    yield _case(
        "probes",
        "Approximate vector candidate generation",
        "A cosine search index assigns each document to its closest unit pivot. Each query visits its "
        "nearest pivot and reranks retrieved documents by exact cosine. Some neighbors straddle cell boundaries.",
        [
            "Keep the 32 pivots and original embeddings fixed.",
            "At most double posting memberships or double queried cells. Deduplicate before scoring.",
        ],
        "One index cell per document and per query",
        [
            (
                "Index replication",
                "Assign each document to its two closest pivots, leaving one probe per query.",
                "Expand query probes or duplicate documents within one posting list.",
                "Write the document into its runner-up cell as well and keep search to the single closest list.",
            ),
            (
                "Two probes",
                "Query both nearest pivots while storing each document in one cell.",
                "Replicate documents in the index or select the second route by graph traversal.",
                "Read the pair of closest lists per request without changing assignments.",
            ),
        ],
        "Probe the nearest cell and its closest neighboring pivot measured from that cell center.",
        "Random pivots are not trained centroids. Replication and probing trade storage and reads differently.",
        goal="Maximize NDCG@10 against the exact ten nearest neighbors.",
        **simulate(
            _vectors,
            "800 documents and 240 queries drawn independently on a 20-D unit sphere with 32 random unit pivots. Positives come from exhaustive cosine search. Unretrieved slots earn zero.",
        ),
    )

    yield _case(
        "baskets",
        "Item similarity under broad browsing",
        "An item-to-item recommender ranks other products by how often they occur in the same session. "
        "The logs mix small focused baskets with long browsing sessions that touch many popular products.",
        [
            "Use binary session membership. Exclude the source product.",
            "Do not use taxonomy labels to construct the index.",
        ],
        "Raw shared session counts",
        [
            (
                "Inverse size",
                "Weight every pair contribution by the reciprocal of the number of items in its session.",
                "Normalize by product popularity or by the number of pairs.",
                "Give a co-visit in an n-item basket a vote of 1/n.",
            ),
            (
                "Incidence cosine",
                "Normalize the two item incidence columns to unit length before their dot product.",
                "Scale session rows or compute Jaccard overlap.",
                "Divide raw co-visit counts by the geometric mean of the two product frequencies.",
            ),
        ],
        "Rank by shared sessions divided by the number of sessions containing either product.",
        "The workload deliberately mixes broad and focused sessions. Group similarity is a proxy for recommendation usefulness.",
        goal="Maximize NDCG@10 for retrieving products in the same hidden category as the source.",
        **simulate(
            _cooccurrence,
            "180 products in 12 equal hidden groups. Build from 750 within-group baskets and 250 broad sessions with unequal exposure. For every product its 14 peers are relevant.",
        ),
    )

    yield _case(
        "price",
        "Contextual offer reranking",
        "A linear logistic model ranks offers using price, shopper budget and a quality score. "
        "Shoppers tend to consider offers in their own price segment, even when cheaper ones exist.",
        [
            "Add one scalar feature from price and budget without changing the estimator.",
            "Keep all 70 offers, the click labels and the existing three features.",
        ],
        "Additive logistic regression",
        [
            (
                "Cross term",
                "Add the product of price and budget.",
                "Use a distance, ratio or category match.",
                "Give the classifier a single multiplicative interaction between the two amounts.",
            ),
            (
                "Absolute gap",
                "Add the absolute difference between offer price and budget.",
                "A signed difference or distance on only the over-budget side.",
                "Feed the magnitude of the price deviation on either side of the shopper's budget.",
            ),
        ],
        "Add the positive part of price minus budget to capture overspending only.",
        "One feature matches the simulated response function directly. The hidden probabilities are for evaluation only.",
        goal="Maximize NDCG@10 for each shopper’s ten highest-probability offers.",
        **simulate(
            _features,
            "600 training and 200 separate evaluation shoppers. Uniform prices and budgets, Gaussian quality. Click logits equal quality minus six times absolute gap. Label the ten highest-probability offers per evaluation shopper.",
        ),
    )

    yield _case(
        "negatives",
        "Reranker training negatives",
        "Two signals measure lexical and semantic affinity. A logistic reranker trains on one relevant "
        "passage and four random background negatives per query. Deployment shortlists contain lexical "
        "lookalikes that rarely occur in the background pool.",
        [
            "Keep both features and the logistic model. Choose four distinct labeled negatives per training query.",
            "Training offers ten lexical competitors and fifty ordinary negatives per query. Do not change evaluation shortlists.",
        ],
        "Uniform draws from ordinary negatives only",
        [
            (
                "Highest lexical negatives",
                "Take the four largest lexical scores among all negatives.",
                "Random negatives from a predefined lexical pool or semantic hard mining.",
                "Sort all sixty nonrelevant examples by lexical match and train on the leading four.",
            ),
            (
                "Full uniform sampling",
                "Choose four uniformly without replacement from all sixty negatives.",
                "Enforce a quota of lexical examples or sample by rank.",
                "Merge the lexical competitors and background examples into one pool and draw four at random.",
            ),
        ],
        "Take exactly two random lexical competitors and two random background negatives per query.",
        "Lexical scores share the same distribution for positives and lexical competitors. Hard mining can create a new shift.",
        goal="Maximize NDCG@10 for finding the relevant passage within each eleven-item shortlist.",
        **simulate(
            _negatives,
            "1,200 train and 400 test queries with independent Gaussian features. Positives and ten competitors have lexical shift +4, positives alone have semantic shift +2. Rank those eleven candidates at test.",
        ),
    )


def generate(assets=None):
    if assets is not None:
        yield from _logged(assets)
        yield from _search(assets)
    yield from _simulated()
