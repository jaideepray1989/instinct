"""Single-thread CPU microbenchmarks with correctness checks before timing."""

import gzip
import json
from heapq import nlargest
from time import process_time_ns

import numpy as np
from scipy import ndimage, sparse
from scipy.spatial.distance import cdist
from sklearn.datasets import load_digits
from sklearn.tree import DecisionTreeClassifier

ASSETS = ("minilm.json.gz",)
ROUNDS = 9


def measure(functions):
    outputs = [fn() for fn in functions]
    for other in outputs[1:]:
        np.testing.assert_allclose(outputs[0], other, rtol=1e-8, atol=1e-9)
    # Calibrate each batch separately so even a fast kernel spans many timer ticks.
    loops = []
    for fn in functions:
        start = process_time_ns()
        for _ in range(3):
            fn()
        loops.append(max(1, min(10000, 12000000 // max(1, process_time_ns() - start))))
    times = [[] for fn in functions]
    for r in range(ROUNDS):
        for i in range(len(functions)):
            j = (i + r) % len(functions)
            fn, n = functions[j], loops[j]
            start = process_time_ns()
            for _ in range(n):
                fn()
            times[j].append((process_time_ns() - start) / n / 1000)
    return times, loops


def generate(assets=None):
    rng = np.random.default_rng(942)

    def trial(slug, domain, situation, constraint, baseline, variants, miss, notes):
        times, loops = measure([baseline[1], *(v[-1] for v in variants)])
        return {
            "slug": slug,
            "domain": domain,
            "situation": situation,
            "objective": "Reduce mean process CPU time in microseconds per invocation on the stated input.",
            "constraints": [
                constraint,
                "Use one CPU thread. Preserve outputs to floating-point tolerance.",
            ],
            "protocol": f"Warm up and compare outputs first. Rotate order over {ROUNDS} rounds and average within each timed batch. Calls per batch in baseline and label order {loops}. Repeat identical prebuilt inputs after warm-up. Synthetic arrays use NumPy generator seed 942.",
            "metric": "CPU microseconds per call",
            "higher": False,
            "baseline": (baseline[0], times[0]),
            "variants": [(*v[:-1], s) for v, s in zip(variants, times[1:])],
            "miss": miss,
            "notes": notes,
        }

    if assets is not None:
        with gzip.open(assets / ASSETS[0], "rt") as f:
            bank = np.array(list(json.load(f).values()))
        bank /= np.linalg.norm(bank, axis=1, keepdims=True)
        queries = bank[:64]
        yield trial(
            "cosine",
            "Dense search scoring",
            "A CPU search service receives 64 normalized queries at once and compares them with 341 resident 384-dimensional unit vectors. Python currently calls a dot product per pair.",
            "Return the full 64 by 341 cosine matrix in float64. Both inputs are already normalized.",
            (
                "Pairwise Python dot products",
                lambda: np.array([[q @ v for v in bank] for q in queries]),
            ),
            [
                (
                    "One GEMV per query",
                    "Apply a matrix-vector product to the whole bank for each query separately.",
                    "Batching all queries into one product.",
                    "Loop over queries, multiplying the bank by one query at a time.",
                    lambda: np.array([bank @ q for q in queries]),
                ),
                (
                    "Batch GEMM",
                    "Multiply the query matrix by the transposed bank in one operation.",
                    "Running one dot call per query.",
                    "Stack the queries and issue one dense matrix multiplication against all documents.",
                    lambda: queries @ bank.T,
                ),
            ],
            "Use an approximate graph index to shortlist vectors before taking dot products.",
            "The fixture uses cached ModelGrove MiniLM vectors. Search quality and encoder time are outside this kernel.",
        )

    scores = rng.normal(size=60000)

    def partial():
        top = np.argpartition(scores, -20)[-20:]
        return top[np.argsort(scores[top])[::-1]]

    yield trial(
        "selection",
        "Retrieval top-k",
        "A reranker sorts 60,000 distinct floating-point scores in NumPy to return only the best 20 IDs.",
        "Return indices sorted by descending score without modifying the input.",
        ("Full argsort", lambda: np.argsort(scores)[-20:][::-1]),
        [
            (
                "Partial selection",
                "Partition at the cutoff and sort the selected slice.",
                "Returning the unsorted partition.",
                "Take the top partition with argpartition and order just its 20 survivors.",
                partial,
            ),
            (
                "Streaming heap",
                "Use Python heapq.nlargest on indices keyed by scores.",
                "Partitioning the score array.",
                "Stream index values into a bounded Python heap keyed by their scores.",
                lambda: nlargest(20, range(len(scores)), key=scores.__getitem__),
            ),
        ],
        "Select every other candidate before running a full sort.",
        "The scores are simulated. Ties would require an explicit secondary rule.",
    )

    ids = rng.integers(0, 4096, 80000)
    weights = rng.normal(size=len(ids))

    def scatter():
        a = np.zeros(4096)
        for i, weight in zip(ids, weights):
            a[i] += weight
        return a

    def segments():
        order = ids.argsort()
        keys, starts = np.unique(ids[order], return_index=True)
        a = np.zeros(4096)
        a[keys] = np.add.reduceat(weights[order], starts)
        return a

    yield trial(
        "scatter",
        "Sparse gradient accumulation",
        "A CPU optimizer accumulates 80,000 scalar updates into 4,096 possible rows in a Python loop. Updates arrive in arbitrary order with repeated IDs.",
        "Allocate a new dense result and sum all repeated IDs on each invocation.",
        ("Sequential Python updates", scatter),
        [
            (
                "Weighted histogram",
                "Compute one weighted bincount over row IDs with the full minimum length.",
                "Counting occurrences without weights.",
                "Use the scalar gradients as weights for a dense histogram of IDs.",
                lambda: np.bincount(ids, weights, minlength=4096),
            ),
            (
                "Sorted reductions",
                "Sort by ID each call and sum contiguous runs with reduceat.",
                "Presorting outside the timed kernel.",
                "Reorder the updates by row then reduce at the start of each ID run.",
                segments,
            ),
        ],
        "Use advanced indexed += without consolidating duplicate indices.",
        "Row IDs are uniform and simulated. Each update contains one scalar.",
    )

    x = rng.normal(size=42000)

    def cumulative():
        c = np.empty(len(x) + 1)
        c[0] = 0
        np.cumsum(x, out=c[1:])
        return (c[256:] - c[:-256]) / 256

    kernel = np.ones(256) / 256
    yield trial(
        "rolling",
        "Time-series features",
        "A time-series pipeline averages every complete 256-sample window over a 42,000-value float64 trace. It currently takes the mean of an overlapping NumPy sliding-window view.",
        "Produce every valid mean in order, with stride one and no padding.",
        (
            "Mean over sliding windows",
            lambda: np.lib.stride_tricks.sliding_window_view(x, 256).mean(axis=1),
        ),
        [
            (
                "Running prefix differences",
                "Subtract prefix sums 256 positions apart and scale.",
                "A weighted filter with a nonuniform kernel.",
                "Compute one cumulative sum with a leading zero then difference the shifted slices and divide by 256.",
                cumulative,
            ),
            (
                "Direct convolution",
                "Run NumPy valid convolution with a fixed uniform kernel.",
                "Using FFT convolution.",
                "Convolve the trace directly with a cached length-256 averaging filter.",
                lambda: np.convolve(x, kernel, mode="valid"),
            ),
        ],
        "Downsample the trace by a factor of 256 before computing the means.",
        "The synthetic trace has moderate dynamic range. Long or poorly scaled traces can suffer cancellation.",
    )

    digits, labels = load_digits(return_X_y=True)
    tree = DecisionTreeClassifier(max_depth=10, random_state=0).fit(
        digits[:1000], labels[:1000]
    )
    batch = digits[1000:1256]

    def predict(size):
        return np.concatenate(
            [tree.predict(batch[i : i + size]) for i in range(0, len(batch), size)]
        )

    yield trial(
        "dispatch",
        "Decision tree inference",
        "A digit recognition worker has 256 feature vectors ready and currently calls a fitted scikit-learn decision tree once per image.",
        "Keep the depth-ten tree, float64 input and original output order. All requests arrive together.",
        ("Single-row calls", lambda: predict(1)),
        [
            (
                "Microbatch 16",
                "Call predict on contiguous batches of 16 and concatenate.",
                "A batch size other than 16.",
                "Send groups of sixteen rows through the estimator and join them in order.",
                lambda: predict(16),
            ),
            (
                "Full batch",
                "Use a single predict call for all 256 images.",
                "Chunking the inputs.",
                "Send the complete feature matrix in one request to the fitted tree.",
                lambda: tree.predict(batch),
            ),
        ],
        "Compile a separate Python function from each tree path.",
        "The first 1,000 UCI digits fit the tree. The benchmark excludes queueing and tree training.",
    )

    if assets is not None:
        left, right = bank[:80], bank[80:240]

        def gram():
            return (
                np.sum(left**2, axis=1)[:, None]
                + np.sum(right**2, axis=1)
                - 2 * (left @ right.T)
            )

        yield trial(
            "distance",
            "Pairwise embedding distances",
            "A clustering step materializes an 80 by 160 by 384 tensor of pairwise differences before squaring and summing the feature axis. The input batches change on every call.",
            "Return all squared Euclidean distances in float64. Include any norm calculations in the timed call.",
            (
                "Broadcast differences",
                lambda: np.sum((left[:, None] - right) ** 2, axis=2),
            ),
            [
                (
                    "Compiled pair loop",
                    "Use SciPy cdist with sqeuclidean.",
                    "A dot-product expansion.",
                    "Call the compiled squared-distance metric in scipy.spatial.distance on the two blocks.",
                    lambda: cdist(left, right, "sqeuclidean"),
                ),
                (
                    "Gram expansion",
                    "Combine squared row norms with negative twice the matrix of pairwise dots.",
                    "Using only cosine scores.",
                    "Apply the squared Euclidean identity with one matrix multiply and two broadcast norm vectors.",
                    gram,
                ),
            ],
            "Compute pairwise Manhattan distances in 16-query chunks.",
            "This uses disjoint slices of normalized MiniLM embeddings. Near-identical vectors can magnify rounding error in the expansion.",
        )

    thresholds = np.linspace(-3, 3, 512)

    def survival():
        return len(scores) - np.searchsorted(np.sort(scores), thresholds)

    yield trial(
        "thresholds",
        "Calibration curve counts",
        "An evaluation worker needs the number of scores at or above each of 512 cutoffs for 60,000 new scores. It creates and counts a Boolean array once per cutoff.",
        "Include preprocessing on each new score vector. Return exact counts for the supplied ordered cutoffs.",
        (
            "Loop over cutoffs",
            lambda: np.array([np.count_nonzero(scores >= t) for t in thresholds]),
        ),
        [
            (
                "Sorted lookup",
                "Sort the scores and use left insertion points for all cutoffs.",
                "Searching the unsorted input.",
                "Sort once per call and subtract vectorized lower bounds from the sample count.",
                survival,
            ),
            (
                "Broadcast comparison",
                "Build all score-by-threshold comparisons and reduce by column.",
                "Searching a sorted vector.",
                "Compare with the whole cutoff grid in one broadcast and sum the resulting mask over scores.",
                lambda: (scores[:, None] >= thresholds).sum(axis=0),
            ),
        ],
        "Approximate the distribution with a Gaussian fitted from the sample.",
        "The scores are simulated. The broadcast alternative needs a large temporary mask.",
    )

    factors = np.tril(rng.normal(size=(64, 64)), k=-1) * 0.05 + np.eye(64)
    rhs = rng.normal(size=(64, 96))
    inv = np.linalg.inv(factors)
    yield trial(
        "whiten",
        "Whitening transform",
        "A fixed well-conditioned lower triangular factor maps a batch of 96 observations to whitened vectors. The worker currently uses a general linear solver for each 64-vector separately.",
        "The factor stays fixed between requests. Exclude one-time model initialization but include all work on each new input batch.",
        (
            "One solve per column",
            lambda: np.column_stack([np.linalg.solve(factors, col) for col in rhs.T]),
        ),
        [
            (
                "Multiple right-hand sides",
                "Call one general solve on the joined right-hand sides.",
                "Computing and storing a separate inverse.",
                "Stack observations as columns and solve the system once with all columns.",
                lambda: np.linalg.solve(factors, rhs),
            ),
            (
                "Precompute inverse",
                "Cache the full inverse during initialization and multiply by incoming batches.",
                "Caching only the triangular factor.",
                "Invert the fixed transform once and use a matrix product on the online path.",
                lambda: inv @ rhs,
            ),
        ],
        "Use a dedicated triangular solver on each observation separately.",
        "This synthetic factor is near identity. Explicit inversion may be unsuitable for poorly conditioned inputs.",
    )

    labels = rng.integers(0, 512, 1024)
    table = rng.normal(size=(512, 96))

    def one_hot():
        a = np.zeros((len(labels), 512))
        a[np.arange(len(labels)), labels] = 1
        return a @ table

    def sparse_hot():
        a = sparse.csr_matrix(
            (np.ones(len(labels)), labels, np.arange(len(labels) + 1)),
            shape=(len(labels), 512),
        )
        return a @ table

    yield trial(
        "lookup",
        "Categorical projection",
        "A feature tower builds a 1,024 by 512 dense one-hot matrix from integer category IDs and multiplies it by a 512 by 96 learned weight matrix.",
        "Keep exactly one active category per example, repeated categories and the original row order. Start with integer IDs.",
        ("Dense one-hot projection", one_hot),
        [
            (
                "CSR projection",
                "Construct a sparse CSR one-hot matrix then multiply by the dense weights.",
                "Storing the weight matrix sparsely.",
                "Use a sparse row matrix with a single unit per input then perform sparse-dense multiplication.",
                sparse_hot,
            ),
            (
                "Indexed read",
                "Directly gather weight rows by category ID.",
                "Changing the input to multi-hot.",
                "Treat the existing projection matrix as an embedding table and index it by the input IDs.",
                lambda: table[labels],
            ),
        ],
        "Factorize the projection into two smaller learned matrices.",
        "The synthetic projection has no bias. Optimizer costs and gradients are outside the measurement.",
    )

    image = rng.normal(size=(180, 180))
    filt = np.ones((9, 9)) / 81

    def separate():
        horizontal = ndimage.uniform_filter1d(image, 9, axis=1)
        return ndimage.uniform_filter1d(horizontal, 9, axis=0)

    yield trial(
        "blur",
        "Image smoothing",
        "A vision pipeline builds overlapping views to average each 9 by 9 neighborhood in a 180 by 180 intensity image. It requires half-sample symmetric reflection at the border.",
        "Return the entire image with identical border semantics and double precision.",
        (
            "Pad and average windows",
            lambda: np.lib.stride_tricks.sliding_window_view(
                np.pad(image, 4, mode="symmetric"), (9, 9)
            ).mean(axis=(2, 3)),
        ),
        [
            (
                "Direct stencil",
                "Convolve with an explicit 9 by 9 constant kernel using ndimage.",
                "A pair of one-dimensional filters.",
                "Apply a dense 2D averaging kernel once through SciPy's reflected convolution.",
                lambda: ndimage.convolve(image, filt),
            ),
            (
                "Separable uniform filters",
                "Apply width-nine uniform_filter1d along each axis in turn.",
                "A single dense two-dimensional convolution.",
                "Run a horizontal rolling box filter followed by its vertical counterpart.",
                separate,
            ),
        ],
        "Use a Gaussian smoother with standard deviation two.",
        "The benchmark uses simulated floating-point images. Integer rounding after each pass would change the comparison.",
    )

    z = rng.normal(size=(1024, 128))
    scale = rng.normal(size=128)
    shift = rng.normal(size=128)
    w = rng.normal(size=(128, 48))
    folded = scale[:, None] * w
    bias = shift @ w

    def in_place():
        out = z * scale
        out += shift
        return out @ w

    yield trial(
        "fold",
        "Frozen normalization in a linear head",
        "An inference head applies fixed channel-wise scaling and shifting to a batch of 1,024 vectors of width 128, then projects to 48 outputs. It currently allocates a separate scaled array and shifted array.",
        "Keep the input intact. Parameters are frozen. One-time preparation of model weights is allowed.",
        ("Two affine temporaries", lambda: ((z * scale) + shift) @ w),
        [
            (
                "Temporary reuse",
                "Add the shift in place to the temporary scaled input before projection.",
                "Mutating the incoming array.",
                "Write the shift into the newly scaled buffer using += before the dense layer.",
                in_place,
            ),
            (
                "Fold into weights",
                "Multiply weight rows by channel scales and precompute the projected shift, adding it after the multiply.",
                "Folding through a nonlinear activation.",
                "Absorb normalization into the linear map offline and add the transformed bias at the output.",
                lambda: z @ folded + bias,
            ),
        ],
        "Normalize each new batch with its own sample statistics.",
        "The synthetic inputs are dense. The result assumes fixed statistics and no intervening nonlinearity.",
    )

    logits = rng.normal(size=(1024, 128))

    def softmax(a):
        e = np.exp(a - a.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def inplace():
        temp = logits - logits.max(axis=1, keepdims=True)
        np.exp(temp, out=temp)
        temp /= temp.sum(axis=1, keepdims=True)
        return temp

    yield trial(
        "softmax",
        "Class probability normalization",
        "A classifier loops over 1,024 rows of 128 logits. For each row it subtracts its maximum, exponentiates and divides by its sum. The worker needs all probabilities.",
        "Preserve numerical stability and leave input values unchanged. Keep float64.",
        (
            "Per-row normalization",
            lambda: np.concatenate([softmax(x[None, :]) for x in logits]),
        ),
        [
            (
                "Chunked normalization",
                "Normalize independent blocks of 16 rows with vectorized row reductions.",
                "One full matrix or a single row per call.",
                "Run stable row-wise softmax on successive groups of sixteen and concatenate them.",
                lambda: np.concatenate(
                    [softmax(logits[i : i + 16]) for i in range(0, len(logits), 16)]
                ),
            ),
            (
                "Full scratch buffer",
                "Use one batch-wide shifted buffer, exponentiate into it and divide it in place by row sums.",
                "Allocating a separate full exponential array.",
                "Subtract all row maxima in one pass then reuse that full matrix for exponentials and normalized probabilities.",
                inplace,
            ),
        ],
        "Subtract a single maximum shared across the entire matrix.",
        "Logits are simulated. A small batch or larger output vocabulary may change buffer costs.",
    )
