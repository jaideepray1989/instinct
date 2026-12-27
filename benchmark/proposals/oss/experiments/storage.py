"""Byte counts of materialized, round-trip checked machine-learning payloads."""

import gzip
import json
import zlib

import numpy as np
from scipy import sparse
from sklearn.datasets import load_digits
from sklearn.feature_extraction.text import CountVectorizer

ASSETS = ("source-index.json.gz", "memory-grid.jsonl.gz", "minilm.json.gz")


def arrays(a):
    """Dense, coordinate, and compressed row count matrices."""
    coo, csr = sparse.coo_matrix(a), sparse.csr_matrix(a)
    np.testing.assert_array_equal(coo.toarray(), a)
    np.testing.assert_array_equal(csr.toarray(), a)
    return [
        a.nbytes,
        sum(x.nbytes for x in (coo.row, coo.col, coo.data)),
        sum(x.nbytes for x in (csr.indptr, csr.indices, csr.data)),
    ]


def binary(mask):
    packed = np.packbits(mask)
    positions = np.flatnonzero(mask).astype("<u2")
    decoded = np.zeros_like(mask)
    decoded.flat[positions] = True
    np.testing.assert_array_equal(decoded, mask)
    np.testing.assert_array_equal(np.unpackbits(packed, count=mask.size), mask.ravel())
    return [mask.nbytes, positions.nbytes, packed.nbytes]


def palette(x):
    codes, ids = np.unique(x, return_inverse=True)
    ids = ids.astype("u1")
    y = x.astype("u1")
    np.testing.assert_array_equal(y, x)
    np.testing.assert_array_equal(codes[ids], x)
    return [x.nbytes, codes.nbytes + ids.nbytes, y.nbytes]


def vocab(words):
    fixed = np.array(words, dtype=f"S{max(map(len, words))}")
    stream = b"\0".join(words)
    data = bytearray()
    previous = b""
    for w in words:
        n = 0
        while n < min(len(previous), len(w), 255) and w[n] == previous[n]:
            n += 1
        data.append(n)
        data.extend(w[n:] + b"\0")
        previous = w
    decoded = []
    start = 0
    prev = b""
    while start < len(data):
        end = data.index(0, start + 1)
        prev = prev[: data[start]] + bytes(data[start + 1 : end])
        decoded.append(prev)
        start = end + 1
    if not decoded == words == stream.split(b"\0") == fixed.tolist():
        raise ValueError("vocabulary round trip")
    return [fixed.nbytes, len(stream), len(data)]


def traces(records):
    rows = [
        json.dumps(r, sort_keys=True, separators=(",", ":")).encode() for r in records
    ]
    plain = b"\n".join(rows)
    frames = [zlib.compress(r, 6) for r in rows]
    whole = zlib.compress(plain, 6)
    if not plain == b"\n".join(map(zlib.decompress, frames)) == zlib.decompress(whole):
        raise ValueError("trace round trip")
    return [len(plain), sum(map(len, frames)), len(whole)]


def floats(x):
    raw = x.tobytes()
    shuffled = x.view("u1").reshape(-1, 4).T.tobytes()
    payload = zlib.compress(shuffled, 6)
    direct = zlib.compress(raw, 6)
    restored = (
        np.frombuffer(zlib.decompress(payload), dtype="u1").reshape(4, -1).T.tobytes()
    )
    if not restored == raw == zlib.decompress(direct):
        raise ValueError("embedding round trip")
    return [len(raw), len(direct), len(payload)]


def padded(seqs):
    widths = [len(seq) for seq in seqs]

    def encode(order, batch, save_order):
        size = len(order) * 2 if save_order else 0
        for offset in range(0, len(order), batch):
            ids = order[offset : offset + batch]
            rows = np.zeros((len(ids), max(widths[i] for i in ids)), dtype="<u4")
            for r, i in zip(rows, ids):
                r[: widths[i]] = seqs[i]
                np.testing.assert_array_equal(r[r != 0], seqs[i])
            size += rows.nbytes
        return size

    order = np.arange(len(seqs), dtype="<u2")
    return [
        encode(order, len(order), False),
        encode(order, 8, False),
        encode(order[np.argsort(widths, kind="stable")], 8, True),
    ]


def generate(assets=None):
    digits = load_digits().data
    if assets is not None:
        with gzip.open(assets / ASSETS[0], "rt") as f:
            groups = list(json.load(f).values())
        with gzip.open(assets / ASSETS[1], "rt") as f:
            logs = list(map(json.loads, f))
        with gzip.open(assets / ASSETS[2], "rt") as f:
            vectors = np.array(list(json.load(f).values()), dtype="<f4")
        bags = [r["bag"] for g in groups for r in g["rows"].values()]
        matrix = CountVectorizer(dtype=np.int32).fit_transform(bags).toarray()

    def case(
        slug,
        domain,
        situation,
        constraint,
        protocol,
        readings,
        base,
        variants,
        miss,
        notes,
    ):
        scores = np.asarray(readings).T
        # Vary display order independently of measured values.
        if slug in {"terms", "vocabulary", "embeddings"}:
            variants = variants[::-1]
            scores = scores[[0, 2, 1]]
        return {
            "slug": slug,
            "domain": domain,
            "situation": situation,
            "objective": "Minimize mean payload size in bytes across the three shards.",
            "constraints": [
                constraint,
                "Restore every input exactly. Count payload buffers only, excluding object headers.",
            ],
            "metric": "payload bytes",
            "higher": False,
            "protocol": protocol
            + " Split rows by index modulo three. Check lossless reconstruction before counting bytes.",
            "baseline": (base, scores[0]),
            "variants": [(*v, s) for v, s in zip(variants, scores[1:])],
            "miss": miss,
            "notes": notes,
        }

    if assets is not None:
        yield case(
            "terms",
            "Lexical index memory",
            "A search service holds a document by term matrix of mostly zero word counts as dense signed 32-bit integers. Each document covers only a small part of the vocabulary.",
            "Use standard uncompressed SciPy sparse or NumPy dense buffers with 32-bit indices and counts.",
            "Build a CountVectorizer matrix from all code bags in source-index.json.gz.",
            [arrays(matrix[i::3]) for i in range(3)],
            "Dense count matrix",
            [
                (
                    "Coordinate format",
                    "Use row, column and value arrays for the nonzeros.",
                    "Compressed columns.",
                    "Store one triplet of integers per nonzero count.",
                ),
                (
                    "Compressed rows",
                    "Use CSR with offsets, column indices and nonzero counts.",
                    "A row ID per entry.",
                    "Replace repeated row numbers with a row-pointer array and retain nonzero values and their columns.",
                ),
            ],
            "Store only term presence using one bit per entry.",
            "Each sparse payload includes all indexing arrays. Vocabulary storage is shared.",
        )

    yield case(
        "mask",
        "Image mask storage",
        "A batch of 8 by 8 handwritten digit images has a foreground mask stored as one Boolean byte per pixel. The foreground covers a substantial part of each image.",
        "Each shard contains fewer than 65,536 pixels. The shape is known to the reader.",
        "Threshold UCI digit intensities at strictly greater than 5.",
        [binary(digits[i::3] > 5) for i in range(3)],
        "Dense Boolean masks",
        [
            (
                "Position list",
                "Store all true flat offsets as unsigned 16-bit integers.",
                "Row and column pairs.",
                "Write a uint16 list of the flattened foreground indices.",
            ),
            (
                "Bit array",
                "Pack eight consecutive mask entries into a single byte.",
                "One byte per Boolean.",
                "Flatten the masks and bit-pack foreground flags in raster order.",
            ),
        ],
        "Run-length encode each mask row using one byte per run.",
        "A very sparse mask could favor a coordinate list instead.",
    )

    yield case(
        "intensity",
        "Training image representation",
        "An optical digit loader exposes scalar intensities as float64. The dataset specification guarantees integers from zero through sixteen.",
        "Store uncompressed arrays supporting direct per-pixel lookup. Return the original intensities at the model boundary.",
        "Use all 1,797 optical digit rows from scikit-learn.",
        [palette(digits[i::3]) for i in range(3)],
        "Raw float64 samples",
        [
            (
                "Indexed palette",
                "Save a sorted float64 palette of distinct values and an eight-bit index per sample.",
                "Converting the intensity directly.",
                "Keep a table of original doubles and replace each value by a byte indexing it.",
            ),
            (
                "Integer intensities",
                "Cast every intensity directly to uint8 without scaling.",
                "An auxiliary palette.",
                "Store the actual value in each unsigned byte and widen only on input to the model.",
            ),
        ],
        "Normalize to unit range and store half-precision floats.",
        "Both changes use one byte per pixel. The palette itself accounts for the size gap.",
    )

    if assets is None:
        return

    yield case(
        "vocabulary",
        "Vocabulary serialization",
        "A tokenizer stores its sorted identifier vocabulary as fixed-width byte strings sized to the longest entry. Many terms share beginnings and vary substantially in length.",
        "Preserve order and all UTF-8 bytes. Null bytes do not occur inside tokens. Sequential decoding is acceptable.",
        "Sort the distinct whitespace-delimited terms in the source-index bags.",
        [
            vocab(sorted({w.encode() for b in bags for w in b.split()})[i::3])
            for i in range(3)
        ],
        "Fixed-width byte strings",
        [
            (
                "Null delimiters",
                "Join full terms with a single zero byte between entries.",
                "Encoding lengths before each entry.",
                "Append each complete token to one stream separated by NULs.",
            ),
            (
                "Front coding",
                "Store a one-byte common prefix length capped at 255 and a zero-terminated suffix for each term relative to its predecessor.",
                "A trie with node pointers.",
                "Write the shared prefix length against the previous token followed by just the remaining bytes and a terminator.",
            ),
        ],
        "Replace every term with a 32-bit hash.",
        "The front-coded format trades independent reads for sequential decoding.",
    )

    yield case(
        "ledger",
        "Experiment log compression",
        "A training service archives compact JSON lines with many repeated keys and hyperparameters. Workers restore whole shards for replay.",
        "Use lossless zlib level 6 if compressing. Preserve canonical rows and order. The loader knows how to join separate frames with newlines.",
        "Read grid trial logs, sort JSON keys and remove formatting whitespace.",
        [traces(logs[i::3]) for i in range(3)],
        "Compact newline-delimited JSON",
        [
            (
                "Per-row framing",
                "Compress each JSON row independently with its own zlib frame.",
                "Sharing an encoder across rows.",
                "Start a fresh zlib stream at every trial record.",
            ),
            (
                "Whole-shard framing",
                "Compress all joined rows in a shard as one zlib stream.",
                "Compressing each line independently.",
                "Join the rows first so one compressor can reuse patterns across the full shard.",
            ),
        ],
        "Convert trial rows to a columnar Parquet table.",
        "No offset index is included. Per-row framing allows independent decoding.",
    )

    yield case(
        "embeddings",
        "Dense vector compression",
        "A vector cache writes dense 384-dimensional sentence embeddings as raw little-endian float32 rows. Values vary, but many coordinates have comparable magnitude.",
        "Preserve every bit in the float32 buffer. Use zlib level 6 for any entropy coding. Shapes are supplied separately.",
        "Read the ModelGrove MiniLM archive and materialize little-endian float32 arrays.",
        [floats(np.ascontiguousarray(vectors[i::3])) for i in range(3)],
        "Raw row-major float32",
        [
            (
                "Direct DEFLATE",
                "Compress the raw contiguous array with zlib.",
                "Transforming bytes before compression.",
                "Feed row-major bytes directly into a single zlib stream.",
            ),
            (
                "Byte shuffle",
                "Group by byte position within each float before zlib compression.",
                "Transposing the matrix of floats.",
                "Collect byte lanes zero through three separately, concatenate the four runs and compress.",
            ),
        ],
        "Quantize each column to eight bits before compression.",
        "Savings depend on byte patterns and the compressor version. No quantization error is introduced.",
    )

    seqs = [np.flatnonzero(row) + 1 for row in matrix]
    yield case(
        "padding",
        "Sequence batch memory",
        "A retrieval model pads every document in a shard to its longest sequence. Sequence lengths vary widely. Inputs contain positive 32-bit term IDs with zero reserved for padding.",
        "Use rectangular batches of up to eight documents after regrouping. Include a 16-bit source index per example if reordering.",
        "Use ascending nonzero term IDs from the code bag count matrix, offset by one.",
        [padded(seqs[i::3]) for i in range(3)],
        "One padded matrix per shard",
        [
            (
                "Contiguous batches",
                "Retain order and pad successive groups of eight to their local maximum length.",
                "Sorting before batching.",
                "Keep the queue intact and pad separately for every eight arrivals including a final partial batch.",
            ),
            (
                "Sorted batches",
                "Sort stably by length, pad groups of eight locally and save source positions.",
                "Batching without a length sort.",
                "Group similar lengths by sorting then make eight-row padded blocks with a permutation for restoration.",
            ),
        ],
        "Truncate all sequences beyond the median length before padding.",
        "This measures input buffer capacity. It excludes model activations and scheduling delay.",
    )
