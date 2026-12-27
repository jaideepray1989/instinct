"""Small language models and code tools evaluated on installed scikit-learn source files."""

import keyword
import re
from collections import Counter, defaultdict
from io import StringIO
from math import log2
from pathlib import Path
from tokenize import COMMENT, NAME, OP, generate_tokens

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

FILES = {
    "cluster": "affinity_propagation agglomerative birch dbscan kmeans spectral",
    "decomposition": "dict_learning factor_analysis fastica lda nmf pca",
    "ensemble": "bagging forest gb iforest stacking voting",
    "linear_model": "bayes coordinate_descent huber logistic ridge theil_sen",
    "neighbors": "classification graph kde lof nca regression",
}
ASSETS = tuple(
    Path(sklearn.__file__).parent / package / f"_{name}.py"
    for package, names in FILES.items()
    for name in names.split()
)
SPLIT = (
    "Use 30 Python modules in scikit-learn 1.8.0. Within each of five packages, hold out "
    "file positions f and f+3 (zero based) for f=0,1,2. Train on the other 20 files."
)


def counter_model(events):
    """Maximum-count prediction, with deterministic first-observed tie breaks."""
    table = defaultdict(Counter)
    for context, target in events:
        table[context][target] += 1
    return {key: counts.most_common(1)[0][0] for key, counts in table.items()}


def accuracy(train, test, n):
    # Each row gives a tuple of candidate context functions followed by the target.
    default = Counter(y for _, y in train).most_common(1)[0][0]
    scores = []
    for j in range(n):
        model = counter_model((keys[j], y) for keys, y in train)
        scores.append(np.mean([model.get(keys[j], default) == y for keys, y in test]))
    return scores


def extract(path):
    source = path.read_text(encoding="utf-8")
    tokens, lines, comments = [], set(), []
    for token in generate_tokens(StringIO(source).readline):
        if token.type in (NAME, OP):
            tokens.append(token.string)
            lines.add(token.start[0])
        elif token.type == COMMENT:
            comments.append(token.string.lstrip("# ").strip())
    code = [line for i, line in enumerate(source.splitlines(), 1) if i in lines]
    return path.parent.name, source, tokens, code, comments


def language(train, test):
    # Estimate byte probabilities within each file. Histories only use earlier bytes.
    counts = [defaultdict(Counter) for _ in range(4)]
    for _, text, *_ in train:
        data = text.encode()[:16000]
        for i in range(3, len(data)):
            for k, table in enumerate(counts):
                table[data[i - k : i]][data[i]] += 1
    loss = np.zeros(4)
    total = 0
    adaptive = np.zeros(3)
    for _, text, *_ in test:
        data = text.encode()[:16000]
        local = defaultdict(Counter)
        window = defaultdict(Counter)
        for i in range(3, len(data)):
            probs = []
            for k, table in enumerate(counts):
                row = table.get(data[i - k : i], {})
                probs.append((row.get(data[i], 0) + 0.01) / (sum(row.values()) + 2.56))
            p0, p1, p2, p3 = probs
            blend = 0.05 * p0 + 0.15 * p1 + 0.30 * p2 + 0.50 * p3
            loss -= [log2(p) for p in (p1, p2, p3, blend)]
            key, target = data[i - 2 : i], data[i]
            # A fixed prior mass of 8 on the offline order-two distribution.
            adapted = [
                (cache[key][target] + 8 * p2) / (cache[key].total() + 8) for cache in (local, window)
            ]
            adaptive -= [log2(p) for p in (p2, *adapted)]
            local[key][target] += 1
            window[key][target] += 1
            if i >= 515:
                j = i - 512
                window[data[j - 2 : j]][data[j]] -= 1
            total += 1
    return {"history": loss / total, "adaptation": adaptive / total}


def is_name(token):
    return token.isidentifier() and not keyword.iskeyword(token)


def mask(tokens):
    """Erase punctuation or hide call syntax before extracting features."""
    for i in range(1, len(tokens) - 1):
        before, here, after = tokens[i - 1 : i + 2]
        if here in {".", ",", "=", ":"}:
            yield "infill", ((before, after, (before, after)), here)
        if is_name(here):
            yield "calls", ((here, (before, here), (before == ".", here), here[-3:]), after == "(")


def boundaries(names):
    for name in names:
        if not is_name(name) or not re.fullmatch("[a-z]+(_[a-z]+)*", name):
            continue
        letters = name.replace("_", "")
        pos = 0
        for j, c in enumerate(name[:-1]):
            if c == "_":
                continue
            pos += 1
            if pos < len(letters):
                keys = (
                    letters[pos - 1 : pos + 1],
                    (letters[max(0, pos - 2) : pos], letters[pos : pos + 2]),
                    (letters[:pos], letters[pos:]),
                    letters[:pos],
                )
                yield keys, name[j + 1] == "_"


def completion(train, test):
    freq = Counter(t for _, _, tokens, *_ in train for t in tokens if is_name(t) and len(t) >= 4)
    best = counter_model((t[:2], t) for t in freq.elements())
    correct = np.zeros(3)
    n = 0
    for _, _, tokens, *_ in test:
        last, seen = {}, defaultdict(Counter)
        for t in tokens:
            if not is_name(t) or len(t) < 4:
                continue
            k = t[:2]
            default = best.get(k)
            popular = seen[k].most_common(1)[0][0] if seen[k] else default
            correct += [p == t for p in (default, last.get(k, default), popular)]
            last[k] = t
            seen[k][t] += 1
            n += 1
    return correct / n


def spell(train, test):
    freq = Counter(t for _, _, tokens, *_ in train for t in tokens if is_name(t) and len(t) >= 4)
    index = defaultdict(set)
    for name in freq:
        for j in range(len(name)):
            index[name[:j] + name[j + 1 :]].add(name)
    correct = np.zeros(3)
    n = 0
    for _, _, tokens, *_ in test:
        previous = Counter()
        for i, t in enumerate(tokens):
            if t not in freq:
                continue
            j = i % len(t)
            names = sorted(index[t[:j] + t[j + 1 :]])
            if len(names) > 1:
                choices = (
                    names[0],
                    max(names, key=freq.get),
                    max(names, key=lambda x: (previous[x], freq[x])),
                )
                correct += [g == t for g in choices]
                n += 1
            previous[t] += 1
    return correct / n


def indentation(records):
    for _, text, _, code, _ in records:
        lines = set(code)
        prev, old = None, 0
        for line in text.splitlines():
            if line not in lines:
                continue
            depth = len(line) - len(line.lstrip())
            if prev is not None:
                end = prev.strip()[-1]
                start = line.strip()[0]
                yield (None, end, (end, start), (end, line.strip().split()[0])), depth - old
            prev, old = line, depth


def samples(rows, mode):
    docs, labels = [], []
    for package, _, tokens, code, comments in rows:
        if mode == "topic":
            for j in range(0, len(tokens) - 79, 80):
                docs.append(" ".join(tokens[j : j + 80]))
                labels.append(package)
        else:
            for label, items in enumerate([code, comments]):
                for item in items:
                    item = item.strip()
                    if len(item) >= 12:
                        docs.append(item)
                        labels.append(label)
    return docs, labels


def classify(train, test, mode):
    x, y = samples(train, mode)
    u, v = samples(test, mode)
    if mode == "lines":

        def features(items):
            return np.array(
                [
                    [
                        len(t),
                        t.count(" ") / len(t),
                        sum(c in "()[]{}=_" for c in t) / len(t),
                        sum(c.isupper() for c in t) / len(t),
                    ]
                    for t in items
                ]
            )

        a, b = features(x), features(u)
        scores = []
        for cols in ([0], [0, 1], [0, 2], [0, 3]):
            model = DecisionTreeClassifier(max_depth=5, random_state=0).fit(a[:, cols], y)
            scores.append(f1_score(v, model.predict(b[:, cols]), average="macro"))
        return scores
    scores = []
    for kwargs in (
        {},
        {"analyzer": "char", "ngram_range": (3, 5)},
        {"ngram_range": (1, 2)},
        {"token_pattern": r"\w+|[^\w\s]", "lowercase": False},
    ):
        vectorizer = TfidfVectorizer(**kwargs)
        model = LinearSVC(random_state=0).fit(vectorizer.fit_transform(x), y)
        scores.append(f1_score(v, model.predict(vectorizer.transform(u)), average="macro"))
    return scores


def measure(train, test):
    scores = language(train, test)

    def rows(records):
        events = defaultdict(list)
        for _, _, tokens, *_ in records:
            for key, row in mask(tokens):
                events[key].append(row)
            events["split"].extend(boundaries(tokens))
        events["indent"] = list(indentation(records))
        return events

    a, b = rows(train), rows(test)
    for key in a:
        scores[key] = accuracy(a[key], b[key], len(a[key][0][0]))
    scores["completion"] = completion(train, test)
    scores["spell"] = spell(train, test)
    scores["topic"] = classify(train, test, "topic")
    scores["lines"] = classify(train, test, "lines")
    return scores


def results():
    modules = [extract(path) for path in ASSETS]
    scores = defaultdict(list)
    for f in range(3):
        train = [m for i, m in enumerate(modules) if i % 3 != f]
        test = [m for i, m in enumerate(modules) if i % 3 == f]
        for key, values in measure(train, test).items():
            scores[key].append(values)
    return {k: np.array(s).T for k, s in scores.items()}


def generate():
    scores = results()

    def case(
        slug,
        domain,
        situation,
        objective,
        constraints,
        protocol,
        baseline,
        options,
        miss,
        notes,
        metric="accuracy",
    ):
        values = scores[slug]
        if len(options) + 1 != len(values):
            raise ValueError(slug)
        return {
            "slug": slug,
            "domain": domain,
            "situation": situation,
            "objective": objective,
            "constraints": constraints,
            "metric": metric,
            "higher": metric != "bits per byte",
            "protocol": f"{SPLIT} {protocol}",
            "baseline": (baseline, values[0]),
            "variants": [(*v, s) for v, s in zip(options, values[1:])],
            "miss": miss,
            "notes": notes,
        }

    byte_setup = (
        "Score bytes from offset 3 to the end of the first 16,000 UTF-8 bytes per file. "
        "Use add-0.01 smoothing over 256 bytes and average negative log2 probability."
    )
    yield case(
        "history",
        "Code language model context",
        "A small offline Python compressor counts successor bytes given the last byte. Its tables fit in memory, but it spends many bits on repeated syntax and indentation.",
        "Reduce the average bits per byte assigned to unseen source files.",
        [
            "Use a static count model with add-0.01 smoothing over 256 values.",
            "Condition on at most three preceding bytes and keep the byte alphabet.",
        ],
        byte_setup,
        "One preceding byte",
        [
            (
                "Order two",
                "Condition counts on the previous pair of bytes only.",
                "Combining multiple orders.",
                "Index the successor distribution by the last two bytes.",
            ),
            (
                "Order three",
                "Use an unblended three-byte history.",
                "A mixture with shorter contexts.",
                "Keep one table indexed by the last three bytes.",
            ),
            (
                "Interpolated orders",
                "Mix predictions for history lengths 0, 1, 2 and 3 with weights 5%, 15%, 30% and 50%.",
                "Choosing a single order by frequency.",
                "Average byte probabilities from zero through three bytes of context with weights .05, .15, .30 and .50.",
            ),
        ],
        "Use the preceding byte but reduce the smoothing constant to 0.001.",
        "The mixture fixes the weights before scoring. Longer contexts need more table space.",
        "bits per byte",
    )
    yield case(
        "adaptation",
        "Online source compression",
        "A streaming Python model estimates byte probabilities from static two-byte contexts. Local naming conventions vary across files. A decoder sees the same decoded prefix as the encoder.",
        "Lower prequential log loss in bits per byte on incoming files.",
        [
            "Keep two bytes of context and the pretrained table. Use only previously decoded data.",
            "Reset any online state at each file boundary. Give the offline distribution eight pseudo-observations per context.",
        ],
        byte_setup + " Update counts only after scoring each byte.",
        "Fixed order-two counts",
        [
            (
                "File-level adaptation",
                "Pool all earlier observations of the byte pair in this file with the fixed prior.",
                "A finite rolling window.",
                "Update a fresh count table from the start of the file, retaining every observed transition.",
            ),
            (
                "Moving context counts",
                "Add only observations from the last 512 scored positions to the prior.",
                "512 occurrences per distinct context.",
                "Drop the oldest transition from the adaptive counts as soon as the global FIFO exceeds 512 bytes.",
            ),
        ],
        "Keep the table static and condition on the last three bytes.",
        "This tests online updates under a fixed prior. The score omits compressor framing and table storage.",
        "bits per byte",
    )
    syntax = (
        "Keep NAME and OP tokens in source order. Score interior positions only. "
        "Predict the most frequent training label per key and use the global mode for unseen keys."
    )
    yield case(
        "infill",
        "Punctuation recovery",
        "A repair tool replaces a single missing Python separator. It currently looks at the token directly before the hole. The tokenizer retains only names and operators, including punctuation.",
        "Increase exact recovery of the hidden separator on unseen modules.",
        [
            "Choose from dot, comma, equals and colon.",
            "Use frequency tables with a global majority fallback. The hole position is known.",
        ],
        syntax + " Mask each eligible separator separately.",
        "Left token",
        [
            (
                "Right context",
                "Look up the separator by the following token alone.",
                "Using both neighbors.",
                "Replace the left key with the token just after the gap.",
            ),
            (
                "Joint context",
                "Use an ordered pair of adjacent tokens around the hole.",
                "Two independent votes.",
                "Count separators indexed by the tuple of left and right neighbors.",
            ),
        ],
        "Use the two tokens immediately preceding the gap as the key.",
        "The tokenizer hides literal values and newlines. The tool receives the exact gap position.",
    )
    yield case(
        "calls",
        "Python call prediction",
        "An editor predicts whether an identifier is immediately followed by an opening parenthesis in a stream of names and operators. It uses a majority vote keyed by the identifier itself.",
        "Raise binary token accuracy for non-keyword identifiers.",
        [
            "Use a single discrete lookup table with the global majority for unknown keys.",
            "Only the current identifier and past tokens are available.",
        ],
        syntax,
        "Complete identifier",
        [
            (
                "Previous-token context",
                "Key by the previous token and full identifier.",
                "Compressing the previous token to one flag.",
                "Count outcomes for pairs consisting of the last token and this name.",
            ),
            (
                "Attribute context",
                "Add a flag for a preceding dot to the name.",
                "Using the exact previous token.",
                "Keep separate counts for each name after a period and in other positions.",
            ),
            (
                "Name suffix",
                "Keep only the last three characters of the name as the key.",
                "Adding suffixes alongside full names.",
                "Pool identifiers that end in the same three characters.",
            ),
        ],
        "Use the first three characters of the current identifier.",
        "Parentheses include declarations. Most identifiers have no following opening parenthesis.",
    )
    yield case(
        "split",
        "Identifier word boundaries",
        "A code migration strips underscores from lower-case snake case identifiers. The recovery model votes on each gap using the adjacent two letters. Training files still have the original spellings.",
        "Improve per-gap accuracy of underscore restoration.",
        [
            "Only lower-case alphabetic components are in scope. Keep the letters intact.",
            "Predict each internal gap with a count table and fall back to the majority label.",
        ],
        "Extract non-keyword names matching [a-z]+(_[a-z]+)*. Score every internal letter boundary, including negatives.",
        "One letter per side",
        [
            (
                "Four-letter window",
                "Take up to two letters on each side.",
                "Two letters total.",
                "Use the preceding two and following two letters as a joint key, clipping at the edges.",
            ),
            (
                "Whole split",
                "Key by the complete prefix and suffix at the gap.",
                "A truncated window.",
                "Index the decision by both halves of the entire concatenated identifier.",
            ),
            (
                "Prefix only",
                "Use every letter before the gap, with no suffix.",
                "Fixed-length left context.",
                "Group gaps by their full left substring.",
            ),
        ],
        "Index by the full right substring alone.",
        "Repeated names can occur across files. Accuracy counts non-boundaries and the leading methods are close.",
    )
    yield case(
        "indent",
        "Relative indentation",
        "A formatter estimates the change in indentation between consecutive Python code lines. The old model applies the most frequent training delta to every line. Both stripped lines are available.",
        "Maximize the fraction of indentation deltas predicted exactly.",
        [
            "Use signed space counts and a single frequency table with a global fallback.",
            "Predict each transition separately without a parser or access to the target whitespace.",
        ],
        "Keep lines containing names or operators. Count leading whitespace characters and score each adjacent pair within a file.",
        "Global mode of indentation changes",
        [
            (
                "Line ending",
                "Use the last non-space character of the previous line.",
                "Including a feature from the next line.",
                "Bucket indentation changes by the preceding line's final visible character.",
            ),
            (
                "Boundary characters",
                "Combine the last visible character above and the first visible character below.",
                "Using the first whole word below.",
                "Look up a pair of characters straddling the line break.",
            ),
            (
                "First field",
                "Pair the previous final character with the current first whitespace-delimited field.",
                "Only one character on each side.",
                "Attach the entire first field of the new line to the prior line's ending character.",
            ),
        ],
        "Use the last two visible characters of the preceding line.",
        "An accurate delta on an isolated line pair need not yield a valid full program.",
    )
    yield case(
        "completion",
        "Identifier completion",
        "A Python editor offers one completion after two characters of a name. Its dictionary ranks matching names by frequency in the training files. A file can introduce new identifiers.",
        "Raise top-one completion accuracy on future identifier occurrences.",
        [
            "Consider non-keyword names with at least four characters. Match the two-character prefix exactly.",
            "The current file can contribute only fully observed earlier names. Fall back to the existing dictionary for unseen prefixes.",
        ],
        "Score eligible NAME tokens in order and reset the cache for every file. Unknown targets count in the denominator.",
        "Training frequency per prefix",
        [
            (
                "Recency cache",
                "Return the last eligible identifier seen with this prefix in the current file.",
                "A fixed-size list ranked by frequency.",
                "Remember just the most recent full name for each two-letter start and offer it on the next match.",
            ),
            (
                "Local popularity",
                "Use the most frequent eligible completion so far in this file, with ties going to first occurrence.",
                "Adding training counts to local counts.",
                "Prefer the local mode for this prefix, breaking ties in favor of the earliest appearance.",
            ),
        ],
        "Use only identifiers already seen on the current line.",
        "Each completed name becomes available after its turn even following a wrong guess.",
    )
    yield case(
        "spell",
        "Ambiguous deletion repair",
        "A spell checker repairs an identifier missing one character. It finds dictionary names that could produce the typo by deleting one character and chooses the lexicographically first. Multiple candidates are common among the cases sent for reranking.",
        "Increase exact top-one accuracy among ambiguous corruptions.",
        [
            "Keep the candidate set fixed. Consider only known names with four or more characters.",
            "You can use counts from training and the clean prefix of this file. Break any final ties lexicographically.",
        ],
        "Delete character i modulo name length, where i is the zero-based NAME/OP position. Score only in-vocabulary identifiers with multiple repairs.",
        "Lexicographic order",
        [
            (
                "Global counts",
                "Rank by training frequency alone.",
                "File-local counts.",
                "Take the most common dictionary candidate across training files.",
            ),
            (
                "Local preference",
                "Rank by count in the clean file prefix, then by training count.",
                "Adding the two counts into one score.",
                "Sort by occurrences so far in this file and let corpus popularity resolve ties.",
            ),
        ],
        "Prefer the candidate whose missing character was closest to the end.",
        "Corruptions are simulated. Single-candidate and out-of-dictionary repairs are outside the score.",
    )
    yield case(
        "topic",
        "Source package identification",
        "A triage model assigns short Python fragments to one of five ML subpackages. A linear SVM uses lowercased word TF-IDF with a two-character minimum. The fragments mix identifiers and operator tokens.",
        "Improve macro F1 for the originating package on new modules.",
        [
            "Keep the linear SVM and TF-IDF weighting fixed.",
            "Use only the 80-token fragment. Filenames and import graphs are unavailable.",
        ],
        "Take disjoint 80-token chunks of names and operators, drop the tail and fit a fresh vocabulary and LinearSVC per fold.",
        "Lowercase word unigrams",
        [
            (
                "Character shingles",
                "Use contiguous character n-grams of lengths 3 through 5 across the joined fragment.",
                "Shingles restricted to word boundaries.",
                "Replace word features with character trigrams, four-grams and five-grams on the whole string.",
            ),
            (
                "Word pairs",
                "Add word bigrams to default word unigrams.",
                "Bigrams alone.",
                "Keep the existing features and include neighboring word pairs.",
            ),
            (
                "Code token vocabulary",
                "Use case-sensitive word tokens including one-letter names and separate non-space punctuation characters.",
                "Lowercasing or filtering punctuation.",
                "Preserve case and short names, and give each punctuation character its own unigram.",
            ),
        ],
        "Split names on underscores before computing default word TF-IDF.",
        "The same library supplies all folds. The leading method varies by fold.",
        "macro F1",
    )
    yield case(
        "lines",
        "Comment fragment classification",
        "A lightweight source indexer distinguishes stripped comments from lines of Python code without a tokenizer at inference. A depth-five decision tree uses string length. There is room for one more scalar.",
        "Improve macro F1 over code and comment fragments.",
        [
            "Keep the tree depth and use only the current stripped string.",
            "Leading comment markers have already been removed from comments. Keep the length feature.",
        ],
        "Use COMMENT tokens and lines containing NAME or OP, keeping stripped strings of length at least 12. Train one depth-five CART model per feature set.",
        "Length only",
        [
            (
                "Space fraction",
                "Add the fraction of characters that are spaces.",
                "Raw word counts.",
                "Divide internal space count by fragment length.",
            ),
            (
                "Syntax density",
                "Add the share of characters in ()[]{}=_ as one feature.",
                "Counting all punctuation.",
                "Normalize the combined number of brackets, braces, parentheses, equals signs and underscores by length.",
            ),
            (
                "Capitalization",
                "Add the share of uppercase characters.",
                "A binary initial-capital flag.",
                "Compute uppercase letters divided by total characters.",
            ),
        ],
        "Add the fraction of digit characters.",
        "Inline comments can also occur inside the code-line class. Both views stay in the same fold.",
        "macro F1",
    )
