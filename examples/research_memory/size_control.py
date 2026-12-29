"""Post-hoc BM25 comparison given exactly the same list size per question as the reader."""

from core.search import BM25

from .diagnose import HERE, Knowledge, match, replay


def main():
    rows, _ = replay()
    kb = Knowledge.load(HERE / "data")
    # Match the frozen lexical control's document text. Check top-1 consistency below.
    docs = {
        k: " ".join([c["title"], c["idea"], c["check"], c["limit"], *c["families"]])
        for k, c in kb._cards.items()
    }
    docs.update({k: " ".join(key) for k, (key, _) in kb._history.items()})
    index = BM25(docs)
    triples = []
    for r in rows:
        scores = index.score(r["query"])
        ranked = sorted(scores, key=scores.get, reverse=True)
        first = [kb.record(ranked[0])["source"]] if scores[ranked[0]] else []
        if first != r["bm25"]:
            raise ValueError("Control ranking changed")
        selected = [kb.record(k)["source"] for k in ranked[: len(r["recall"])]]
        triples.append(match(r["gold"], selected))
    tp, fp, fn = map(sum, zip(*triples))
    print(
        f"TP {tp}, FP {fp}, FN {fn}. Precision {tp / (tp + fp):.2%}, recall {tp / (tp + fn):.2%}."
    )


if __name__ == "__main__":
    main()
