"""Build the Patio evidence graph and optional, validation-only memory. No model imports."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import mean

from modelgrove.graph import ASSETS, digest, link, validate, verify
from modelgrove.memory.records import Sources, Trial, encode, permalink, validate_span

ROOT = Path(__file__).resolve().parents[1]
STUDY = "benchmark/patio"
LITERATURE = f"{STUDY}/knowledge/sources.jsonl"
LOG = f"{STUDY}/results/validation.jsonl"
REPO = "jaideepray1989/modelgrove"
LOCK = "bb84e22ce6851d16b836dd2e4920f63eaa1c939b"
QUESTIONS = {
    "catalog": "Which Amazon Patio catalog metadata can help rank products with sparse history?",
    "short": "How should I use short review sequences, tied dates and time gaps?",
    "edges": "Which training relationships can connect complementary or related products?",
    "control": "What should I ablate before adding more data or a larger model?",
}
# The IDs are also the interventions in the locked screen. The graph keeps methods
# separate from measured outcomes, which are retrieved only through memory.
PLAYS = {
    "mixed": ("control", "knn uni", "normalized-pairs title-similarity popularity",
              "What is the mixed reference model for the Patio experiment?",
              "The same trained network can score all interventions for a given family and seed.",
              "Start with normalized directed pairs, title cosine and 0.3 log popularity at LR 0.01.",
              "Reproduce all nine original mixed scores on the same masked catalog."),
    "leaf": ("catalog", "dif s3", "category-path",
             "Does the leaf category capture product intent?",
             "Amazon taxonomy paths can distinguish products with similar names. A common root alone carries little signal.",
             "Add twice the fraction of recent items sharing a complete category path.",
             "Count a match only once when products have multiple category paths."),
    "brand": ("catalog", "s3 dif", "brand",
              "Should a repeated manufacturer or brand receive a boost?",
              "Brand affinity can be tested independently of category. Missing brands are unknown.",
              "Add twice the fraction of recent items with the same nonempty normalized brand.",
              "Mask missing brands and compare to the same candidate pool."),
    "attributes": ("catalog", "dif s3", "attributes brand category-path",
                   "How should DIF-SR or S3-Rec use side information and auxiliary attribute prediction?",
                   "DIF-SR fuses attribute attention channels. S3-Rec predicts attributes at visible and masked positions.",
                   "Add separate brand and category matches before testing learned fusion or self-supervised pretraining.",
                   "Compare both single fields with their sum. An additive score cannot validate either training objective."),
    "description": ("catalog short", "uni", "description semantic-text",
                    "Which additional product data should I try beyond short titles?",
                    "UniSRec motivates semantic transfer from description text. Frozen MiniLM vectors give a simple local test.",
                    "Add three times the cosine between a candidate description and the recent description centroid.",
                    "Center available catalog vectors, give missing descriptions zero weight and keep review text out."),
    "intervals": ("short", "time knn", "time-gaps recency",
                  "Can elapsed time between review dates improve recency weighting?",
                  "TiSASRec learns interval attention. A fixed decay can test whether review gaps have predictive value.",
                  "Replace the title centroid with a 90-day half-life average anchored to the latest visible review.",
                  "Do not use the timestamp of the event being predicted."),
    "same_day": ("short edges", "knn", "same-day co-occurrence",
                 "How should simultaneous reviews and basket ties be treated?",
                 "Reviews on one date do not establish purchase order or a shared shopping basket.",
                 "Add symmetric co-review counts within each training date, with one unit of outgoing weight per source.",
                 "Keep ties in one split. Exclude validation and test items from the edge construction."),
    "reverse": ("edges", "knn", "reverse-transitions pair-counts",
                "Should I reverse directed prefix-to-target transitions?",
                "A reverse transition can suggest a related product but can also invert a one-way dependency.",
                "Add transposed normalized training pair counts as a separate reverse score.",
                "Check the forward-only control. The additional score also changes the total weight on pairs."),
    "graph": ("edges", "light", "two-hop graph",
              "Can LightGCN style graph neighbors find products through shared reviewers?",
              "Two hops through a reviewer can connect different items. Degree normalization reduces the influence of prolific users.",
              "Add a fixed normalized two-hop walk over training-only reviewer and item incidence.",
              "Exclude the diagonal and mask seen products. A learned graph model requires another experiment."),
    "combined": ("edges catalog", "light knn dif", "combined attributes graph",
                 "Should I combine every relationship and product attribute at once?",
                 "The features can overlap. Additive scores can count the same affinity more than once.",
                 "Combine category, brand, same-day links and two-hop graph features as a fixed bundle.",
                 "Inspect the individual changes and keep the bundle separate from single-field effects."),
    "no_pop": ("control", "knn", "popularity ablation",
               "Can we remove the item popularity prior?",
               "An explicit prior may duplicate popularity already encoded in the trained weights or the pair counts.",
               "Remove the explicit log popularity term while preserving normalized pair scoring.",
               "This diagnostic removes only one source of popularity bias."),
    "no_title": ("control catalog", "uni", "title-similarity ablation",
                 "How much does the title similarity score contribute?",
                 "A frozen text score can change ranking independently of learned item representations.",
                 "Remove only the explicit title cosine from the mixed score.",
                 "The SLM ranker still sees titles through its trained projection."),
}


def papers():
    return [json.loads(line) for line in (ROOT/LITERATURE).read_text().splitlines()]


def verify_upstream(directory):
    count = 0
    for paper in papers():
        sources = Sources(Path(directory)/paper["id"])
        for citation in paper["code"]:
            span = dict(citation["span"])
            url = span.pop("url")
            if permalink(span)["url"] != url or (span["repo"], span["revision"]) != (paper["repo"], paper["commit"]):
                raise ValueError("Mismatched repository or permalink")
            sources.verify(span)
            count += 1
    return count


def build_graph():
    g = dict(repo=REPO, commit=LOCK, kind="research", l1={}, l2={}, evidence={}, edges=[],
             reverse_edge_indices={}, source_sha256={})
    for key, q in QUESTIONS.items():
        g["l1"]["q-"+key] = dict(id="q-"+key, question=q)
    src = Sources(ROOT)
    for line, p in enumerate(papers(), 1):
        # Local hashes attest to the curated notes. The nested code spans identify
        # the separate upstream files that can be verified against pinned checkouts.
        ref = src.cite(LITERATURE, line, line)
        g["source_sha256"][LITERATURE] = ref["sha256"]
        local = {k: ref[k] for k in ("path", "first", "last", "span_sha256")}
        for kind in ("paper", "code"):
            key = kind+"-"+p["id"]
            is_paper = kind == "paper"
            for rec in p["code"]:
                validate_span({k: v for k, v in rec["span"].items() if k != "url"})
            card = dict(id=key, kind=kind, title=p["title"] if is_paper else p["repo"],
                        claim=p["claim"] if is_paper else " ".join(c["detail"] for c in p["code"]),
                        limit=p["limit"], spans=[local])
            if is_paper:
                card.update(url=p["url"], section=p["section"])
            else:
                card.update(repo=p["repo"], commit=p["commit"], upstream=[c["span"] for c in p["code"]])
            g["evidence"][key] = card
    for key, (topics, refs, patterns, question, answer, action, check) in PLAYS.items():
        g["l2"][key] = dict(id=key, question=question, answer=answer, action=action,
                            check=check, patterns=patterns.split())
        for topic in topics.split():
            link(g, "q-"+topic, key, "routes_to", "Patio data decision")
        for ref in refs.split():
            link(g, key, "paper-"+ref, "motivated_by", "Research motivation from a different setting")
            link(g, key, "code-"+ref, "qualified_by", "Related implementation and transfer limits")
        code = f"{STUDY}/features.py" if key != "mixed" else "benchmark/native/pilot.py"
        span = Sources(ROOT, REPO, LOCK).cite(code, 104 if key != "mixed" else 32,
                                              135 if key != "mixed" else 64)
        g["source_sha256"][code] = span["sha256"]
        ref_id = "local-"+key
        g["evidence"][ref_id] = dict(id=ref_id, kind="local", title="Patio probe " + key, claim=action,
                                     limit=check, spans=[permalink(span)])
        link(g, key, ref_id, "supported_by", "Implementation of the local comparison")
    validate(g)
    verify(g, ROOT)
    return g


def trials():
    src = Sources(ROOT, REPO, LOCK)
    meta = json.loads((ROOT/"benchmark/native/results/auxiliary.json").read_text())["patio"]
    split_id = digest(encode([meta["train_hash"], meta["val_hash"]]).encode())
    selection = json.loads((ROOT/STUDY/"results/selection.json").read_text())
    raw = (ROOT/LOG).read_bytes()
    if digest(raw) != selection["validation_sha256"]:
        raise ValueError("Stale validation log")
    rows = list(map(json.loads, raw.splitlines()))
    if len(rows) != 108:
        raise ValueError("Unexpected score count")
    for name, scores in selection["scores"].items():
        if abs(mean(r["ndcg"] for r in rows if r["edit"] == name) - scores["ndcg"]) > 1e-9:
            raise ValueError(name)
    for i, r in enumerate(rows, 1):
        key = r["edit"]
        run = f"patio/{r['seed']}/{r['model']}"
        yield Trial(id=f"{run}/{key}", study="patio", dataset="patio", step=list(PLAYS).index(key)+1,
                    run=run, model=r["model"], seed=r["seed"], split_id=split_id,
                    hypothesis=PLAYS[key][5], config=dict(edit=key, lr=.01), score=r["ndcg"],
                    metrics={"recall@10": r["recall"], "hit@10": r["hit"]},
                    conditions=dict(epochs=5, batch_size=256, examples_per_epoch=4096, optimizer="AdamW",
                                    history=5, users=meta["users"], items=meta["items"],
                                    train_pairs=meta["train_pairs"], train_hash=meta["train_hash"],
                                    val_hash=meta["val_hash"], cost_scope="ranking only, shared fitted logits"),
                    ordered=False, baseline=None if key == "mixed" else run+"/mixed",
                    patterns=PLAYS[key][2].split(), playbooks=["patio/"+key],
                    curves={"train_loss": r["losses"]}, cost={"cpu_seconds": r["scoring_cpu"]},
                    sources=[src.cite(LOG, i, i, kind="measurement"), src.cite(f"{STUDY}/features.py", 48),
                             src.cite("benchmark/native/pilot.py", 32, 64), src.cite(f"{STUDY}/study.py", 41, 93)])


def build_vectors(graph, encoder):
    from modelgrove.search import Index, Vectors, key_for
    from modelgrove.graph import examples
    index = Index(graph)
    texts = [*index.topics.values(), *index.docs.values(), *(r["query"] for r in examples("patio"))]
    vec = Vectors(encoder).encode(list(dict.fromkeys(texts)))
    payload = encode({key_for(t): v for t, v in vec.items()}).encode()
    (ASSETS/"patio-vectors.json.gz").write_bytes(gzip.compress(payload, mtime=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, help="Directory with one pinned checkout per source ID")
    parser.add_argument("--encoder", help="Rebuild optional semantic search cache with pinned MiniLM")
    args = parser.parse_args()
    if args.upstream:
        print("Verified upstream spans", verify_upstream(args.upstream))
    graph = build_graph()
    (ASSETS/"patio.json").write_text(json.dumps(graph, indent=2, ensure_ascii=False)+"\n")
    payload = "".join(encode(t.record())+"\n" for t in trials())
    with (ASSETS/"memory-patio.jsonl.gz").open("wb") as out, gzip.GzipFile(
            fileobj=out, filename="", mode="wb", mtime=0) as gz:
        gz.write(payload.encode())
    if args.encoder:
        build_vectors(graph, args.encoder)
