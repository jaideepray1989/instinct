"""Export validation experience as a separate graph for future, different experiments."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import sys
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from modelgrove.graph import digest, link, validate, verify
from modelgrove.search import Index
from analyze import ARMS, CELLS, OUT, lines

RECORD = OUT/"cases.csv"
FILE = OUT/"cases.json.gz"


def make_graph():
    choices = json.loads((OUT/"selection.json").read_text())
    logs = {(r["lab"], r["domain"], r["model"], r["trial"]): r
            for r in lines("validation.jsonl.gz")}
    rows = []
    for k, budgets in choices["choices"].items():
        lab, d, f = k.split("/")
        final = budgets["20"]
        winner = logs[lab, d, f, final]
        base = logs[lab, d, f, 1]
        src = f"programs/{lab}/wave{(final-1)//5+1}.py" if final > 1 else "engine.py"
        rows.append(dict(lab=lab, domain=d, model=f, condition=winner["arm"], seed=winner["seed"],
                         trial=final, program=src, starter=base["ndcg"], val5=logs[lab,d,f,budgets["5"]]["ndcg"],
                         val20=winner["ndcg"], lr=winner["lr"], cpu=winner["cpu"],
                         proposal=" ".join(winner["idea"].split())))
    with RECORD.open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    graph = dict(repo="native-validation", commit="local", kind="measurement", l1={}, l2={},
                 edges=[], reverse_edge_indices={}, evidence={}, source_sha256={})
    records = RECORD.read_text().splitlines()
    assert len(records) == len(rows)+1
    def span(filename, first, last):
        raw = Path(filename).read_bytes()
        graph["source_sha256"][filename] = digest(raw)
        text = "\n".join(raw.decode().splitlines()[first-1:last])
        return dict(path=filename, first=first, last=last, span_sha256=digest(text.encode()))

    for d, f in CELLS:
        root = f"{d}-{f}"
        graph["l1"][root] = dict(id=root, question=f"What did agents try for {f.upper()} ranking on {d}?")
        for arm in ARMS:
            sub = f"{root}-{arm}"
            chosen = [(idx, r) for idx, r in enumerate(rows, 2)
                      if r["domain"] == d and r["model"] == f and r["condition"] == arm]
            def average(metric):
                return mean(r[metric] for _, r in chosen)
            graph["l2"][sub] = dict(id=sub,
                question=f"Which {f.upper()} programs did {arm} sessions select on {d}?",
                answer=(f"Mean validation NDCG@10 rose from {average('starter'):.5f} to {average('val5'):.5f} "
                        f"after 5 trials and {average('val20'):.5f} after 20. Five coding sessions."),
                action="Inspect the source and the component weights. Replicate against a local baseline.",
                check="Selection uses validation scores. Do not use these examples to evaluate the same tasks.")
            link(graph, root, sub, "routes_to", arm)
            for idx, r in chosen:
                key = f"{root}-{r['lab']}"
                src = r["program"]
                end = len(Path(src).read_text().splitlines())
                graph["evidence"][key] = dict(id=key, title=r["proposal"], kind="measurement",
                    claim=(f"{r['lab']} trial {r['trial']} scored {r['val20']:.5f} validation NDCG@10 at "
                           f"lr={r['lr']}, versus starter {r['starter']:.5f}. Code in {src}."),
                    limit="One selected model on one search seed. Changes are bundled. No isolated causal effect.",
                    spans=[span(str(RECORD), idx, idx), span(src, 1, end)])
                link(graph, sub, key, "supported_by", "Validation log and exact submitted program")
    validate(graph)
    verify(graph, ".")
    FILE.write_bytes(gzip.compress(json.dumps(graph, separators=(",", ":")).encode(), mtime=0))
    print(len(graph["l1"]), "questions,", len(graph["l2"]), "playbooks,", len(graph["evidence"]), "cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ask")
    args = parser.parse_args()
    if args.ask:
        graph = json.loads(gzip.decompress(FILE.read_bytes()))
        verify(graph, ".")
        for result in Index(graph).ask(args.ask, mode="lexical", k=2):
            print(result["playbook"]["question"], result["playbook"]["answer"])
            for card in result["evidence"]:
                print(" ", card["title"], card["claim"])
            print(result["playbook"]["check"])
    else:
        make_graph()
