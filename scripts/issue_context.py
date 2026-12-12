"""Sensitivity test with public issue titles plus the first 400 body characters.

Usage: python -m scripts.issue_context [local-MiniLM-folder] [local-JSON-url-to-body-map]
The default path fetches public GitHub issues. Output contains no body text.
"""
import csv
import json
import sys
import urllib.request

from modelgrove.graph import ADDITIONS, digest, examples, load
from modelgrove.impact import MatchedIndex, top
from modelgrove.search import Vectors


def contexts(bodies):
    for name in ADDITIONS:
        repo = load(name)["repo"]
        for q in examples(name):
            if q["kind"] != "issue":
                continue
            if bodies is None:
                url = f"https://api.github.com/repos/{repo}/issues/{int(q['id'])}"
                with urllib.request.urlopen(url, timeout=30) as answer:
                    body = json.load(answer).get("body") or ""
            else:
                body = bodies[q["url"]]
            text = q["query"] + "\n" + body[:400]
            yield name, q, text


def run(encoder, bodies):
    rows = list(contexts(bodies))
    vec = Vectors(encoder)
    vec.get([t for _, _, t in rows])
    indexes = {k: MatchedIndex(k, vec) for k in ADDITIONS}
    out = csv.writer(sys.stdout, lineterminator="\n")
    modes = ("code", "flat", "hybrid", "combined")
    out.writerow(["corpus", "issue", "query_sha256", "required", *modes])
    for name, q, text in rows:
        ranked = [" ".join(top(indexes[name].score(text, mode))) for mode in modes]
        out.writerow([name, q["id"], digest(text.encode()), " ".join(q["required"]), *ranked])


if __name__ == "__main__":
    data = None
    if len(sys.argv) > 2:
        with open(sys.argv[2], encoding="utf-8") as f:
            data = json.load(f)
    run(sys.argv[1] if len(sys.argv) > 1 else "online", data)
