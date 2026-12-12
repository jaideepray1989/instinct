"""Create the matched code-search control from verified source checkouts.

Run python -m scripts.build_source_index ROOT [local-MiniLM-path]. ROOT has
one subdirectory per new corpus. The encoder runs locally, with no fine-tuning.
"""
import ast
import gzip
import json
import re
import sys
from pathlib import Path

from modelgrove.graph import ADDITIONS, ASSETS, digest, indexes, load, verify
from modelgrove.search import Vectors, terms


def source_documents(name, root):
    g = load(name)
    verify(g, root)
    _, refs = indexes(g)
    result = {}
    nodes = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    for key in g["l2"]:
        card, = refs[key]
        span, = g["evidence"][card]["spans"]
        path, lo, hi = (span[f] for f in ("path", "first", "last"))
        text = (root / path).read_text(encoding="utf-8")
        parents = [n.name for n in ast.walk(ast.parse(text)) if isinstance(n, nodes)
                   and n.lineno <= lo <= n.end_lineno]
        snippet = "\n".join(text.splitlines()[lo-1:hi])
        context = " ".join([path, *parents]) + "\n" + snippet
        # Split compound identifiers before both lexical and dense scoring.
        result[key] = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", context.replace("_", " "))
    return result


def main(root, encoder):
    output = {}
    model = Vectors(encoder)
    for name in ADDITIONS:
        docs = source_documents(name, root / name)
        vectors = model.encode(list(docs.values()))
        # Persist frequencies (as sorted tokens) and vectors, not the source bodies.
        rows = {key: dict(bag=" ".join(sorted(terms(doc))), vec=vectors[doc])
                for key, doc in docs.items()}
        output[name] = dict(rows=rows, graph_digest=digest((ASSETS / f"{name}.json").read_bytes()))
        print(name, len(rows), "verified source excerpts")
    payload = json.dumps(output, sort_keys=True, separators=(",", ":")).encode()
    (ASSETS / "source-index.json.gz").write_bytes(gzip.compress(payload, mtime=0))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "online")
