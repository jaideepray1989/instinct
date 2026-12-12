"""Refresh the offline example cache using the pinned encoder. Run as a module."""
import gzip
import json
import sys

from modelgrove.graph import ASSETS, EXAMPLES, examples, load
from modelgrove.search import Index, Vectors, key_for, l1_text

if __name__ == "__main__":
    texts = []
    for name in EXAMPLES:
        idx = Index(load(name))
        texts.extend([*idx.topics.values(), *idx.docs.values()])
        texts.extend(row["query"] for row in examples(name))
    texts.append(l1_text(json.loads((ASSETS / "inference.json").read_text())))
    vec = Vectors(sys.argv[1] if len(sys.argv) > 1 else "online").encode(list(dict.fromkeys(texts)))
    payload = json.dumps({key_for(t): v for t, v in vec.items()}, sort_keys=True, separators=(",", ":"))
    (ASSETS / "minilm.json.gz").write_bytes(gzip.compress(payload.encode(), mtime=0))
    print(f"Cached {len(vec)} vectors")
