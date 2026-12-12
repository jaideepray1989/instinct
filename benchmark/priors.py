"""Compute constrained edit priors with real Qwen logits. This stage reads no outcomes."""
import sys
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from protocol import ARMS, BASE, DATA, DISTRACTOR, DOMAIN, EDITS, MODELS, QUERY, TEMP

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modelgrove.graph import union_graph
from modelgrove.search import Index, Vectors


def context(index, query):
    rows = []
    for r in index.ask(query, mode="hybrid", k=3):
        book, card = r["playbook"], r["evidence"][0]
        rows.append(dict(l1=r["parents"], l2=book["id"], evidence=card["id"],
                         score=r["score"], action=book["action"], claim=card["claim"],
                         limit=card["limit"]))
    return rows


def prompt(domain, family, notes, order):
    docs = "\n".join(" ".join([r["action"], r["claim"], r["limit"]]) for r in notes)
    options = "\n".join(f"{letter}. {EDITS[family][j]}" for letter, j in zip("ABCDE", order))
    return (f"Choose the most promising single model edit for higher validation NDCG@10 "
            f"on next-item recommendation from {DOMAIN[domain]}. All interactions are implicit. "
            "We train for five epochs with full-catalog likelihood. AdamW uses learning rate "
            "0.003. The model uses the five most recent items without dropout. "
            + BASE[family] + ("\nRetrieved implementation notes:\n" + docs if docs else "")
            + "\n" + options + "\nReply with one letter only.")


@torch.inference_mode()
def score(net, tok, text):
    chat = [{"role": "system", "content": "You are a recommender systems engineer."},
            {"role": "user", "content": text}]
    ids = tok.apply_chat_template(chat, add_generation_prompt=True, return_tensors="pt")
    cols = [tok.encode(s, add_special_tokens=False) for s in "ABCDE"]
    assert all(len(c) == 1 for c in cols)
    h = net.model(ids, use_cache=False).last_hidden_state[0, -1]
    return (net.lm_head.weight[[c[0] for c in cols]] @ h).tolist(), ids.shape[1]


def main():
    torch.set_num_threads(5)
    idx = Index(union_graph(), Vectors(".work/encoder"))
    docs = {family: context(idx, QUERY[family]) for family in MODELS}
    docs["placebo"] = context(idx, DISTRACTOR)
    Path("results/retrieval.json").write_text(json.dumps(docs, indent=2) + "\n")
    del idx
    tok = AutoTokenizer.from_pretrained(".work/coder", local_files_only=True)
    net = AutoModelForCausalLM.from_pretrained(".work/coder", local_files_only=True,
                                               torch_dtype=torch.float32).eval()
    result = {}
    for d in DATA:
        for f in MODELS:
            for arm in ARMS[:3]:
                start = time.monotonic()
                rows, tokens = [], []
                notes = docs[f] if arm == "kb" else docs["placebo"] if arm == "placebo" else []
                for i in range(5):
                    order = [(i + j) % 5 for j in range(5)]
                    logits, nt = score(net, tok, prompt(d, f, notes, order))
                    rows.append([logits[order.index(j)] for j in range(5)])
                    tokens.append(nt)
                mean = np.mean(rows, axis=0)
                weights = (mean - mean.max()) / TEMP
                p = np.exp(weights)
                key = f"{d}/{f}/{arm}"
                result[key] = dict(logits_by_edit=rows, tokens=tokens, log_weights=weights.tolist(),
                                   first_move=(p / p.sum()).tolist(), seconds=round(time.monotonic()-start, 3))
                print(key, np.round(p / p.sum(), 3), result[key]["seconds"], flush=True)
                Path(".work/partial.json").write_text(json.dumps(result, indent=1) + "\n")
    Path(".work/partial.json").replace("results/priors.json")


if __name__ == "__main__":
    main()
