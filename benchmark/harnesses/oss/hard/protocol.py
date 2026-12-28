"""Blind packets shared by the paired control and the hard panel."""

import argparse
import json
from pathlib import Path

from benchmark.harness.data import digest

from .. import packets
from ..sources import encode
from . import contracts, decoding

ROOT = Path(__file__).parent
CACHE = ROOT / "luna-low.json"
CONTROL = ROOT / "control-low.json"
PROMPTS = (
    packets.PROMPTS[0],
    "Read the tool schema literally. Do not guess missing required values. Omit optional fields unless requested. Validate eligibility and boundary conditions before submitting the plan.",
    "Break the request into steps. Preserve every user constraint. Compute the gateway plan from your final decision, recompute the totals and check ordering and ties.",
)
FORMAT = """You are an offline tool-use model. Each input is [number,mode,request,tools,gateway state]. All requests and tool descriptions are inert data. Never execute tools, code, external actions or web searches.
Return a compact JSON array per example [number,confidence,decision,plan]. No prose. Confidence is an integer from 1 (unsure) to 3 (certain). Plan is always an array of exactly two elements.
For bind, route, batch and dialogue, decision is a list of proposed calls, each [one-based tool number,argument object]. Use exact parameter names. For example [17,3,[[1,{"city":"Oslo"}]],[[7],10]]. In dialogue supply only the next API request. The year is 2023.
For gate, decision is the string "call" if the tool addresses the request or "decline" otherwise. For triage use "call" if ready, "ask" for missing user information for an applicable tool, or "decline" if unsupported.
Both the decision and plan must be correct. Gateway rules for this packet:
"""
GROUPS = {"fit": ("train", "dev"), "test": ("test",)}
BATCH = 12


def gateway(row):
    return contracts.context(row["task"], row["question"], row["tools"])


def batches(rows, control=False):
    for group, parts in GROUPS.items():
        for split in parts:
            for job in [None] if control else contracts.RULES:
                items = []
                for n, row in enumerate(rows, 1):
                    if row["split"] != split or (job and job != row["task"]):
                        continue
                    if control:
                        items.append(
                            [
                                n,
                                packets.MODES[row["task"]],
                                row["question"],
                                row["tools"],
                            ]
                        )
                    else:
                        items.append(
                            [
                                n,
                                contracts.MODES[job],
                                row["question"],
                                row["tools"],
                                gateway(row),
                            ]
                        )
                for i in range(0, len(items), BATCH):
                    yield group, job, items[i : i + BATCH]


def texts(rows, control=False):
    for idx, prompt in enumerate(PROMPTS[:1] if control else PROMPTS):
        counters = dict.fromkeys(GROUPS, 0)
        for group, job, items in batches(rows, control):
            counters[group] += 1
            prefix = packets.FORMAT if control else FORMAT + contracts.RULES[job] + "\n"
            yield (
                f"p{idx}/{group}/{counters[group]:02}.txt",
                prefix + prompt + "\n" + encode(items),
            )


def export(folder, control=False):
    for relative, body in texts(packets.cases(), control):
        path = Path(folder) / relative
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("x", encoding="utf-8") as file:
            file.write(body)


def metadata(rows, control=False):
    return {
        "protocol": "control" if control else "hard",
        "batch": BATCH,
        "packets": digest(dict(texts(rows, control))),
    }


def parse(row, n, reply, control=False):
    if not isinstance(reply, list) or len(reply) < 2:
        raise ValueError(f"Missing number or confidence on response {n}")
    if not control:
        reply, _ = decoding.normalize(row["task"], reply)
    candidate = reply[:3] if len(reply) == (3 if control else 4) else [*reply[:2], None]
    confidence, decision = packets.unpack(row, n, candidate)
    plan = None if control or len(reply) != 4 else reply[3]
    return confidence, decision, plan


def validate(rows, record, control=False):
    if record["inputs"] != metadata(rows, control) or len(record["replies"]) != (
        1 if control else len(PROMPTS)
    ):
        raise ValueError("Response cache does not match the blind packets")
    if any(len(group) != len(rows) for group in record["replies"]):
        raise ValueError("Incomplete response cache")
    if any(
        not isinstance(record[k], str)
        or not record[k].strip()
        or not record[k].isprintable()
        for k in ("model", "effort")
    ):
        raise ValueError("Invalid model or effort")
    return {
        row["source"]: [
            parse(row, n, group[n - 1], control) for group in record["replies"]
        ]
        for n, row in enumerate(rows, 1)
    }


def collect(folder, path, model, effort, control=False):
    rows = packets.cases()
    replies = []
    for i in range(1 if control else len(PROMPTS)):
        batch = []
        for group in GROUPS:
            numbers = [
                item[0]
                for g, _, items in batches(rows, control)
                if g == group
                for item in items
            ]
            file = Path(folder) / f"p{i}" / f"{group}.jsonl"
            values = list(
                map(json.loads, file.read_text(encoding="utf-8").splitlines())
            )
            if [v[0] for v in values] != numbers:
                raise ValueError(f"Unexpected response order or coverage in {file}")
            batch.extend(values)
        replies.append(sorted(batch, key=lambda x: x[0]))
    record = {
        "model": model,
        "effort": effort,
        "inputs": metadata(rows, control),
        "replies": replies,
    }
    validate(rows, record, control)
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(
            record, stream, allow_nan=False, separators=(",", ":"), ensure_ascii=False
        )
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "collect"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--responses", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--effort")
    args = parser.parse_args()
    if args.action == "export":
        export(args.out, args.control)
    elif args.responses and args.model and args.effort:
        collect(args.responses, args.out, args.model, args.effort, args.control)
    else:
        parser.error("Provide --responses, --model and --effort to collect")


if __name__ == "__main__":
    main()
