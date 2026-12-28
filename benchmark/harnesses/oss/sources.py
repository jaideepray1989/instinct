"""Rebuild the curated, normalized examples from three pinned public datasets.

Raw upstream files stay in the supplied directory. Only pinned JSON is read.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).parent
CASES = ROOT / "examples.jsonl"
BFCL = "https://raw.githubusercontent.com/ShishirPatil/gorilla/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data/"
API = "https://huggingface.co/datasets/liminghao1630/API-Bank/resolve/12e8158b7628c168f07e8f31fbbe3445e99f44cf/test-data/level-1-api.json"
WHEN = "https://huggingface.co/datasets/nvidia/When2Call/resolve/0582f7749df63a96fdc3070932e83e72396ace53/test/when2call_test_mcq.jsonl"
HASHES = {
    "BFCL_v4_irrelevance.json": "2b6ed4c2e992cdcf5f1678a701851f944bef7550ee026ed1ddb89efed5be01a6",
    "BFCL_v4_multiple.json": "aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a",
    "BFCL_v4_parallel.json": "19f51a82eff42e5d62541aa500115a056eb78f437c2ba1f10415fd7c8e5dda84",
    "BFCL_v4_parallel_multiple.json": "8863ea8433239f55c5f016154cf0830853c89f693c6ea270396a2fa121960579",
    "BFCL_v4_simple_python.json": "82dd63ba502eb2520c6b5d1d9a5c4b590e03ff261565175561f6228a367d1991",
    "possible_answer/BFCL_v4_multiple.json": "244e00ce9395df948bcafc7bee64e8f9c87ef70887587d83cae45b13699f3047",
    "possible_answer/BFCL_v4_parallel.json": "8a6aa19c1adddc6a5a2f7e40f9dbf30cc7e95815e7b830c90589ab318229e0f0",
    "possible_answer/BFCL_v4_parallel_multiple.json": "5ebf24f458c1f16300c05505d83d6f0a1b68b79be273a033febd0d4f840507e3",
    "possible_answer/BFCL_v4_simple_python.json": "90cd5bc653690ee8e459b5b3f3fc9458606f7f3fcbf795bb51b7dc581f8c86dc",
    "api.json": "0d3155c5495399836b5b1f1cc4eb6d5d50efa16b2734af50a016a158e9dd79bb",
    "when.jsonl": "8c3694e583eeeb8dbc297e6cd90da70efc68efa4b6adb7227523e828c6b7b14c",
}


def read(root, path, download=False):
    dst = root / path
    if download and not dst.exists():
        url = {"api.json": API, "when.jsonl": WHEN}.get(path, BFCL + path)
        with urlopen(url, timeout=60) as response:
            raw = response.read(32 * 1024**2)
    else:
        raw = dst.read_bytes()
    if hashlib.sha256(raw).hexdigest() != HASHES[path]:
        raise ValueError(f"Upstream checksum mismatch for {path}")
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("xb") as stream:
            stream.write(raw)
    return (
        json.loads(raw)
        if path == "api.json"
        else [json.loads(line) for line in raw.splitlines()]
    )


def api_row(row):
    # Accept a single literal call only. Never run the reference or the tool.
    node = ast.parse(
        row["expected_output"].removeprefix("API-Request: "), mode="eval"
    ).body
    if not isinstance(node, ast.List) or len(node.elts) != 1:
        raise ValueError("Expected a single API request")
    call = node.elts[0]
    if (
        not isinstance(call, ast.Call)
        or not isinstance(call.func, ast.Name)
        or call.args
        or any(
            not kw.arg or not isinstance(kw.value, ast.Constant) for kw in call.keywords
        )
    ):
        raise ValueError("Expected only named literal parameters")
    args = {kw.arg: [kw.value.value] for kw in call.keywords}
    tools = []
    for line in row["instruction"].split("API descriptions:\n")[1].splitlines():
        tool = json.loads(line)
        props = tool["input_parameters"]
        tools.append(
            {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": {"properties": props, "required": list(props)},
            }
        )
    request = row["input"].removesuffix("Generate API Request:\n").strip()
    return {"question": request, "tools": tools, "target": [{call.func.id: args}]}


def build(root, manifest, download=False):
    data = {path: read(root, path, download) for path in HASHES}
    bf = {
        row["id"]: row
        for path, rows in data.items()
        if path.startswith("BFCL")
        for row in rows
    }
    answers = {
        row["id"]: row["ground_truth"]
        for path, rows in data.items()
        if path.startswith("possible_answer")
        for row in rows
    }
    api = {f"{r['file']}:{r['id']}": r for r in data["api.json"]}
    when = {r["uuid"]: r for r in data["when.jsonl"]}
    for spec in manifest:
        key, job = spec["source"], spec["task"]
        if job == "api-bank-dialogue":
            payload = api_row(api[key])
        elif job == "when2call-clarify":
            row = when[key]
            payload = {
                "question": row["question"],
                "tools": [json.loads(t) for t in row["tools"]],
                "target": {
                    "request_for_info": "ask",
                    "cannot_answer": "decline",
                    "tool_call": "call",
                }[row["correct_answer"]],
            }
        else:
            row = bf[key]
            target = answers.get(key)
            if job == "bfcl-relevance":
                target = "decline" if key.startswith("irrelevance_") else "call"
            elif not target:
                raise ValueError(f"Missing answer for {key}")
            payload = {
                "question": row["question"][0][0]["content"],
                "tools": row["function"],
                "target": target,
            }
        yield {**spec, **payload}


def encode(rows):
    return "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
        for row in rows
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing files with pinned SHA-256",
    )
    args = parser.parse_args()
    text = CASES.read_text(encoding="utf-8")
    manifest = [
        {key: row[key] for key in ("task", "source", "split")}
        for row in map(json.loads, text.splitlines())
    ]
    if encode(build(args.cache, manifest, args.download)) != text:
        parser.error("Rebuilt examples differ")
    print(
        f"Verified {len(manifest)} normalized examples against {len(HASHES)} source files"
    )


if __name__ == "__main__":
    main()
