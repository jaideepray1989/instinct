# Instinct adapts the Apache-2.0 WinningIdeaBench CLI with case filters and stricter matching.
"""Data loading, prompts and reply parsing."""

import json
import re
import threading
from collections import Counter
from datetime import date
from math import isclose, isfinite
from pathlib import Path

_LOCK = threading.Lock()
DATA = Path(__file__).resolve().parent.parent / "data"
GROUPS = {
    "recsys-ads-search": "quality",
    "ml-bench": "quality",
    "performance": "performance",
}  # group -> track

GENERATE = """You are the senior ML engineer responsible for the system below. You can run {k} experiments. List the {k} changes you would try, best first: number 1 is the change you expect to improve the stated metric the most.

Rules
- One change per idea. If an idea bundles several changes, only the first one named is scored.
- Say exactly what to change and where, so that a colleague could implement it. "Tune hyperparameters" or "profile first" is not a change.
- Use only the information given and your own knowledge. Do not search the web or open files.
- Respect the constraints.

Situation
{situation}

Objective
{objective}

Constraints
{constraints}

Reply with JSON only, no other text:
{{"ideas": [{{"rank": 1, "title": "short name", "change": "what exactly to change, one or two sentences", "why": "one sentence tying it to the situation"}}]}}"""

JUDGE = """You map proposed engineering changes to a list of changes that were tested on a system. You do not judge whether a proposal is good.

For each proposal pick the one tested change it matches, or NONE.
- It matches when carrying out the proposal would make essentially the same change: same mechanism, same part of the system. Names and wording may differ. Parameter values may differ only if they do not distinguish the tested alternatives. When variants differ by a specific setting, match only a proposal with that setting.
- A shared goal or bottleneck with a different mechanism is not a match.
- If a proposal names several changes, use only its first one (the title and first sentence).
- If two tested changes fit, pick the one with the closer mechanism.
- A vague proposal ("tune it", "profile it", "optimise the kernels") matches NONE.

System
{situation}

Tested changes
{changes}

Proposals
{proposals}

Reply with JSON only, no other text:
{{"matches": [{{"rank": 1, "match": "a letter from the list, or NONE", "reason": "at most 15 words"}}]}}"""


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, row):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_cases():
    return {c["id"]: c for c in read_jsonl(DATA / "cases.jsonl")}


def load_answers():
    return {a["id"]: a for a in read_jsonl(DATA / "answers.jsonl")}


def load_gold():
    return read_jsonl(DATA / "judge_gold.jsonl")


def generate_prompt(case, k=5):
    return GENERATE.format(
        k=k,
        situation=case["situation"],
        objective=case["objective"],
        constraints="\n".join("- " + c for c in case["constraints"]),
    )


def judge_prompt(case, answer, proposals):
    """The judge sees the tested changes but never their effects or which one won."""
    changes = []
    for x in answer["interventions"]:
        line = f"{x['id']}. {x['name']}. Matches: {x['match']}"
        if x["not_match"]:
            line += f" Does not match: {x['not_match']}"
        changes.append(line)
    listed = "\n".join(f"{i}. {p}" for i, p in enumerate(proposals, 1))
    return JUDGE.format(
        situation=case["situation"], changes="\n".join(changes), proposals=listed
    )


def extract_json(text):
    """Return the last JSON object in a reply that may contain fences or prose."""
    text = re.sub(r"```(?:json)?", "", text or "")
    decoder, found, i = json.JSONDecoder(), None, 0
    while True:
        i = text.find("{", i)
        if i < 0:
            return found
        try:
            obj, end = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        if isinstance(obj, dict):
            found = obj
        i = end


def parse_ideas(text, k=5):
    """Ordered list of at most k ideas; [] when the reply is unusable."""
    obj = extract_json(text)
    ideas = obj.get("ideas") if obj else None
    if not isinstance(ideas, list):
        return []
    clean = []
    for i in ideas:
        if isinstance(i, dict) and str(i.get("change") or "").strip():
            clean.append(
                {
                    "title": str(i.get("title") or "").strip(),
                    "change": str(i["change"]).strip(),
                    "why": str(i.get("why") or "").strip(),
                    "rank": i.get("rank"),
                }
            )
    if all(isinstance(i["rank"], int) for i in clean):
        clean.sort(key=lambda i: i["rank"])
    for n, i in enumerate(clean, 1):
        i["rank"] = n
    return clean[:k]


def parse_matches(text, n, valid):
    """One label per proposal, or None when the judge's reply is unusable."""
    obj = extract_json(text)
    rows = obj.get("matches") if obj else None
    if not isinstance(rows, list):
        return None
    out = {}
    for r in rows:
        if isinstance(r, dict) and str(r.get("rank", "")).isdigit():
            label = str(r.get("match", "")).strip().upper().rstrip(".")
            out[int(r["rank"])] = (
                label if label in valid else "NONE" if label == "NONE" else None
            )
    labels = [out.get(i) for i in range(1, n + 1)]
    return None if None in labels else labels


def majority(votes):
    """Per-proposal majority over several judges; no majority means NONE."""
    merged = []
    for labels in zip(*votes):
        top = max(sorted(set(labels)), key=labels.count)
        merged.append(top if labels.count(top) * 2 > len(labels) else "NONE")
    return merged


def validate():
    """Structural checks on the dataset. Returns a list of problems."""
    case_rows, answer_rows = (
        read_jsonl(DATA / "cases.jsonl"),
        read_jsonl(DATA / "answers.jsonl"),
    )
    cases = {c["id"]: c for c in case_rows}
    answers = {a["id"]: a for a in answer_rows}
    gold, bad = load_gold(), []
    if len(cases) != len(case_rows) or len(answers) != len(answer_rows):
        bad.append("Duplicate case or answer identifier")
    if set(cases) != set(answers):
        bad.append("cases.jsonl and answers.jsonl have different ids")
    for cid, c in cases.items():
        if not c.get("track") or GROUPS.get(c.get("group")) != c["track"]:
            bad.append(f"{cid}: track and group do not fit together")
    for cid, a in answers.items():
        effects = {x["id"]: x["effect"] for x in a["interventions"]}
        known = [e for e in effects.values() if e is not None]
        if len(effects) < 2 or len(effects) != len(a["interventions"]):
            bad.append(f"{cid}: expected at least two distinctly labeled alternatives")
        if not a["winners"] or any(w not in effects for w in a["winners"]):
            bad.append(f"{cid}: winner is not one of the interventions")
        elif (
            not known
            or max(known) <= 0
            or not any(effects[w] == max(known) for w in a["winners"])
        ):
            bad.append(f"{cid}: a winner must attain the largest positive effect")
        elif any(effects[w] is None or effects[w] <= 0 for w in a["winners"]):
            bad.append(f"{cid}: co-winners require positive effects")
        if not a["source"].get("url") or not a["evidence"]:
            bad.append(f"{cid}: source or evidence missing")
        try:
            # Some original papers report a publication month without a day.
            published = a["source"]["published"]
            if len(published) == 7 and "metric_direction" not in a:
                published += "-01"
            if date.fromisoformat(published).isoformat() != published:
                raise ValueError("Non-canonical date")
        except (ValueError, KeyError, TypeError):
            bad.append(f"{cid}: invalid publication date")
        variant_direction = a.get("metric_direction")
        if variant_direction in ("higher", "lower"):
            for x in a["interventions"]:
                base, measured, effect = (
                    a.get("baseline_value"),
                    x.get("measured_value"),
                    x.get("effect"),
                )
                if not all(
                    isinstance(v, (float, int))
                    and not isinstance(v, bool)
                    and isfinite(v)
                    for v in (base, measured, effect)
                ):
                    bad.append(f"{cid}/{x['id']}: missing or non-finite measurement")
                    continue
                expect = (
                    measured - base
                    if variant_direction == "higher"
                    else base - measured
                )
                if not isclose(effect, expect, rel_tol=1e-8, abs_tol=1e-10):
                    bad.append(
                        f"{cid}/{x['id']}: effect does not agree with the baseline and measurement"
                    )
                inferred = (
                    "positive" if effect > 0 else "negative" if effect < 0 else "none"
                )
                if x["direction"] != inferred:
                    bad.append(
                        f"{cid}/{x['id']}: effect direction does not agree with its sign"
                    )
    items = Counter((g["case_id"], g["item"]) for g in gold)
    if any(n != 1 for n in items.values()):
        bad.append("Duplicate calibration item identifier")
    for g in gold:
        if g["case_id"] not in answers:
            bad.append(f"{g['case_id']}: calibration item points to an unknown case")
            continue
        ids = {x["id"] for x in answers[g["case_id"]]["interventions"]} | {"NONE"}
        if g["label"] not in ids:
            bad.append(f"{g['case_id']}: gold label {g['label']} unknown")
        if g["is_winner"] != (g["label"] in answers[g["case_id"]]["winners"]):
            bad.append(
                f"{g['case_id']}: calibration item's winner flag is inconsistent with the key"
            )
    for cid in cases:
        fixtures = [g for g in gold if g["case_id"] == cid]
        # A second measured example can also be a documented co-winner.
        labels = {g["label"] for g in fixtures}
        if (
            len(fixtures) != 3
            or len(labels) != 3
            or "NONE" not in labels
            or not any(g["is_winner"] for g in fixtures)
        ):
            bad.append(f"{cid}: incorrect judge calibration coverage")
    return bad
