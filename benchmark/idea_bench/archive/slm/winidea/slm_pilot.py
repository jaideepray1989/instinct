"""Make the blinded matching sheet or rescore the recorded Sol xhigh pilot."""
import argparse
import json
import random
from pathlib import Path
from string import ascii_uppercase

from . import core, scoring

ROOT = Path(__file__).resolve().parents[1]
MODEL = "GPT-6.2 Sol xhigh"
PILOT_IDS = frozenset(("slm-q01", "slm-q02", "slm-p01"))


def load_material():
    cases, answers = core.load_cases(), core.load_answers()
    gold = core.load_gold()
    raw = core.read_jsonl(ROOT / "results" / "replies.jsonl")
    if {r["case_id"] for r in raw} != PILOT_IDS or len(raw) != len(PILOT_IDS) or not PILOT_IDS <= cases.keys():
        raise ValueError("Expected one response per original SLM pilot case")
    for r in raw:
        if r["model"] != MODEL or r["sample"] != 1:
            raise ValueError("The SLM pilot contains only the Sol xhigh run")
        cid = r["case_id"]
        g = sorted((x for x in gold if x["case_id"] == cid), key=lambda x: x["item"])
        ideas = core.parse_ideas(r["text"])
        if len(ideas) != scoring.K:
            raise ValueError(f"{cid}: expected {scoring.K} ranked proposals")
        rng = random.Random(f"slm-pilot-blind-v1:{cid}")
        entries = [("idea", i, f"{idea['title']}: {idea['change']}") for i, idea in enumerate(ideas)]
        entries += [("gold", i, item["idea"]) for i, item in enumerate(g)]
        rng.shuffle(entries)
        variants = list(answers[cid]["interventions"])
        rng.shuffle(variants)
        aliases = {k: x["id"] for k, x in zip(ascii_uppercase, variants)}
        blind_answer = {"interventions": [dict(x, id=k) for k, x in zip(aliases, variants)]}
        yield cases[cid], answers[cid], g, ideas, entries, aliases, blind_answer


def blind_sheet(material):
    out = [
        "Label each case independently. Return one JSON object, with this shape:",
        '{"cases":[{"case_id":"case identifier","matches":[{"rank":1,"match":"A","reason":"short reason"}]}]}',
        "Include all items in each case. Use the displayed letters for that case or NONE.",
    ]
    for case, _, _, _, entries, _, blind_answer in material:
        out.append("Case identifier: " + case["id"])
        section = core.judge_prompt(case, blind_answer, [text for _, _, text in entries])
        out.append(section.split("\nReply with JSON only", 1)[0])
    return "\n\n".join(out)


def replay(material, judged_text):
    obj = core.extract_json(judged_text)
    raw = obj.get("cases", []) if obj else []
    if not raw or len({row["case_id"] for row in raw}) != len(raw):
        raise ValueError("Missing or duplicated cases in the judge reply")
    by_id = {row["case_id"]: row for row in raw}
    if set(by_id) != {case["id"] for case, *_ in material}:
        raise ValueError("Judge case identifiers do not match this pilot")
    rows, gold_hits, gold_total = [], 0, 0
    for case, _, gold, ideas, entries, aliases, _ in material:
        cid = case["id"]
        anonymous = core.parse_matches(json.dumps(by_id[cid]), len(entries), set(aliases))
        if anonymous is None:
            raise ValueError(f"{cid}: missing or invalid match")
        labels = [None] * len(ideas)
        for (kind, i, _), label in zip(entries, anonymous):
            restored = aliases.get(label, label)
            if kind == "idea":
                labels[i] = restored
            else:
                gold_total += 1
                gold_hits += restored == gold[i]["label"]
        rows.append({"case_id": cid, "sample": 1, "model": MODEL, "ideas": ideas,
                     "labels": labels, "votes": {MODEL: labels}})
    return rows, gold_hits, gold_total


def report(rows, gold_hits, gold_total):
    answers = core.load_answers()
    wins1 = wins5 = 0
    print("# SLM architecture pilot — GPT-6.2 Sol, extra high")
    print("\nOne closed-book proposal response per case. A separate session of the same model")
    print("matched proposals to tested changes without seeing the outcomes. Calibration")
    print("checks label matching, not whether public source material was in the model's training data.")
    print(f"\nCalibration: {gold_hits}/{gold_total} labels matched.")
    print("\n| Case | First idea | Rank of measured winner | Win@1 | Win@5 |")
    print("|---|---|---:|---:|---:|")
    for row in rows:
        a = answers[row["case_id"]]
        result = scoring.score(a, row["labels"])
        rank = next((i for i, x in enumerate(row["labels"], 1) if x in a["winners"]), "—")
        win1, win5 = int(result["win@1"]), int(result["win@5"])
        wins1, wins5 = wins1 + win1, wins5 + win5
        title = row["ideas"][0]["title"].replace("|", r"\|")
        print(f"| {row['case_id']} | {title} | {rank} | {win1} | {win5} |")
    print(f"\n**Win@1: {wins1}/{len(rows)}. Win@5: {wins5}/{len(rows)}.**")
    print("\nThese are descriptive smoke-test results, not a model comparison or an estimate of general performance.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blind-input", action="store_true", help="emit the matching sheet without effects or winners")
    parser.add_argument("--judged-out", type=Path, help="save standard IdeaBench rows, refusing to overwrite")
    args = parser.parse_args()
    material = list(load_material())
    if args.blind_input:
        print(blind_sheet(material))
        return
    rows, hits, total = replay(material, (ROOT / "results" / "judge-sol-xhigh.json").read_text(encoding="utf-8"))
    if args.judged_out:
        with args.judged_out.open("x", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    report(rows, hits, total)


if __name__ == "__main__":
    main()
