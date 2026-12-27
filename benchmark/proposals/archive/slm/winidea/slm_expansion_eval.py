"""Blind, score and replay a single-response-per-case SLM expansion run."""
import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from string import ascii_uppercase

from . import core, scoring, slm_pilot


ROOT = Path(__file__).resolve().parents[1]
MODEL = slm_pilot.MODEL
K = scoring.K
RELEASE = json.loads((ROOT / "data" / "release.json").read_text(encoding="utf-8"))
EXPANSION = tuple(RELEASE["added_cases"])
BATCHES = {f"batch-{i // 4 + 1:02d}": EXPANSION[i:i+4] for i in range(0, len(EXPANSION), 4)}


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def make_inputs(blind_root):
    cases = core.load_cases()
    for cid in EXPANSION:
        dest = blind_root / cid
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "question.txt").write_text(core.generate_prompt(cases[cid]) + "\n", encoding="utf-8")


def read_proposals(blind_root):
    replies = {}
    for cid in EXPANSION:
        path = blind_root / cid / "reply.json"
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            parsed = core.extract_json(text) or {}
            ideas = parsed.get("ideas")
            if (not isinstance(ideas, list) or len(ideas) != K or
                any(not isinstance(x, dict) or not all(isinstance(x.get(f), str) and x[f].strip()
                    for f in ("title", "change", "why")) for x in ideas) or
                sorted(x.get("rank", -1) for x in ideas) != list(range(1, K+1))):
                raise ValueError(f"{cid}: malformed proposer reply")
            replies[cid] = {"case_id": cid, "model": MODEL, "sample": 1, "text": text}
    return replies


def material(replies, ids):
    cases, answers, fixtures = core.load_cases(), core.load_answers(), core.load_gold()
    for cid in ids:
        r = replies[cid]
        if r["model"] != MODEL or r["sample"] != 1 or r["case_id"] != cid:
            raise ValueError(f"{cid}: unexpected model or sample metadata")
        gold = sorted((x for x in fixtures if x["case_id"] == cid), key=lambda x: x["item"])
        ideas = core.parse_ideas(r["text"])
        if len(ideas) != K:
            raise ValueError(f"{cid}: expected five ideas")
        rng = random.Random(f"slm-expansion-blind-v1:{cid}")
        entries = [("idea", i, f"{idea['title']}: {idea['change']}") for i, idea in enumerate(ideas)]
        entries.extend(("gold", i, item["idea"]) for i, item in enumerate(gold))
        rng.shuffle(entries)
        variants = list(answers[cid]["interventions"])
        rng.shuffle(variants)
        aliases = {k: x["id"] for k, x in zip(ascii_uppercase, variants)}
        blind_answer = {"interventions": [dict(x, id=k) for k, x in zip(aliases, variants)]}
        yield cases[cid], answers[cid], gold, ideas, entries, aliases, blind_answer


def make_judge_sheets(blind_root, sheets_root):
    replies = read_proposals(blind_root)
    print(f"Proposals: {len(replies)}/{len(EXPANSION)} complete.")
    for batch, ids in BATCHES.items():
        missing = sorted(set(ids) - replies.keys())
        if missing:
            print(f"{batch}: waiting for {', '.join(missing)}")
            continue
        out = sheets_root / batch
        out.mkdir(parents=True, exist_ok=True)
        sheet = slm_pilot.blind_sheet(list(material(replies, ids))) + "\n"
        target = out / "question.txt"
        if target.is_file() and target.read_text(encoding="utf-8") != sheet:
            raise ValueError(f"{batch}: a previously frozen matching sheet would change")
        target.write_text(sheet, encoding="utf-8")
        print(f"{batch}: ready")


def score_blinded(replies, raw_judges, allow_partial=False, batches=None):
    rows, calibration = [], []
    for batch, ids in (BATCHES if batches is None else batches).items():
        if batch not in raw_judges:
            if allow_partial:
                continue
            raise ValueError(f"Missing judge output: {batch}")
        sheet = list(material(replies, ids))
        raw = core.extract_json(raw_judges[batch]) or {}
        raw_cases = raw.get("cases", [])
        if (len(raw_cases) != len(ids) or {x["case_id"] for x in raw_cases} != set(ids) or
            any(len(x["matches"]) != K + 3 or
                sorted(int(m["rank"]) for m in x["matches"]) != list(range(1, K + 4)) or
                any(not isinstance(m.get("reason"), str) or not m["reason"].strip() for m in x["matches"])
                for x in raw_cases)):
            raise ValueError(f"{batch}: judge output must label each item exactly once and include a reason")
        batch_rows, hits, total = slm_pilot.replay(sheet, raw_judges[batch])
        rows.extend(batch_rows)
        by_id = {x["case_id"]: x for x in raw_cases}
        offset = len(calibration)
        for case, _, gold, _, entries, aliases, _ in sheet:
            cid = case["id"]
            rs = {int(x["rank"]): x for x in by_id[cid]["matches"]}
            for rank, (kind, index, _) in enumerate(entries, 1):
                if kind != "gold":
                    continue
                choice = rs[rank]["match"].strip().upper().rstrip(".")
                choice = aliases.get(choice, choice)
                g = gold[index]
                calibration.append({"case_id": cid, "item": g["item"], "expected": g["label"],
                                    "observed": choice, "correct": choice == g["label"],
                                    "reason": rs[rank]["reason"]})
        assert len(calibration) - offset == total and sum(x["correct"] for x in calibration[offset:]) == hits
    return rows, calibration


def collect(blind_root, sheets_root, out, allow_partial):
    replies = read_proposals(blind_root)
    raw = {batch: p.read_text(encoding="utf-8") for batch in BATCHES
           if (p := sheets_root / batch / "reply.json").is_file()}
    rows, calibration = score_blinded(replies, raw, allow_partial=allow_partial)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "replies.jsonl", (replies[cid] for cid in EXPANSION if cid in replies))
    (out / "blind-judge-raw.json").write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_jsonl(out / "judged.jsonl", rows)
    write_jsonl(out / "calibration.jsonl", calibration)
    return rows, calibration


def replay(out):
    source = {r["case_id"]: r for r in core.read_jsonl(out / "replies.jsonl")}
    raw = json.loads((out / "blind-judge-raw.json").read_text(encoding="utf-8"))
    rows, cal = score_blinded(source, raw)
    assert rows == core.read_jsonl(out / "judged.jsonl")
    assert cal == core.read_jsonl(out / "calibration.jsonl")
    return rows, cal


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    den = 1 + z**2 / n
    center = (p + z**2 / (2*n)) / den
    spread = z * math.sqrt(p*(1-p)/n + z**2/(4*n*n)) / den
    return f"{max(0,center-spread):.0%}–{min(1,center+spread):.0%}"


def report(rows, cal):
    cases, answers = core.load_cases(), core.load_answers()
    if not rows:
        return "No scored expansion cases.\n"
    rows = sorted(rows, key=lambda r: EXPANSION.index(r["case_id"]))
    stats = {r["case_id"]: scoring.score(answers[r["case_id"]], r["labels"]) for r in rows}
    title = "| Scope | Cases | Win@1 | Win@5 | MRR | Gain@5 | Calibration |"
    bar = "|---|---:|---:|---:|---:|---:|---:|"
    def stat_row(name, keep):
        ids = {c for c in stats if keep(c)}
        n = len(ids)
        if not n:
            return f"| {name} | 0 | — | — | — | — | — |"
        votes = [x for x in cal if x["case_id"] in ids]
        sums = {k: sum(stats[c][k] for c in sorted(ids)) for k in stats[next(iter(ids))]}
        return (f"| {name} | {n} | {int(sums['win@1'])}/{n} | {int(sums['win@5'])}/{n} | "
                f"{sums['mrr']/n:.3f} | {sums['gain@5']/n:.1%} | {sum(v['correct'] for v in votes)}/{len(votes)} |")
    lines = [
        "# SLM IdeaBench expansion — GPT-6.2 Sol at extra-high effort", "",
        f"Scored {len(rows)} of {len(EXPANSION)} new cases. The original three pilot cases are separate and were not rerun.",
        "One closed-book proposal session per case, with five ranked ideas. Separate sessions of the same model matched shuffled ideas and fixtures against anonymized tested variants without seeing the measured outcomes or original idea ranks.",
        "", "## Results by track", "", title, bar,
        stat_row("Overall", lambda _: True),
        stat_row("Quality", lambda c: cases[c]["track"] == "quality"),
        stat_row("Performance", lambda c: cases[c]["track"] == "performance"),
        "", "## Results by source date", "", title, bar,
        stat_row("After October 2026", lambda c: answers[c]["source"]["published"] > "2026-10-31"),
        stat_row("July–October 2026", lambda c: "2026-07-01" <= answers[c]["source"]["published"] <= "2026-10-31"),
        stat_row("Before July 2026", lambda c: answers[c]["source"]["published"] < "2026-07-01"),
    ]
    n = len(stats)
    k1, k5 = (int(sum(s[k] for s in stats.values())) for k in ("win@1", "win@5"))
    labels = Counter(("winner" if label in answers[r["case_id"]]["winners"] else
                      "untested" if label == "NONE" else
                      "measured alternative") for r in rows for label in r["labels"])
    lines.extend([
        "", f"Overall descriptive 95% Wilson intervals: Win@1 {wilson(k1,n)}; Win@5 {wilson(k5,n)}.",
        f"Across {sum(labels.values())} proposals: {labels['winner']} matched a measured winner, {labels['measured alternative']} matched another measured change, and {labels['untested']} matched no tested change.",
        "", "Win@1 and Win@5 count cases in which the measured winner appeared first or anywhere in the five proposals. MRR is mean reciprocal rank; Gain@5 is the mean fraction of the measured winner's improvement recovered by the best matched proposal, with a floor of zero.",
        "", "## Case-level evidence", "",
        "| Case | First idea | Winner rank | Measured winner | Source |",
        "|---|---|---:|---|---|",
    ])
    esc = lambda s: s.replace("|", r"\|").replace("\n", " ")
    for r in rows:
        cid = r["case_id"]
        a = answers[cid]
        rank = next((i for i, x in enumerate(r["labels"], 1) if x in a["winners"]), "—")
        winner = next(x for x in a["interventions"] if x["id"] in a["winners"])
        lines.append(f"| {cid} | {esc(r['ideas'][0]['title'])} | {rank} | {esc(winner['name'])} | [Study]({a['source']['url']}) |")
    misses = [r for r in cal if not r["correct"]]
    lines.extend(["", "## Calibration disagreements", ""])
    if misses:
        lines.extend(["| Case | Fixture | Expected | Observed | Judge reason |", "|---|---|---|---|---|"])
        for r in misses:
            lines.append(f"| {r['case_id']} | {r['item']} | {r['expected']} | {r['observed']} | {esc(r['reason'])} |")
    else:
        lines.append("None.")
    lines.extend([
        "", "The scores describe this fixed case set, not a cross-model ranking. Separate judging sessions do not provide a different judge family. Publication dates do not establish that a model had not seen a study. An unmatched idea is untested here, not a failed experiment. Results are relative to the measured alternatives and do not establish causal transfer to other workloads.",
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "blind", "collect", "replay"))
    parser.add_argument("--proposers", type=Path, default=ROOT.parent / "blinded")
    parser.add_argument("--judges", type=Path, default=ROOT.parent / "judges")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "expansion")
    parser.add_argument("--allow-partial", action="store_true")
    ns = parser.parse_args()
    if ns.command == "prepare":
        make_inputs(ns.proposers)
    elif ns.command == "blind":
        make_judge_sheets(ns.proposers, ns.judges)
    else:
        rows, cal = (collect(ns.proposers, ns.judges, ns.out, ns.allow_partial)
                     if ns.command == "collect" else replay(ns.out))
        print(report(rows, cal), end="")


if __name__ == "__main__":
    main()
