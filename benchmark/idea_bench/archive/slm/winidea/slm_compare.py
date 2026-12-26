"""Blind, score and replay a paired SLM IdeaBench comparison."""
import argparse
import hashlib
import itertools
import json
import re
from math import comb
from pathlib import Path

from . import core, scoring, slm_expansion_eval as ev, slm_pilot


ROOT = ev.ROOT
RESULTS = ROOT / "results" / "comparison"
RUNS = {"x": "Opus 5.6 xhigh", "m": "Opus 5.6 max"}
MODELS = [ev.MODEL, *RUNS.values()]
JOBS = {(run, batch): f"{i:02}" for i, (run, batch) in enumerate(
    sorted(itertools.product(RUNS, ev.BATCHES), key=lambda x: hashlib.sha256(
        f"slm-compare-v1:{x[0]}:{x[1]}".encode()).hexdigest()), 1)}
CHOICES = ("win@1", "win@5")


def source_replies(work, run):
    result = {}
    for cid in ev.EXPANSION:
        dest = work / run / cid.removeprefix("slm-") / "reply.json"
        if not dest.is_file():
            continue
        text = dest.read_text(encoding="utf-8")
        result[cid] = {"case_id": cid, "model": RUNS[run], "sample": 1, "text": text}
    validate_replies(result, run)
    return result


def validate_replies(replies, run):
    if not set(replies) <= set(ev.EXPANSION):
        raise ValueError("Unexpected case identifier")
    for cid, r in replies.items():
        assert r["case_id"] == cid and r["model"] == RUNS[run] and r["sample"] == 1
        ideas = (core.extract_json(r["text"]) or {}).get("ideas")
        if (not isinstance(ideas, list) or len(ideas) != scoring.K or
            any(not isinstance(x, dict) or not all(isinstance(x.get(f), str) and x[f].strip() for f in (
                "title", "change", "why")) or type(x.get("rank")) is not int for x in ideas) or
            sorted(x["rank"] for x in ideas) != list(range(1, scoring.K + 1))):
            raise ValueError(f"{run}/{cid}: malformed proposer output")


def projection(replies):
    # The existing blinder requires the baseline run's internal label at its
    # interface. No model name is rendered. Persisted rows always use the
    # actual contestant's label, not the internal adapter label.
    return {cid: dict(r, model=ev.MODEL) for cid, r in replies.items()}


def sheet_ids(path):
    text = path.read_text(encoding="utf-8")
    return re.findall(r"^Case identifier: (slm-[qp][0-9]+)$", text, re.MULTILINE)


def job_sheets(work, n):
    parent = work / "j"
    return sorted(p for p in parent.glob(f"{n}*/question.txt")
                  if re.fullmatch(f"{n}(?:-[0-9]+)?", p.parent.name))


def blind(work, partial=False):
    for run in RUNS:
        replies = source_replies(work, run)
        print(f"{RUNS[run]}: {len(replies)}/{len(ev.EXPANSION)} responses")
        for batch, ids in ev.BATCHES.items():
            n = JOBS[(run, batch)]
            missing = sorted(set(ids) - replies.keys())
            if missing and not partial:
                print(f"  sheet {n}: waiting on {', '.join(missing)}")
                continue
            previous = job_sheets(work, n)
            done = {cid for q in previous for cid in sheet_ids(q)}
            for q in previous:
                print(f"  sheet {q.parent.name}: {'judged' if (q.parent / 'reply.json').exists() else 'ready'}")
            ids = [cid for cid in ids if cid in replies and cid not in done]
            if not ids:
                continue
            if previous:
                n = f"{n}-{len(previous) + 1}"
            d = work / "j" / n
            d.mkdir(parents=True, exist_ok=True)
            q = d / "question.txt"
            prompt = slm_pilot.blind_sheet(list(ev.material(projection(replies), ids))) + "\n"
            assert not any(model in prompt for model in MODELS)
            if q.is_file() and q.read_text(encoding="utf-8") != prompt:
                raise ValueError(f"Frozen judge sheet {n} changed")
            if not q.is_file():
                q.write_text(prompt, encoding="utf-8")
            print(f"  sheet {n}: {'judged' if (d / 'reply.json').exists() else 'ready'}")


def rescore(replies, raw, run, partial=False):
    validate_replies(replies, run)
    if not partial:
        assert replies.keys() == set(ev.EXPANSION)
        assert raw.keys() == ev.BATCHES.keys()
    n_seen = set()
    batches = {}
    for b, text in raw.items():
        original = b.split("/", 1)[0]
        assert original in ev.BATCHES
        ids = {r["case_id"] for r in (core.extract_json(text) or {}).get("cases", [])}
        assert ids and ids <= set(ev.BATCHES[original]) and ids <= replies.keys() and not ids & n_seen
        batches[b] = tuple(cid for cid in ev.BATCHES[original] if cid in ids)
        n_seen.update(ids)
    scored, cal = ev.score_blinded(projection(replies), raw, allow_partial=partial,
                                   batches=batches if partial else None)
    return ([dict(row, model=RUNS[run], votes={ev.MODEL: row["labels"]})
             for row in sorted(scored, key=lambda r: ev.EXPANSION.index(r["case_id"]))],
            sorted(cal, key=lambda v: (ev.EXPANSION.index(v["case_id"]), v["item"])))


def collect(work, results, partial=False):
    for run in RUNS:
        dest = results / run
        dest.mkdir(parents=True, exist_ok=True)
        replies = source_replies(work, run)
        raw = {}
        for b in ev.BATCHES:
            n = JOBS[(run, b)]
            for q in job_sheets(work, n):
                path = q.parent / "reply.json"
                if not path.is_file():
                    continue
                text = path.read_text(encoding="utf-8")
                assert set(sheet_ids(q)) == {x["case_id"] for x in
                                             (core.extract_json(text) or {}).get("cases", [])}
                label = b if q.parent.name == n else f"{b}/{q.parent.name.split('-',1)[1]}"
                raw[label] = text
        rows, cal = rescore(replies, raw, run, partial=partial)
        ev.write_jsonl(dest / "replies.jsonl", replies.values())
        (dest / "blind-judge-raw.json").write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        ev.write_jsonl(dest / "judged.jsonl", rows)
        ev.write_jsonl(dest / "calibration.jsonl", cal)


def replay(results, partial=False):
    sol, cal = ev.replay(ROOT / "results" / "expansion")
    out = {ev.MODEL: (sol, cal)}
    for run in RUNS:
        src = results / run
        reply_rows = core.read_jsonl(src / "replies.jsonl")
        replies = {x["case_id"]: x for x in reply_rows}
        assert len(replies) == len(reply_rows)
        judges = json.loads((src / "blind-judge-raw.json").read_text(encoding="utf-8"))
        rows, cal = rescore(replies, judges, run, partial=partial)
        assert rows == core.read_jsonl(src / "judged.jsonl")
        assert cal == core.read_jsonl(src / "calibration.jsonl")
        out[RUNS[run]] = rows, cal
    return out


def paired_exact(left, right):
    wins = sum(a > b for a, b in zip(left, right))
    losses = sum(a < b for a, b in zip(left, right))
    n = wins + losses
    p = min(1., 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / (2**n))
    return wins, losses, p


def holm(values):
    adjusted, running = [0.] * len(values), 0.
    for rank, (i, p) in enumerate(sorted(enumerate(values), key=lambda v: v[1])):
        running = max(running, min(1., (len(values) - rank) * p))
        adjusted[i] = running
    return adjusted


def comparison(out):
    cases, answers = core.load_cases(), core.load_answers()
    rows = {model: {r["case_id"]: r for r in out[model][0]} for model in MODELS}
    metrics = {model: {cid: scoring.score(answers[cid], r["labels"]) for cid, r in per.items()}
               for model, per in rows.items()}
    scopes = [("Overall", lambda _: True),
              ("Quality", lambda c: cases[c]["track"] == "quality"),
              ("Performance", lambda c: cases[c]["track"] == "performance"),
              ("After October 2026", lambda c: answers[c]["source"]["published"] > "2026-10-31"),
              ("July–October 2026", lambda c: "2026-07-01" <= answers[c]["source"]["published"] <= "2026-10-31"),
              ("Before July 2026", lambda c: answers[c]["source"]["published"] < "2026-07-01")]
    groups = {}
    for scope, keep in scopes:
        groups[scope] = {}
        for model in MODELS:
            held = tuple(cid for cid in ev.EXPANSION if keep(cid) and cid in rows[model])
            scored = [metrics[model][cid] for cid in held]
            votes = [v for v in out[model][1] if v["case_id"] in held]
            groups[scope][model] = dict(
                cases=len(held), win1=sum(int(r["win@1"]) for r in scored), win5=sum(int(r["win@5"]) for r in scored),
                gain5=sum(r["gain@5"] for r in scored) / len(held) if held else None,
                mrr=sum(r["mrr"] for r in scored) / len(held) if held else None,
                calibration_correct=sum(x["correct"] for x in votes), calibration_total=len(votes),
                unmatched=sum(label == "NONE" for cid in held for label in rows[model][cid]["labels"]),
                proposals=sum(len(rows[model][cid]["labels"]) for cid in held),
            )
    common_all = [cid for cid in ev.EXPANSION if all(cid in rows[model] for model in MODELS)]
    matched = {model: dict(cases=len(common_all),
                           win1=sum(int(metrics[model][cid]["win@1"]) for cid in common_all),
                           win5=sum(int(metrics[model][cid]["win@5"]) for cid in common_all),
                           gain5=sum(metrics[model][cid]["gain@5"] for cid in common_all)/len(common_all)
                                 if common_all else None) for model in MODELS}
    pairs = []
    for left, right in ((MODELS[1], MODELS[0]), (MODELS[2], MODELS[0]), (MODELS[2], MODELS[1])):
        common = [cid for cid in ev.EXPANSION if cid in rows[left] and cid in rows[right]]
        if not common:
            continue
        for key in CHOICES:
            a, b = ([metrics[model][cid][key] for cid in common] for model in (left, right))
            plus, minus, p = paired_exact(a, b)
            pairs.append(dict(left=left,right=right,metric=key,cases=len(common),left_only=plus,right_only=minus,
                              delta=(plus-minus)/len(common),p_exact=p))
    for test, adjusted in zip(pairs, holm([x["p_exact"] for x in pairs])):
        test["p_holm"] = adjusted
    return {"groups":groups,"paired":pairs,"all_three_common":matched,"all_three_cases":common_all}, rows


def report(summary, rows):
    groups = summary["groups"]
    ans = core.load_answers()
    lines = [
        "# SLM IdeaBench — paired effort comparison", "",
        "The runs were attempted on the same expansion cases and five proposals per case, one closed-book session per setting and case. The original three pilot cases are excluded. GPT-6.2 Sol at extra-high effort judged the responses that were returned, in separate sessions; it was also the reference proposer. Judges saw shuffled proposals and anonymized variants, but not which variants won, their effects, model identities, or original proposal ranks.",
        "", "## Results", "",
        "| Cohort | Proposer | Cases | Win@1 | Win@5 | Gain@5 | Calibration |",
        "|---|---|---:|---:|---:|---:|---:|"
    ]
    for scope, group in groups.items():
        for model, r in group.items():
            n = r["cases"]
            if not n:
                continue
            lines.append(f"| {scope} | {model} | {n} | {r['win1']}/{n} | {r['win5']}/{n} | {r['gain5']:.1%} | {r['calibration_correct']}/{r['calibration_total']} |")
    if any(r["cases"] < len(ev.EXPANSION) for r in groups["Overall"].values()):
        lines.extend(["", "Some attempts did not yield proposals, with model content filtering observed. The missing cases were excluded, not counted as losses. Availability was not random across tasks; the surviving cases cannot establish a whole-suite ranking."])
    lines.extend(["", "## Common cases scored for all three settings", ""])
    if summary["all_three_cases"]:
        lines.extend(["| Proposer | Cases | Win@1 | Win@5 | Gain@5 |", "|---|---:|---:|---:|---:|"])
        for model, r in summary["all_three_common"].items():
            n = r["cases"]
            lines.append(f"| {model} | {n} | {r['win1']}/{n} | {r['win5']}/{n} | {r['gain5']:.1%} |")
    else:
        lines.append("No cases have usable scores for all three settings.")
    lines.extend([
        "", "Win@1 counts the measured winner in first place; Win@5 counts it anywhere in the five. Gain@5 is the average fraction of the measured winner's improvement recovered by the best matched proposal, with a zero floor.",
        "", "## Same-case paired tests (overall)", "",
        "| Contrast | Metric | Cases | Left-only wins | Right-only wins | Difference | Exact p | Holm p |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in summary["paired"]:
        lines.append(f"| {r['left']} − {r['right']} | {r['metric']} | {r['cases']} | {r['left_only']} | {r['right_only']} | {r['delta']*100:+.1f} pp | {r['p_exact']:.4f} | {r['p_holm']:.4f} |")
    lines.extend(["", "Two-sided exact McNemar tests, with Holm correction across the overall pairwise Win@1 and Win@5 tests. Publication-date and quality/performance cuts are descriptive; publication dates do not prove a study was unseen. The reference proposer and judge share a model family. Calibration checks mapping against authored fixtures, not equal treatment of every real proposal.",
                  "", "## Unmatched proposals", "", "| Proposer | Unmatched | Total |", "|---|---:|---:|"])
    for model,r in groups["Overall"].items():
        lines.append(f"| {model} | {r['unmatched']} | {r['proposals']} |")
    lines.extend(["", "Unmatched means there is no tested counterpart in the key, not that the proposal failed.",
                  "", "## Winner ranks by case", "", "| Case | Sol xhigh | 5.6 xhigh | 5.6 max | Measured winner | Source |",
                  "|---|---:|---:|---:|---|---|"])
    for cid in ev.EXPANSION:
        a = ans[cid]
        ranks = []
        for model in MODELS:
            ranks.append(str(next((i for i, label in enumerate(rows[model][cid]["labels"], 1)
                                  if label in a["winners"]), "—")) if cid in rows[model] else "Not scored")
        winner = next(r["name"].replace("|", r"\|") for r in a["interventions"] if r["id"] in a["winners"])
        lines.append(f"| {cid} | {' | '.join(ranks)} | {winner} | [Study]({a['source']['url']}) |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("blind", "collect", "replay"))
    parser.add_argument("--work", type=Path, default=ROOT.parent)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--partial", action="store_true")
    ns = parser.parse_args()
    if ns.command == "blind":
        blind(ns.work, partial=ns.partial)
        return
    if ns.command == "collect":
        collect(ns.work, ns.results, partial=ns.partial)
    summary, rows = comparison(replay(ns.results, partial=ns.partial))
    text = report(summary, rows)
    if ns.command == "collect":
        (ns.results / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (ns.results / "report.md").write_text(text, encoding="utf-8")
    else:
        assert summary == json.loads((ns.results / "summary.json").read_text(encoding="utf-8"))
        assert text == (ns.results / "report.md").read_text(encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
