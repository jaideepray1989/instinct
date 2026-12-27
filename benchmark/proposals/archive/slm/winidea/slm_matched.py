"""Prepare, collect, and replay the matched-case SLM proposer extension."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

from . import core, scoring, slm_compare as old, slm_expansion_eval as ev, slm_pilot


ROOT = ev.ROOT
DEST = ROOT / "results" / "matched-models"
ORIGINAL = ROOT / "results" / "comparison"
NEW = {"o55": "Opus 5.5 xHigh", "s61": "GPT-6.1 Sol xHigh"}
NAMES = dict(zip(old.MODELS, ("GPT-6.2 Sol xHigh", "Opus 5.6 xHigh", "Opus 5.6 Max")))
METRICS = ("win@1", "win@5")
MISSING = {"filtered", "not_returned", "runtime_error", "invalid_response"}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cohort():
    source = read_json(ORIGINAL / "run-manifest.json")
    ids = tuple(source["same_case_subsets"])
    assert len(ids) == len(set(ids)) == 12
    assert all(set(s["scored_cases"]) == set(ids) and
               not set(s["no_returned_response"]) & set(ids) for s in source["settings"])
    return ids


def validate(text):
    items = json.loads(text)["ideas"]
    if (len(items) != scoring.K or
            any(type(x.get("rank")) is not int or
                not all(isinstance(x.get(k), str) and x[k].strip() for k in ("title", "change", "why"))
                for x in items) or
            sorted(x["rank"] for x in items) != list(range(1, scoring.K + 1))):
        raise ValueError("Expected five ranked ideas with nonempty titles, changes, and reasons")


def load_proposals(work, model_key):
    replies, invalid = {}, {}
    for cid in cohort():
        src = work / "proposers" / model_key / cid.removeprefix("slm-") / "reply.json"
        if not src.is_file():
            continue
        text = src.read_text(encoding="utf-8")
        try:
            validate(text)
        except (TypeError, ValueError, KeyError, AttributeError):
            invalid[cid] = "invalid_response"
        else:
            replies[cid] = dict(case_id=cid, model=NEW[model_key], sample=1, text=text)
    return replies, invalid


def jobs():
    ids = cohort()
    batches = [ids[i:i+4] for i in range(0, len(ids), 4)]
    ordered = sorted(itertools.product(NEW, range(len(batches))),
                     key=lambda x: hashlib.sha256(f"slm-matched-1:{x}".encode()).hexdigest())
    return {f"{i:02}": (key, batches[batch]) for i, (key, batch) in enumerate(ordered, 1)}


def sheet(replies, ids):
    return slm_pilot.blind_sheet(list(ev.material(old.projection(replies), ids))) + "\n"


def prepare(work, complete_only=False):
    replies = {k: load_proposals(work, k)[0] for k in NEW}
    for n, (key, intended) in jobs().items():
        ids = [c for c in intended if c in replies[key]]
        if not ids or (complete_only and len(ids) != len(intended)):
            continue
        path = work / "judges" / n / "question.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        content = sheet(replies[key], ids)
        if path.exists() and path.read_text(encoding="utf-8") != content:
            raise ValueError(f"Frozen blind sheet {n} would change")
        path.write_text(content, encoding="utf-8")
        print(f"Blind sheet {n}: {len(ids)} cases", flush=True)


def score(replies, judges, key):
    rows, cal = [], []
    for n, text in judges.items():
        model, intended = jobs()[n]
        assert model == key
        ids = [c for c in intended if c in replies]
        r, g = ev.score_blinded(old.projection(replies), {n: text}, batches={n: ids})
        rows.extend(dict(row, model=NEW[key]) for row in r)
        cal.extend(g)
    assert len(rows) == len({r["case_id"] for r in rows})
    order = {c: i for i, c in enumerate(cohort())}
    rows.sort(key=lambda r: order[r["case_id"]])
    cal.sort(key=lambda r: (order[r["case_id"]], r["item"]))
    return rows, cal


def collect(work):
    notes = read_json(work / "missing.json") if (work / "missing.json").exists() else {}
    ids = cohort()
    assert set(notes) <= NEW.keys()
    manifest = dict(eligible=list(ids), full_expansion_cases=len(ev.EXPANSION),
                    not_attempted_by_new_models=[c for c in ev.EXPANSION if c not in ids],
                    judge=NAMES[ev.MODEL], models={})
    for key, name in NEW.items():
        target = DEST / key
        target.mkdir(parents=True, exist_ok=True)
        replies, invalid = load_proposals(work, key)
        judges = {}
        for n, (model, intended) in jobs().items():
            if model != key:
                continue
            d = work / "judges" / n
            j = d / "reply.json"
            if j.is_file():
                chosen = [c for c in intended if c in replies]
                assert (d / "question.txt").read_text(encoding="utf-8") == sheet(replies, chosen)
                judges[n] = j.read_text(encoding="utf-8")
        rows, cal = score(replies, judges, key)
        used = {r["case_id"] for r in rows}
        reference = notes.get(key, {})
        assert set(reference) <= set(ids) - replies.keys()
        assert set(reference.values()) <= MISSING
        state = {c: ("scored" if c in used else "unjudged" if c in replies else
                     invalid.get(c, reference.get(c, "not_returned"))) for c in ids}
        manifest["models"][name] = {"attempted": list(ids), "status_by_case": state}
        ev.write_jsonl(target / "replies.jsonl", replies.values())
        ev.write_jsonl(target / "judged.jsonl", rows)
        ev.write_jsonl(target / "calibration.jsonl", cal)
        write_json(target / "blind-judge-raw.json", judges)
    write_json(DEST / "run-manifest.json", manifest)


def replay():
    ids = cohort()
    cases, answers = core.load_cases(), core.load_answers()
    manifest = read_json(DEST / "run-manifest.json")
    assert manifest["eligible"] == list(ids)
    models = {NAMES[name]: data for name, data in old.replay(ORIGINAL, partial=True).items()}
    status = {name: {c: "scored" for c in ids} for name in models}
    for key, name in NEW.items():
        src = DEST / key
        raw = core.read_jsonl(src / "replies.jsonl")
        replies = {r["case_id"]: r for r in raw}
        assert len(raw) == len(replies) and set(replies) <= set(ids)
        for cid, r in replies.items():
            assert r["case_id"] == cid and r["model"] == name and r["sample"] == 1
            validate(r["text"])
        rows, cal = score(replies, read_json(src / "blind-judge-raw.json"), key)
        assert rows == core.read_jsonl(src / "judged.jsonl")
        assert cal == core.read_jsonl(src / "calibration.jsonl")
        m = manifest["models"][name]
        assert m["attempted"] == list(ids) and set(m["status_by_case"]) == set(ids)
        status[name] = m["status_by_case"]
        assert {c for c, v in status[name].items() if v == "scored"} == {r["case_id"] for r in rows}
        assert {c for c, v in status[name].items() if v in {"scored", "unjudged"}} == set(replies)
        models[name] = rows, cal
    values = {name: {r["case_id"]: scoring.score(answers[r["case_id"]], r["labels"])
                     for r in rows if r["case_id"] in ids} for name, (rows, _) in models.items()}
    for name in models:
        assert set(values[name]) == {c for c, v in status[name].items() if v == "scored"}
    cohorts = {"Overall": ids, **{track.title(): tuple(c for c in ids if cases[c]["track"] == track)
                                for track in ("quality", "performance")}}
    groups = {}
    for label, selected in cohorts.items():
        groups[label] = {}
        for name, (_, cal) in models.items():
            state = [status[name][c] for c in selected]
            r = [values[name][c] for c in selected if c in values[name]]
            fixtures = [x for x in cal if x["case_id"] in selected]
            groups[label][name] = dict(
                eligible=len(selected), scored=len(r), blocked=state.count("filtered"),
                other_missing=len(selected)-len(r)-state.count("filtered"),
                win1=sum(int(v["win@1"]) for v in r), win5=sum(int(v["win@5"]) for v in r),
                gain5=sum(v["gain@5"] for v in r)/len(r) if r else None,
                calibration_correct=sum(x["correct"] for x in fixtures), calibration_total=len(fixtures))
    pairs = []
    for left, right in itertools.combinations(models, 2):
        if left not in NEW.values() and right not in NEW.values():
            continue
        common = [c for c in ids if c in values[left] and c in values[right]]
        if not common:
            continue
        for metric in METRICS:
            l, r = ([values[n][c][metric] for c in common] for n in (right, left))
            plus, minus, p = old.paired_exact(l, r)
            pairs.append(dict(model=right, reference=left, metric=metric, cases=len(common),
                              model_only=plus, reference_only=minus,
                              delta=(plus-minus)/len(common), p_exact=p))
    for test, p in zip(pairs, old.holm([x["p_exact"] for x in pairs])):
        test["p_holm"] = p
    detail = {}
    for name, (rows, _) in models.items():
        detail[name] = {r["case_id"]: next((i for i, x in enumerate(r["labels"], 1)
                       if x in answers[r["case_id"]]["winners"]), None) for r in rows if r["case_id"] in ids}
    full = {}
    for name in NAMES.values():
        rows, _ = models[name]
        metrics = [scoring.score(answers[r["case_id"]], r["labels"]) for r in rows]
        full[name] = dict(scored=len(metrics), blocked=len(ev.EXPANSION)-len(metrics),
                          win1=sum(int(r["win@1"]) for r in metrics),
                          win5=sum(int(r["win@5"]) for r in metrics),
                          gain5_zero_credit=sum(r["gain@5"] for r in metrics)/len(ev.EXPANSION))
    return dict(groups=groups, comparisons=pairs, ranks=detail, status=status,
                historical_full_cohort=full)


def report(s):
    lines = ["# SLM IdeaBench — additional models on matched cases", "",
             "The original comparison defined this fixed cohort; the other expansion cases were not tested in this run. "
             "Each new setting used one closed-book session and the same five-idea prompt per case. "
             "Separate GPT-6.2 Sol xHigh sessions mapped shuffled ideas to anonymized tested variants without seeing "
             "model attribution, measured effects, proposal ranks, or winners. Original scores are reused as baselines.", ""]
    for label, models in s["groups"].items():
        lines += [f"## {label}", "", "| Model | Scored | Win@1 | Win@5 | Gain@5 | Blocked | Other missing | Calibration |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name, m in models.items():
            n, total = m["scored"], m["eligible"]
            gain = "—" if m["gain5"] is None else f"{m['gain5']:.1%}"
            lines.append(f"| {name} | {n}/{total} | {m['win1']}/{total} | {m['win5']}/{total} | {gain} | "
                         f"{m['blocked']}/{total} | {m['other_missing']}/{total} | "
                         f"{m['calibration_correct']}/{m['calibration_total']} |")
        lines.append("")
    lines += ["Win rates show hit counts out of the fixed eligible cohort; missing cases earn no hit credit and "
              "are not observed losses. Gain@5 averages the share of the measured winner's gain recovered by the "
              "best matched proposal, floored at zero, over scored cases only.", "",
              "## Paired comparisons", "",
              "| Model | Reference | Metric | Common cases | Model only | Reference only | Margin | Exact p | Holm p |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for x in s["comparisons"]:
        lines.append(f"| {x['model']} | {x['reference']} | {x['metric']} | {x['cases']} | {x['model_only']} | "
                     f"{x['reference_only']} | {x['delta']*100:+.1f} pp | {x['p_exact']:.4f} | {x['p_holm']:.4f} |")
    models = list(s["ranks"])
    lines += ["", "Two-sided exact McNemar tests, Holm-adjusted across the comparisons shown.", "",
              "## First measured-winner rank", "",
              "| Case | " + " | ".join(models) + " |",
              "|---|" + "---:|" * len(models)]
    for cid in cohort():
        ranks = [str(s["ranks"][m][cid] or "—") if cid in s["ranks"][m] else s["status"][m][cid] for m in models]
        lines.append(f"| {cid} | " + " | ".join(ranks) + " |")
    lines += ["", f"## Historical coverage scorecard ({len(ev.EXPANSION)} attempts per setting)", "",
              "This is the prior experiment, not a full-suite estimate for the new models. "
              "The new two settings did not attempt the excluded cases. Missing responses in the historical "
              "experiment earn no hit or gain credit here and are listed separately, not treated as observed failures.", "",
              "| Model | Win@1 | Win@5 | Blocked | Coverage-adjusted Gain@5 |",
              "|---|---:|---:|---:|---:|"]
    for name, row in s["historical_full_cohort"].items():
        n = len(ev.EXPANSION)
        lines.append(f"| {name} | {row['win1']}/{n} | {row['win5']}/{n} | {row['blocked']}/{n} | "
                     f"{row['gain5_zero_credit']:.1%} |")
    lines += ["", "This small, performance-heavy subset is not representative of the full suite. "
              "The judge was blind to attribution, but shares a family with the Sol proposers. "
              "Calibration tests matching accuracy on authored fixtures, not absence of judge bias. "
              "Unmatched ideas were not tested in the source study and need not be ineffective.", ""]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "collect", "replay"))
    p.add_argument("--work", type=Path)
    p.add_argument("--complete-only", action="store_true",
                   help="Prepare a sheet only when all of its proposals have arrived.")
    a = p.parse_args()
    if a.command in {"prepare", "collect"} and a.work is None:
        p.error("--work is required to prepare or collect")
    if a.command == "prepare":
        prepare(a.work, complete_only=a.complete_only)
        return
    if a.command == "collect":
        collect(a.work)
    s = replay()
    if a.command == "collect":
        write_json(DEST / "summary.json", s)
        (DEST / "report.md").write_text(report(s), encoding="utf-8")
    else:
        assert s == read_json(DEST / "summary.json")
        assert report(s) == (DEST / "report.md").read_text(encoding="utf-8")
    print(report(s), end="")


if __name__ == "__main__":
    main()
