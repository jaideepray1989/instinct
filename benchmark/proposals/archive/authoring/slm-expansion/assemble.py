"""Audit candidate rows and build a balanced, versioned SLM expansion."""
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ORIG = HERE.parent / "slm-pilot"
DEST = HERE.parent / "candidate-build"
TYPES = ("cases", "answers", "judge_gold")


def read(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def source_key(a):
    return " ".join(a["source"]["title"].lower().split())


def cohort(src):
    published = src["published"]
    if published > "2026-10-31":
        return "Published after October 2026"
    if published >= "2026-07-01":
        return "July–October 2026"
    return "Retrospective (before July 2026)"


def winner(a):
    return next(x for x in a["interventions"] if x["id"] == a["winners"][0])


def pack(base):
    rows = {key: read(base / (key + ".jsonl")) for key in TYPES}
    gold = defaultdict(list)
    for g in rows["judge_gold"]:
        gold[g["case_id"]].append(g)
    cases = {c["id"]: c for c in rows["cases"]}
    answers = {a["id"]: a for a in rows["answers"]}
    if not (cases.keys() == answers.keys() == gold.keys()):
        raise ValueError("Case sets differ across files")
    if len(cases) != len(rows["cases"]) or len(answers) != len(rows["answers"]):
        raise ValueError("Duplicate case ID")
    return {cid: (c, answers[cid], gold[cid]) for cid, c in cases.items()}


def inspect(cid, c, a, gg):
    """Check records before deciding which to release."""
    errs = []
    if c["track"] not in ("quality", "performance") or c["group"] != "slm-architecture-" + c["track"]:
        errs.append("bad track/group")
    s = a.get("source", {})
    try:
        d = date.fromisoformat(s["published"])
        if d.isoformat() != s["published"] or d > date(2026, 12, 26):
            errs.append("invalid date")
    except (TypeError, ValueError, KeyError):
        errs.append("invalid date")
    if not s.get("url", "").startswith("https://") or not s.get("title") or not s.get("locator"):
        errs.append("incomplete source")
    if not a.get("notes") or not a.get("evidence") or not a.get("metric") or not a.get("design"):
        errs.append("incomplete methods")
    q = " ".join((c["situation"], c["objective"], *c["constraints"])).casefold()
    if s.get("title", "?").casefold() in q or s.get("url", "?").casefold() in q:
        errs.append("paper revealed in question")
    ints = a["interventions"]
    if len(ints) < 2 or len({x["id"] for x in ints}) != len(ints):
        errs.append("too few distinct alternatives")
    wins = [x["id"] for x in ints if x["effect"] == max(i["effect"] for i in ints)]
    if len(wins) != 1 or wins != a["winners"] or max(x["effect"] for x in ints) <= 0:
        errs.append("no unique positive winner")
    if {g["item"] for g in gg} != {1, 2, 3} or len(gg) != 3:
        errs.append("invalid calibration fixture count")
    labels = set(w["id"] for w in ints)
    if {g["label"] for g in gg} - (labels | {"NONE"}) or any(g["is_winner"] != (g["label"] in wins) for g in gg):
        errs.append("incorrect calibration label")
    if len({g["label"] for g in gg}) != 3 or not set(wins) <= {g["label"] for g in gg} or not any(g["label"] == "NONE" for g in gg):
        errs.append("missing winner, alternative, or near miss")
    if cid not in {"slm-q01", "slm-q02", "slm-p01"}:
        base, md = a.get("baseline_value"), a.get("metric_direction")
        if not isinstance(base, (int, float)) or md not in ("higher", "lower"):
            errs.append("missing numeric baseline or direction")
        else:
            for w in ints:
                v = w.get("measured_value")
                if not isinstance(v, (int, float)):
                    errs.append(f"missing numeric measurement for {w['id']}")
                    continue
                expect = (Decimal(str(v)) - Decimal(str(base))) * (1 if md == "higher" else -1)
                if abs(expect - Decimal(str(w["effect"]))) > Decimal("0.00000001"):
                    errs.append(f"effect not equal to published-cell difference for {w['id']}")
    return errs


def values(a):
    return f"{a['baseline_value']:g} → {winner(a)['measured_value']:g}"


def escaped(txt):
    return str(txt).replace("|", r"\|").replace("\n", " ")


def catalog(rows, old):
    out = ["# SLM IdeaBench case catalog", "",
           "**Answer key preview.** It lists measured winners and should not be given to a model taking the benchmark.",
           "Read `data/cases.jsonl` for only the blind questions. All comparisons are local to the cited test setup.",
           "Publication dates are useful filters, not evidence that a case was unseen by a model.", ""]
    for track in ("quality", "performance"):
        out += [f"## {track.capitalize()}", "",
                "| Case | Engineering decision | Metric (baseline → best) | Source date |",
                "|---|---|---|---|"]
        for cid, (c, a, _) in rows.items():
            if c["track"] == track:
                out += [f"| [{cid}](#{cid}) | {escaped(c['domain'])} | {escaped(a['metric'])}: {values(a)} | {a['source']['published']} |"]
        out += [""]
    out += ["## Evidence and limits", ""]
    for cid, (c, a, _) in rows.items():
        s = a["source"]
        out += [f'<a id="{cid}"></a>', f"### {cid} — {c['domain']}", "",
                f"**Decision.** {c['objective']}", "",
                f"**Primary evidence.** [{s['title']}]({s['url']}), {s['published']}. {s['locator']}", "",
                f"**Measurement.** {a['metric']}. Reference: {a['baseline_name']} ({a['baseline_value']:g}).",
                f"Comparison design: {a['design'].replace('_', ' ')}.",
                f"Case cohort: {cohort(s)}." + (" Original pilot case." if cid in old else ""), "",
                "| Tested change | Measured value | Improvement vs. reference |",
                "|---|---:|---:|"]
        for v in a["interventions"]:
            tag = "**" if v["id"] in a["winners"] else ""
            out += [f"| {tag}{escaped(v['name'])}{tag} | {v['measured_value']:g} | {v['effect']:+g} {escaped(a['effect_unit'])} |"]
        out += ["", f"**Limit.** {a['notes']}", ""]
    return "\n".join(out) + "\n"


found = {}
for d in sorted(p for p in HERE.iterdir() if p.is_dir()):
    if not all((d / (key + ".jsonl")).exists() for key in TYPES):
        continue
    try:
        p = pack(d)
        for cid, record in p.items():
            if cid in found:
                raise ValueError(f"Duplicate shared ID {cid}")
            found[cid] = record
    except (OSError, ValueError, KeyError) as e:
        print(f"{d.name}: {e}", file=sys.stderr)

if len(sys.argv) == 1:
    for cid, (c, a, gg) in sorted(found.items()):
        bad = inspect(cid, c, a, gg)
        print(cid, "ERR " + "; ".join(bad) if bad else "OK", a["source"]["published"], c["domain"],
              a["source"]["title"], values(a), a["source"]["locator"], sep="\t")
    raise SystemExit(0)

selected = sys.argv[1:]
if not 24 <= len(set(selected)) == len(selected) <= 30:
    raise SystemExit("Select 24–30 distinct additional cases")
pilot = pack(ORIG / "data")
tracks = Counter(c["track"] for c, _, _ in pilot.values())
source_counts = Counter(source_key(a) for _, a, _ in pilot.values())
rows = dict(pilot)
new_count = Counter()
for prior_id in selected:
    c, a, gg = found[prior_id]
    bad = inspect(prior_id, c, a, gg)
    if bad:
        raise SystemExit(f"{prior_id}: " + "; ".join(bad))
    track = c["track"]
    tracks[track] += 1
    new_count[track] += 1
    cid = f"slm-{track[0]}{tracks[track]:02}"
    canonical_variants = [dict(v, direction="positive" if v["effect"] > 0 else "negative" if v["effect"] < 0 else "none")
                          for v in a["interventions"]]
    rows[cid] = (dict(c, id=cid), dict(a, id=cid, interventions=canonical_variants),
                 [dict(g, case_id=cid) for g in gg])
    source_counts[source_key(a)] += 1
assert all(9 <= v for v in new_count.values()) and set(new_count) == {"quality", "performance"}
assert max(source_counts.values()) <= 3, source_counts.most_common(5)
added = [n for n in rows if n not in pilot]
data = DEST / "data"
data.mkdir(parents=True, exist_ok=True)
flat = (
    [rows[n][0] for n in added],
    [rows[n][1] for n in added],
    [g for n in added for g in rows[n][2]],
)
for name, tail in zip(TYPES, flat):
    f = name + ".jsonl"
    head = (ORIG / "data" / f).read_text(encoding="utf-8")
    if head and not head.endswith("\n"):
        head += "\n"
    (data / f).write_text(head + "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in tail), encoding="utf-8")

stats = dict(
    edition="SLM architecture expansion",
    case_count=len(rows),
    distinct_sources=len(source_counts),
    new_count=len(added),
    tracks=dict(tracks),
    added_tracks=dict(new_count),
    cohorts=dict(Counter(cohort(a["source"]) for _, a, _ in rows.values())),
    added_cohorts=dict(Counter(cohort(rows[n][1]["source"]) for n in added)),
    added_cases=added,
    recorded_pilot_cases=list(pilot),
    scored_expansion_cases=[],
)
(data / "release.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
(DEST / "case-catalog.md").write_text(catalog(rows, set(pilot)), encoding="utf-8")
print(json.dumps(stats, indent=2, ensure_ascii=False))
