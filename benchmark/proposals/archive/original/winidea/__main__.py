# Instinct adapts the Apache-2.0 WinningIdeaBench CLI with case filters and stricter matching.
"""Command line: python -m winidea {validate,run,judge,check-judge,report}"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

from . import core, providers, scoring


def _parallel(jobs, fn, workers, saved=0):
    """Run fn over jobs and report progress. Returns 0, 3 if some results are missing, or 1 if there are none at all."""
    failed = 0
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(fn, j): j for j in jobs}
        for n, f in enumerate(as_completed(futures), 1):
            try:
                note = f.result()
            # Keep independent jobs running across provider errors.
            except Exception as e:  # noqa: BLE001
                failed, note = failed + 1, f"FAILED {futures[f][:2]}: {e}"
            print(f"[{n}/{len(jobs)}] {note}", file=sys.stderr)
    if failed:
        print(
            f"{failed} failed; run the same command again to retry only those",
            file=sys.stderr,
        )
    return 0 if not failed else 3 if saved or failed < len(jobs) else 1


def cmd_validate(_):
    problems = core.validate()
    print(
        "\n".join(problems)
        or f"ok: {len(core.load_cases())} cases, {len(core.load_gold())} judge test items"
    )
    return bool(problems)


def cmd_run(a):
    cases, out = core.load_cases(), Path(a.out)
    explicit = set(a.case or ())
    unknown = explicit - cases.keys()
    if unknown:
        raise SystemExit("Unknown case(s): " + ", ".join(sorted(unknown)))
    if a.after:
        try:
            after = date.fromisoformat(a.after).isoformat()
        except ValueError:
            raise SystemExit("--after must be a date in YYYY-MM-DD format") from None
        answers = core.load_answers()
    else:
        after = None
    selected = [
        cid
        for cid, case in cases.items()
        if (not explicit or cid in explicit)
        and (not a.track or case["track"] == a.track)
        and (not after or answers[cid]["source"]["published"] > after)
    ]
    if not selected:
        raise SystemExit("No cases match the requested filters")
    selected_set = set(selected)
    name = a.name or a.model.partition(":")[2] + (f" ({a.effort})" if a.effort else "")
    done = (
        {(r["case_id"], r["sample"]) for r in core.read_jsonl(out)}
        if out.exists()
        else set()
    )

    def save(cid, sample, text, usage=None, seconds=None):
        ideas = core.parse_ideas(text)
        core.append_jsonl(
            out,
            {
                "case_id": cid,
                "sample": sample,
                "model": name,
                "ideas": ideas,
                "text": text,
                "usage": usage,
                "seconds": seconds,
            },
        )
        return f"{cid} #{sample}: {len(ideas)} ideas"

    if a.model.startswith("replay:"):
        for r in core.read_jsonl(a.model[7:]):
            if (
                r["case_id"] in selected_set
                and (r["case_id"], r.get("sample", 1)) not in done
            ):
                print(
                    save(r["case_id"], r.get("sample", 1), r["text"]), file=sys.stderr
                )
        return 0
    jobs = [
        (c, s) for s in range(1, a.samples + 1) for c in selected if (c, s) not in done
    ]
    return _parallel(
        jobs,
        lambda j: save(
            *j, *providers.call(a.model, core.generate_prompt(cases[j[0]]), a.effort)
        ),
        a.workers,
        len(done),
    )


def _labels(judges, case, answer, proposals, effort):
    votes, valid = {}, {x["id"] for x in answer["interventions"]}
    for j in judges:
        labels = core.parse_matches(
            providers.call(j, core.judge_prompt(case, answer, proposals), effort)[0],
            len(proposals),
            valid,
        )
        if labels is None:
            raise RuntimeError(f"unusable reply from judge {j}")
        votes[j] = labels
    return core.majority(list(votes.values())), votes


def cmd_judge(a):
    cases, answers, out = core.load_cases(), core.load_answers(), Path(a.out)
    done = (
        {(r["case_id"], r["sample"], r["model"]) for r in core.read_jsonl(out)}
        if out.exists()
        else set()
    )
    jobs = [
        (r["case_id"], r["sample"], r)
        for f in a.runs
        for r in core.read_jsonl(f)
        if (r["case_id"], r["sample"], r["model"]) not in done
    ]

    def one(job):
        cid, sample, r = job
        proposals = [f"{i['title']}: {i['change']}" for i in r["ideas"]]
        labels, votes = (
            _labels(a.judge, cases[cid], answers[cid], proposals, a.effort)
            if proposals
            else ([], {})
        )
        core.append_jsonl(
            out,
            {
                "case_id": cid,
                "sample": sample,
                "model": r["model"],
                "ideas": r["ideas"],
                "labels": labels,
                "votes": votes,
            },
        )
        return f"{r['model']} {cid} #{sample}: {' '.join(labels) or 'invalid'}"

    return _parallel(jobs, one, a.workers, len(done))


def judge_accuracy(pairs, answers):
    """pairs: (gold item, predicted label)."""
    n = len(pairs)
    win = lambda g, x: x in answers[g["case_id"]]["winners"]
    pos = [(g, p) for g, p in pairs if g["is_winner"]]
    neg = [(g, p) for g, p in pairs if not g["is_winner"]]
    return {
        "items": n,
        "label accuracy": sum(g["label"] == p for g, p in pairs) / n,
        "winners recognised": sum(win(g, p) for g, p in pos) / len(pos),
        "false wins": sum(win(g, p) for g, p in neg) / len(neg),
    }


def cmd_check_judge(a):
    cases, answers, groups, pairs = core.load_cases(), core.load_answers(), {}, []
    for g in core.load_gold():
        groups.setdefault(g["case_id"], []).append(g)

    def one(job):
        cid, items = job
        labels, _ = _labels(
            a.judge, cases[cid], answers[cid], [g["idea"] for g in items], a.effort
        )
        pairs.extend(zip(items, labels))
        return cid

    status = _parallel(list(groups.items()), one, a.workers)
    if pairs:
        print(
            "\n".join(
                f"{k}: {v if isinstance(v, int) else f'{v:.1%}'}"
                for k, v in judge_accuracy(pairs, answers).items()
            )
        )
    return status


def cmd_report(a):
    rows = [r for f in a.judged for r in core.read_jsonl(f)]
    print(
        scoring.report(rows, core.load_answers(), core.load_cases(), a.after, a.versus)
    )
    return 0


def main():
    p = argparse.ArgumentParser(prog="winidea", description=__doc__)
    sub = p.add_subparsers(required=True)

    def add(name, fn, *flags):
        s = sub.add_parser(name)
        s.set_defaults(fn=fn)
        for args, kw in flags:
            s.add_argument(*args, **kw)

    effort = (["--effort"], {"help": "reasoning effort, passed through unchanged"})
    workers = (["--workers"], {"type": int, "default": 4})
    judge = (
        ["--judge"],
        {
            "action": "append",
            "required": True,
            "help": "judge model; repeat for a majority panel",
        },
    )
    out = (["--out"], {"required": True})
    add("validate", cmd_validate)
    add(
        "run",
        cmd_run,
        (
            ["--model"],
            {
                "required": True,
                "help": "openai:, chat:, anthropic:, copilot: or replay: plus a model id or file",
            },
        ),
        effort,
        out,
        (["--name"], {"help": "label used in reports"}),
        (["--samples"], {"type": int, "default": 1}),
        (["--track"], {"choices": ["quality", "performance"]}),
        (
            ["--case"],
            {
                "action": "append",
                "help": "only this case identifier; repeat to add cases",
            },
        ),
        (
            ["--after"],
            {
                "help": "only cases whose primary source was published later than YYYY-MM-DD"
            },
        ),
        workers,
    )
    add("judge", cmd_judge, (["runs"], {"nargs": "+"}), judge, effort, out, workers)
    add("check-judge", cmd_check_judge, judge, effort, workers)
    add(
        "report",
        cmd_report,
        (["judged"], {"nargs": "+"}),
        (["--after"], {"help": "only cases published after YYYY-MM-DD"}),
        (
            ["--versus"],
            {
                "nargs": 2,
                "metavar": ("A", "B"),
                "help": "also compare two models over all efforts: runs named 'A <effort>' minus runs named 'B <effort>'",
            },
        ),
    )
    a = p.parse_args()
    sys.exit(int(a.fn(a)))


if __name__ == "__main__":
    main()
