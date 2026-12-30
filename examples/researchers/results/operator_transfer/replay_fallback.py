"""Replay the live fallback agent against the trusted transfer archive.

Run in a dedicated interpreter. The archived registry installs task definitions
in-process, and the independent author supplies trusted Python, not a sandbox.
Run without -O because the study and this audit rely on assertion checks.
"""

import argparse
import csv
import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch


def replay(flow, draw, task):
    """Route on opening availability only. Never consult panel assessments here."""
    from examples.researchers.evidence_blocks import fallback

    study = flow.study
    route = "E"
    stages = []
    edits = []

    def view(stage):
        return flow.doc(f"views/{stage}{draw}.json")

    def lookup(stage):
        stages.append(stage)
        return deepcopy(flow.doc(f"replies/{stage}{draw}.json")[task])

    def reader(packet):
        stage, field = (
            ("recall", "questions") if "questions" in packet else ("reflect", "cases")
        )
        original = view(stage)
        # The request digest covers all 14 questions in a batched review.
        expected = {**original, field: {"q": original[field][task]}}
        if stage == "reflect":
            expected["request"] = packet["request"]
        assert packet == expected
        return {"q": lookup(stage)}

    def independent(state, plans):
        nonlocal route
        assert {"state": state, "independent": plans} == view("design")[task]
        route = "N"
        return lookup("design")

    def decide(packet):
        stage = packet["stage"]
        if stage == "review":
            key = "R" + study.digest(packet)[:14]
            name = f"rank{draw}{packet['state']['through'] // 2}"
            assert packet == flow.doc(f"views/{name}.json")[key]
            stages.append(name)
            return deepcopy(flow.doc(f"replies/{name}.json")[key])
        if stage == "screen":
            # The original study supplied separate batch instructions in
            # screen.txt. Only the case payload is identical for this step.
            assert packet == dict(
                view(stage)[task], stage=stage, instructions=fallback.SCREEN
            )
        else:
            assert stage in ("adapt", "filter")
            assert packet == view(stage)[task]
        return lookup(stage)

    def draft(key, released):
        turn = (len(released) + 1) // 2
        assert key == task and len(edits) == 2 * (turn - 1)
        before = flow.prev(draw, task, turn, route)
        check = flow.agent_run._state(before["run"], before["names"], [])[1]
        assert check == released
        public = flow.display(task, before)
        name = "open" if turn == 1 else f"plan{draw}{turn}"
        request = task if turn < 3 else "Q" + study.digest([draw, task, public])[:12]
        assert public == flow.doc(f"views/{name}.json")[request]
        if turn == 3:
            assert request == flow.doc(f"common/draft{draw}.json")[route + task]
        return flow.plans(draw, task, turn, route)

    def session():
        return flow.doc(f"sessions/{draw}3{route}/{task}.json")["run"]

    def validation(problem, candidate, seeds, data):
        assert problem.id == task and tuple(seeds) == tuple(flow.engine.VALIDATION)
        row = session()["trials"][len(edits) + 2]
        assert row["candidate"] == candidate
        edits.append(row["trial"])
        if "error" in row:
            kind, message = row["error"].split(": ", 1)
            assert kind == "TimeoutError"
            raise TimeoutError(message)
        return deepcopy(row["validation"])

    with patch.object(study, "evaluate", validation):
        result = flow.policy.run(
            task,
            memory=flow.expanded_ranked.memory(reader),
            draft=draft,
            independent=independent,
            decide=decide,
        )
    actual = result["run"]
    assert actual == session() and edits == list(range(3, 9))
    assert actual["commitment"] == flow.doc("commitments.json")[route + draw + task]
    assert stages[:2] == ["recall", "reflect"]
    assert stages.count("screen") == stages.count("design") == int(route == "N")
    decisions = result["decisions"]
    slots = [
        2 * i for i, row in enumerate(decisions, 1) if row.get("action") == "replace"
    ]
    timeouts = [n - 2 for row in decisions for n in row.get("timeouts", [])]
    return {
        "task": task,
        "draw": draw,
        "arm": route,
        "commitment": actual["commitment"],
        "reviews": stages.count(f"rank{draw}2") + stages.count(f"rank{draw}3"),
        "slots": " ".join(map(str, slots)),
        "timeouts": " ".join(map(str, timeouts)),
        "edit": actual["lock"]["selected"] - 2,
    }, actual


def write(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not __debug__:
        raise SystemExit("Enable assertions for archive verification")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.study.resolve()))
    import flow

    assert flow.ROOT == args.study.resolve()
    assert len(set(flow.TASKS)) == 14 and flow.DRAWS == "123"
    paths = [replay(flow, d, t) for d in flow.DRAWS for t in flow.TASKS]
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "routes.csv", [item for item, _ in paths])
    print("Verified all 42 trajectories and commitments. Checking panel receipts.")
    # Check score reproduction only after every route is fixed.
    pairs = Path(__file__).with_name("paired.csv")
    with pairs.open() as file:
        scores = {(r["task"], r["draw"]): r for r in csv.DictReader(file)}
    for row, run in paths:
        task, draw, arm = row["task"], row["draw"], row["arm"]
        receipt = flow.get(f"results/{draw}/{task}.json")[arm]
        outcome = flow.challenge.assess(run, receipt["packs"])
        assert outcome == receipt["assessment"]
        assert outcome["points"] == float(scores[task, draw][arm])
    print("All 84 panel receipts agree.")


if __name__ == "__main__":
    main()
