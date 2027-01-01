"""Append-only operator sessions. Participants receive one exported packet at a time."""

import json
from pathlib import Path

from .catalog import ROOT, digest
from .protocol import STAGES, advance, packet, start
from .validation import validate

REFERENCE = ROOT / "results" / "panel.json"


def _distinct(items):
    if len(items) != len(dict(items)):
        raise ValueError("Duplicate JSON key")
    return dict(items)


def load(path):
    return json.loads(
        Path(path).read_text(encoding="utf8"), object_pairs_hook=_distinct
    )


def save(path, obj):
    body = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))
    with Path(path).open("x", encoding="utf8") as f:
        f.write(body + "\n")


def private(path):
    path = Path(path).resolve()
    if path.is_relative_to(ROOT.parents[1]):
        raise ValueError("Use an evaluator directory outside the repository")
    return path


def begin(folder, panel_path, count=0, setting="raw", draw=0):
    folder = private(folder)
    panel = load(panel_path)
    validate(panel)
    state = start(panel, count, setting, draw)
    folder.mkdir(parents=True, exist_ok=False, mode=0o700)
    save(
        folder / "study.json", {"path": str(Path(panel_path).resolve()), "state": state}
    )
    return state


def restore(folder):
    folder = Path(folder)
    meta = load(folder / "study.json")
    item = meta["state"]
    panel = load(meta["path"])
    state = start(panel, item["count"], item["setting"], item["draw"])
    if state != item:
        raise ValueError("Panel or study settings changed")
    gap = False
    for stage in STAGES:
        path = folder / (stage + ".json")
        if not path.exists():
            gap = True
            continue
        step = load(path)
        if gap or step["previous"] != digest(state):
            raise ValueError("Missing or altered earlier stage")
        state = advance(state, step["answers"])
        if step["receipt"] != digest(state):
            raise ValueError("Stage receipt does not match")
    return panel, state


def export(folder, destination):
    panel, state = restore(folder)
    save(destination, packet(panel, state))


def submit(folder, answers):
    _, state = restore(folder)
    new = advance(state, answers)
    stage = STAGES[len(state["rounds"])]
    save(
        Path(folder) / (stage + ".json"),
        {"answers": answers, "previous": digest(state), "receipt": digest(new)},
    )
    return new.get("commitment", digest(new))
