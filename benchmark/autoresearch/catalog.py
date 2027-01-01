"""A dependency-free task index. Generate it from the same registry used for training."""

import argparse
import hashlib
import json

from .spec import CONFIGS, PROTOCOL, SUITES

INDEX = CONFIGS / "catalog.json"
SAMPLE = CONFIGS / "sample.json"


def digest(value):
    body = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


def build():
    from . import challenge, engine, judge, plateau, research, scoring, study

    tasks = {}
    for key in engine.task_ids():
        task = engine.TASKS[key]
        prefix = {"plateau": plateau.PREFIX, "discovery": 2}.get(task.suite, 1)
        limit = len(research.ARMS) if task.suite == "interactions" else PROTOCOL.trials
        tasks[key] = {
            "metric": task.metric,
            "track": task.track,
            "edits": limit - prefix,
            "prefix": prefix,
            "workloads": 2 if task.suite in ("discovery", "interactions") else 1,
            "private": task.policy.private,
            "refits": judge.refit_count(task),
            "protocol": study.fingerprint(task),
        }
    return {"scoring": scoring.RULE_ID, "discovery": challenge.RULE_ID, "tasks": tasks}


def read(*, verify=False):
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    if verify and index != build():
        raise ValueError(
            "Catalog differs from the current evaluator. Review the protocol change."
        )
    return index


def select(index, *, sample=False, suite=None, tasks=None):
    entries = index["tasks"]
    if sample:
        keys = json.loads(SAMPLE.read_text(encoding="utf-8"))
    elif tasks is not None:
        keys = tasks
    else:
        keys = [k for k in entries if not suite or k.split(".")[0] == suite]
    if not keys or len(set(keys)) != len(keys) or set(keys) - entries.keys():
        raise ValueError(
            "Expected distinct current task IDs. See python -m benchmark list."
        )
    return list(keys)


def describe(index, key):
    """Reuse the published task introduction. Keep explanatory text outside protocol hashes."""
    spec = index["tasks"][key]
    suite, family, name = key.split(".")
    path = INDEX.parents[1] / suite / spec["track"] / family / (name + ".md")
    page = path.read_text(encoding="utf-8")
    heading, _, question = page.partition("\n## ")
    section, _, paragraphs = question.partition("\n\n")
    if section not in ("Experiment", "Research question") or f"`{key}`" not in heading:
        raise ValueError(f"Missing task description for {key}")
    return {
        "title": heading.splitlines()[0].removeprefix("# "),
        "problem": paragraphs.split("\n\n", 1)[0].strip(),
        "page": path.relative_to(INDEX.parents[3]).as_posix(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="replace the generated catalog"
    )
    args = parser.parse_args()
    if args.write:
        INDEX.write_text(json.dumps(build(), indent=2) + "\n", encoding="utf-8")
    catalog = read(verify=True)
    print(
        f"Verified {len(catalog['tasks'])} tasks in {len(SUITES)} suites. Catalog {digest(catalog)}"
    )


if __name__ == "__main__":
    main()
