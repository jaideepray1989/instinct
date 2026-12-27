"""Standalone format checker and file handoff for one participant directory."""

import json
import sys
import time
from pathlib import Path


def parse(text, rules, previous=None):
    lines = text.strip().splitlines()
    if len(lines) != len(rules):
        raise ValueError(f"Expected {len(rules)} rows, found {len(lines)}")
    rows = []
    n = 1 if previous is not None else 3
    for i, (line, rule) in enumerate(zip(lines, rules, strict=True), 1):
        prefix = f"Row {i:02}"
        body, sep, check = line.partition("|")
        fields = body.split(maxsplit=n + 2)
        if (
            not sep
            or len(fields) != n + 3
            or not check.strip()
            or fields[0] != f"{i:02}"
        ):
            raise ValueError(
                prefix + " needs an ID, codes, tag, hypothesis | observation"
            )
        codes = fields[1 : n + 1]
        tag, why = fields[-2:]
        if tag not in ["-", *rule["tags"]]:
            raise ValueError(f"{prefix} unknown attribution {tag}")
        used = set(rule["used"])
        if previous is not None:
            used.update(previous[i - 1]["codes"])
        for code in codes:
            if code in used:
                raise ValueError(f"{prefix} repeated {code}")
            if (
                len(code) != len(rule["shape"])
                or not code.isascii()
                or not code.isdecimal()
                or any(int(j) >= s for j, s in zip(code, rule["shape"], strict=True))
            ):
                raise ValueError(f"{prefix} invalid {code}")
            used.add(code)
        rows.append({"codes": codes, "tag": tag, "why": why, "check": check.strip()})
    return rows


def main():
    final = sys.argv[1:] == ["final"]
    if final and not Path("feedback.txt").exists():
        raise ValueError("Wait for feedback first")
    prior = json.loads(Path("batch.json").read_text()) if final else None
    path = Path("final.txt" if final else "picks.txt")
    rows = parse(path.read_text(), json.loads(Path("rules.json").read_text()), prior)
    output = Path("last.json" if final else "batch.json")
    if output.exists():
        if json.loads(output.read_text()) != rows:
            raise ValueError("Cannot change submitted choices")
    else:
        tmp = output.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows))
        tmp.rename(output)
    print("Accepted", len(rows), "cases", flush=True)
    if not final:
        for _ in range(1200):
            if Path("feedback.txt").exists():
                print("Read feedback.txt before your last edit.")
                return
            time.sleep(0.5)
        print("Still waiting for the evaluator. Run this command again.")


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
