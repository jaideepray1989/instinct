"""Regenerate all inference from the paired task CSV alone."""

import csv

from analyze import OUT, summary

if __name__ == "__main__":
    with (OUT / "paired.csv").open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for a in "ABCD":
            r[a] = int(r[a])
    assert len({(r["draw"], r["task"]) for r in rows}) == len(rows) == 147
    summary(rows)
