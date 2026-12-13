"""Exploratory leave-one-pair-out diagnostic from the published test scores."""
import csv
from statistics import mean

from design import OUT


def influence():
    with (OUT/"pairs.csv").open() as fp:
        rows = [r for r in csv.DictReader(fp) if r["metric"]=="test6"]
    for omitted in rows:
        others = [r for r in rows if r is not omitted]
        control = mean(float(r["no_kb"]) for r in others)
        delta = mean(float(r["delta"]) for r in others)
        yield omitted["pair"], delta, delta/control


if __name__=="__main__":
    with (OUT/"sensitivity.csv").open("w",newline="") as fp:
        writer = csv.writer(fp,lineterminator="\n")
        writer.writerow(["omitted_pair","absolute_delta","relative_delta"])
        writer.writerows(influence())
