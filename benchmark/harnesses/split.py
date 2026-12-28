"""One score-independent partition, shared by every harness and optimizer."""

import json
from collections import defaultdict
from math import ceil
from pathlib import Path

from benchmark.harness.data import digest

SPLITS = Path(__file__).with_name("splits.json")


def partition(episodes):
    folds = json.loads(SPLITS.read_text(encoding="utf-8"))
    ids = [key for keys in folds.values() for key in keys]
    if (
        set(folds) != {"train", "dev", "test"}
        or len(ids) != len(episodes)
        or set(ids) != set(episodes)
    ):
        raise ValueError("Expected a disjoint partition of all architecture episodes")
    return folds


def generate(episodes):
    """CPU-only regeneration. Keep the source data protocol in one partition."""
    from benchmark.autoresearch import interactions

    groups = defaultdict(set)
    source = {}
    for key, item in episodes.items():
        if item.suite == "interactions":
            dataset = interactions._BY_SLUG[key.split(".")[-1]].dataset
            owner = interactions._DATASETS[dataset][0].id
            if owner in episodes:
                source[key] = owner
                continue
        # The same family has indistinguishable blind Diagnosis descriptions.
        group = item.family if item.suite == "diagnosis" else key
        groups[item.suite, item.track].add(group)
        source[key] = group
    assignments = {}
    for members in groups.values():
        ordered = sorted(members, key=lambda key: digest(["instinct-harnesses", key]))
        n_test = ceil(0.4 * len(ordered))
        n_dev = round(0.2 * len(ordered))
        for i, group in enumerate(ordered):
            assignments[group] = (
                "test" if i < n_test else "dev" if i < n_test + n_dev else "train"
            )
    return {
        part: sorted(key for key in episodes if assignments[source[key]] == part)
        for part in ("train", "dev", "test")
    }


def panels(episodes, test):
    """Lock every arm of every test example, independent of optimization."""
    width = max(len(episodes[key].options) for key in test)
    # The training backend expects common column names. The reference fills
    # unused columns for shorter menus and is fitted only once.
    return {
        key: {
            str(i): i if i <= len(episodes[key].options) else 0
            for i in range(1, width + 1)
        }
        for key in test
    }
