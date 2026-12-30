"""Retailrocket. Rank tomorrow's products from the preceding 14 complete days."""

from collections import defaultdict

from .suite import SIZES

HISTORY = 14
LIMIT = 2048


def daily_counts(items, people, events):
    """One shopper can count at most once per (item, action, day)."""
    import numpy as np

    keys = items.astype("int64") << 32 | people
    exposures, cart, sale = (np.unique(keys[events == k]) for k in range(3))
    return exposures, cart, sale


def counts(actions, items):
    """Look up distinct visitors for each product from sorted item-visitor keys."""
    low = items.astype("int64") << 32
    return actions.searchsorted(low + (1 << 32)) - actions.searchsorted(low)


def retail_day(history, today, day, limit=LIMIT):
    import numpy as np

    if len(history) != HISTORY:
        raise ValueError("Need fourteen prior days")
    width = SIZES["retail"][0]
    seen = np.unique(np.concatenate([v[0] for v in history]))
    items, reach = np.unique(seen >> 32, return_counts=True)
    # Randomize ties before sorting by historical reach. Never condition on a sale.
    rng = np.random.default_rng(13007 + day)
    select = np.lexsort((rng.random(len(items)), -reach))[:limit]
    picked = rng.permutation(items[select])
    picked = picked[: len(picked) // width * width]
    spans = []
    for days in (1, 3, 7, HISTORY):
        visitors, carts, buyers = [
            counts(np.unique(np.concatenate([v[k] for v in history[-days:]])), picked)
            for k in range(3)
        ]
        spans.extend(
            (
                np.log1p(visitors),
                np.log1p(carts),
                np.log1p(buyers),
                carts / (visitors + 5),
                buyers / (visitors + 5),
            )
        )
    for k in range(3):
        spans.extend(np.log1p(counts(row[k], picked)) for row in history[-7:])
    x = np.stack(spans, axis=-1)
    visitors, carts, buyers = [counts(a, picked) for a in today]
    repeats = counts(np.intersect1d(seen, today[0], assume_unique=True), picked)
    y = np.stack([visitors, carts, buyers, visitors - repeats, repeats], axis=-1)
    y = np.log1p(y.clip(0, 100)) / np.log(101)
    n = len(picked) // width
    return x.reshape(n, width, -1), y.reshape(n, width, -1), np.full(n, day)


def retail_batches(root):
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    from pyarrow import csv

    raw = csv.read_csv(root / "events.csv")
    # May 3 and September 18 span partial UTC days.
    dates = raw["timestamp"].to_numpy() // 86400000
    people = raw["visitorid"].to_numpy()
    items = raw["itemid"].to_numpy()
    kinds = pc.index_in(
        raw["event"], value_set=pa.array(["view", "addtocart", "transaction"])
    ).to_numpy()
    if (
        not np.isfinite(kinds).all()
        or people.min() < 0
        or people.max() >= 2**32
        or items.min() < 0
        or items.max() >= 2**31
    ):
        raise ValueError("Invalid Retailrocket event")
    order = np.argsort(dates, kind="stable")
    groups = defaultdict(list)
    history = []
    for day in range(int(dates.min()) + 1, int(dates.max())):
        start, end = np.searchsorted(dates, [day, day + 1], sorter=order)
        idx = order[start:end]
        today = daily_counts(items[idx], people[idx], kinds[idx])
        if len(history) == HISTORY:
            # Last two blocks of 28 days are validation and test.
            remaining = int(dates.max()) - day
            split = (
                "test"
                if remaining <= 28
                else "validation"
                if remaining <= 56
                else "train"
            )
            groups[split].append(retail_day(history, today, day))
        history = [*history, today][-HISTORY:]
    for split, blocks in groups.items():
        yield (
            "retail",
            split,
            tuple(np.concatenate(parts) for parts in zip(*blocks, strict=True)),
        )
