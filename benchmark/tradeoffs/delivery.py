"""Olist. Rank approved orders for proactive service on busy days."""

import csv
import math
from collections import defaultdict
from datetime import datetime

from .groups import time_groups


def rows(root, table):
    with (root / f"olist_{table}_dataset.csv").open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def delivery_labels(approved, carrier, delivered, due, stars):
    def elapsed(start, end, cap):
        return min(1, (end - start).total_seconds() / (cap * 86400))

    return [
        delivered.date() > due.date(),
        stars <= 2,
        elapsed(approved, delivered, 30),
        elapsed(approved, carrier, 10),
        elapsed(carrier, delivered, 30),
    ]


def features(approved, due, basket, state):
    """Only the promise, item details and geography are known at the cutoff."""
    price, freight, weight, seller, region = zip(*basket, strict=True)
    return [
        math.log1p(sum(price)),
        math.log1p(max(price)),
        math.log1p(sum(freight)),
        sum(freight) / (sum(price) + 1),
        math.log1p(sum(weight)),
        len(price),
        len(set(seller)),
        len(set(region)),
        sum(s == state for s in region) / len(price),
        (due.date() - approved.date()).days,
        approved.hour,
        approved.weekday(),
        approved.month,
        approved.weekday() >= 5,
        approved.month in (11, 12),
        *[
            state == s
            for s in ("SP", "RJ", "MG", "RS", "PR", "SC", "BA", "DF", "ES", "GO")
        ],
        *[
            s in region
            for s in ("SP", "RJ", "MG", "RS", "PR", "SC", "BA", "DF", "ES", "GO")
        ],
    ]


def cohort(approved, complete):
    # Leave two months to observe deliveries and reviews between time periods.
    if approved < datetime(2018, 1, 1) and complete < datetime(2018, 3, 1):
        return "train"
    if datetime(2018, 3, 1) <= approved < datetime(2018, 5, 1) and complete < datetime(
        2018, 7, 1
    ):
        return "validation"
    if datetime(2018, 7, 1) <= approved < datetime(2018, 9, 1):
        return "test"
    return None


def delivery_batches(root):
    import numpy as np

    buyers = {r["customer_id"]: r["customer_state"] for r in rows(root, "customers")}
    sellers = {r["seller_id"]: r["seller_state"] for r in rows(root, "sellers")}
    weights = {
        r["product_id"]: float(r["product_weight_g"] or 0)
        for r in rows(root, "products")
    }
    baskets = defaultdict(list)
    for r in rows(root, "order_items"):
        baskets[r["order_id"]].append(
            (
                float(r["price"]),
                float(r["freight_value"]),
                weights[r["product_id"]],
                r["seller_id"],
                sellers[r["seller_id"]],
            )
        )
    reviews = {}
    for r in rows(root, "order_reviews"):
        key = r["order_id"]
        when = datetime.fromisoformat(r["review_answer_timestamp"])
        if key not in reviews or when < reviews[key][0]:
            reviews[key] = when, int(r["review_score"])
    parts = defaultdict(list)
    for r in rows(root, "orders"):
        key = r["order_id"]
        times = [
            r[col]
            for col in (
                "order_approved_at",
                "order_delivered_carrier_date",
                "order_delivered_customer_date",
                "order_estimated_delivery_date",
            )
        ]
        if (
            not all(times)
            or key not in reviews
            or key not in baskets
            or r["order_status"] != "delivered"
        ):
            continue
        approved, carrier, delivered, due = map(datetime.fromisoformat, times)
        reviewed, stars = reviews[key]
        if not approved <= carrier <= delivered or reviewed < approved:
            continue
        split = cohort(approved, max(reviewed, delivered))
        if split:
            x = features(approved, due, baskets[key], buyers[r["customer_id"]])
            y = delivery_labels(approved, carrier, delivered, due, stars)
            parts[split].append((approved.toordinal(), x, y))
    for i, split in enumerate(("train", "validation", "test")):
        days, x, y = map(np.asarray, zip(*parts[split], strict=True))
        yield "delivery", split, time_groups("delivery", days, days, x, y, 8230 + i)
