"""One ranking for both labels. Evaluation never chooses a test-time weight."""

import math

from .suite import MIXES, PREFERENCES


def utility(pair, weight):
    if (
        not 0 <= weight <= 1
        or len(pair) != 2
        or not all(math.isfinite(x) and 0 <= x <= 100.000001 for x in pair)
    ):
        raise ValueError("Invalid operating point")
    return weight * pair[0] + (1 - weight) * pair[1]


def choose(trials):
    """Tie order is shared model, earliest edit, then smallest left-head mix."""
    if not trials or len({row["model"] for row in trials}) != len(trials):
        raise ValueError("Expected distinct proposals")
    options = []
    for row in trials:
        for mix, pair in zip(MIXES, row["validation"], strict=True):
            options.append({"model": row["model"], "mix": mix, "validation": pair})
    return [
        dict(max(options, key=lambda r: utility(r["validation"], w)), weight=w)
        for w in PREFERENCES
    ]


def normalize(scores):
    import numpy as np

    if scores.ndim != 3 or scores.shape[-1] != 2 or not np.isfinite(scores).all():
        raise ValueError("Expected two finite score columns")
    return (scores - scores.mean(1, keepdims=True)) / scores.std(1, keepdims=True).clip(
        1e-6
    )


class Evaluate:
    """NDCG point means and group contributions for paired uncertainty estimates."""

    def __init__(self, gains, k):
        import numpy as np

        if (
            gains.ndim != 3
            or gains.shape[-1] != 2
            or not 0 < k <= gains.shape[1]
            or not np.isfinite(gains).all()
            or np.any(gains < 0)
        ):
            raise ValueError("Invalid slate gains")
        self.gains = gains.astype("float64")
        self.discounts = 1 / np.log2(2 + np.arange(k))
        self.ideal = self.dcg(np.sort(self.gains, axis=1)[:, ::-1, :])
        self.active = self.ideal > 0
        self.count = self.active.sum(0)
        if not self.count.all():
            raise ValueError("No observed gain on an objective")

    def dcg(self, ordered):
        import numpy as np

        return np.einsum("nki,k->ni", ordered[:, : len(self.discounts)], self.discounts)

    def at(self, z, mix):
        import numpy as np

        if mix not in MIXES or z.shape != self.gains.shape:
            raise ValueError("Unknown blend or incompatible dimensions")
        pred = z[..., 0] * mix + z[..., 1] * (1 - mix)
        order = np.argsort(-pred, axis=1, kind="stable")[:, : len(self.discounts)]
        realized = self.dcg(np.take_along_axis(self.gains, order[..., None], axis=1))
        values = 100 * np.divide(
            realized, self.ideal, where=self.active, out=np.zeros_like(self.ideal)
        )
        mean = values.sum(0) / self.count
        # Center each ratio estimator before grouping repeated users, queries or dates.
        influence = (values - mean * self.active) / self.count
        return mean.tolist(), influence
