"""Create nonoverlapping, label-independent lists within a fixed time interval."""

from .suite import SIZES


def time_groups(domain, batch, day, x, gains, seed):
    import numpy as np

    size = SIZES[domain][0]
    order = np.lexsort((np.random.default_rng(seed).random(len(batch)), batch))
    bounds = np.r_[0, np.flatnonzero(np.diff(batch[order])) + 1, len(order)]
    picks = np.concatenate(
        [
            order[start : start + n // size * size].reshape(-1, size)
            for start, n in zip(bounds[:-1], np.diff(bounds), strict=True)
            if n >= size
        ]
    )
    return x[picks], gains[picks], day[picks[:, 0]]


def disagreements(y):
    """Count lists where no candidate simultaneously maximizes both targets."""
    import numpy as np

    if y.ndim != 3 or y.shape[-1] != 2 or not np.isfinite(y).all():
        raise ValueError("Expected two finite gains")
    best = y == y.max(axis=1, keepdims=True)
    return int((~best.all(axis=2).any(axis=1)).sum())


def conflicts(packets):
    """CSV diagnostics in catalog order. No averaging across sources."""
    import numpy as np

    from .suite import TASKS

    rows = ["task,split,slates,conflicting"]
    for domain in SIZES:
        for split in ("train", "validation", "test"):
            with np.load(packets / f"{domain}-{split}.npz", allow_pickle=False) as data:
                gains = data["gains"]
            for task in TASKS:
                if task.domain != domain:
                    continue
                n = disagreements(gains[:, :, task.columns])
                rows.append(f"{task.name},{split},{len(gains)},{n}")
    return "\n".join(rows)
