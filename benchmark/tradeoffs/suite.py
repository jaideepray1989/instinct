"""Public task definitions and the fixed search budget. No optional imports."""

from dataclasses import dataclass

DRAWS = (101, 202, 303)
EDITS = 6
PREFERENCES = (0.0, 0.2, 0.5, 0.8, 1.0)
MIXES = tuple(i / 10 for i in range(11))
POLICIES = ("shared", "plain", "ranked", "guided")


@dataclass(frozen=True)
class Setting:
    source: str
    size: tuple[int, int]  # candidates, NDCG cutoff
    targets: tuple[str, ...]
    pairs: tuple[tuple[int, int], ...]


SETTINGS = {
    "web": Setting(
        "web",
        (32, 5),
        ("relevance", "query_clicks", "url_clicks", "dwell"),
        ((0, 3), (0, 1), (0, 2), (1, 3)),
    ),
    "gallery": Setting(
        "video",
        (6, 3),
        ("click", "long_view", "completion", "seconds"),
        ((0, 1), (0, 2), (0, 3), (2, 3)),
    ),
    "feed": Setting(
        "video",
        (6, 3),
        ("long_view", "completion", "seconds", "like"),
        ((0, 1), (0, 3), (2, 1), (2, 3)),
    ),
    "retail": Setting(
        "retail",
        (16, 5),
        ("reach", "carts", "buyers", "new_viewers", "returning_viewers"),
        ((0, 1), (0, 2), (1, 4), (3, 4)),
    ),
    "news": Setting(
        "news",
        (8, 3),
        ("points", "breadth", "depth", "speed"),
        ((0, 1), (0, 3), (0, 2), (3, 2)),
    ),
    "delivery": Setting(
        "delivery",
        (8, 3),
        ("late", "poor_review", "wait", "dispatch", "transit"),
        ((3, 1), (2, 1), (3, 4), (0, 3)),
    ),
}
SIZES = {k: v.size for k, v in SETTINGS.items()}
TARGETS = {k: v.targets for k, v in SETTINGS.items()}
SOURCES = tuple(dict.fromkeys(v.source for v in SETTINGS.values()))


@dataclass(frozen=True)
class Task:
    domain: str
    left: str
    right: str

    @property
    def name(self):
        return f"{self.domain}.{self.left}-{self.right}"

    @property
    def columns(self):
        return tuple(TARGETS[self.domain].index(k) for k in (self.left, self.right))

    @property
    def nested(self):
        return self.left == "click" and self.right in ("long_view", "completion")


TASKS = tuple(
    Task(domain, spec.targets[a], spec.targets[b])
    for domain, spec in SETTINGS.items()
    for a, b in spec.pairs
)
