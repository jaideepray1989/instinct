"""Public task definitions and the fixed search budget. No optional imports."""

from dataclasses import dataclass

DRAWS = (101, 202, 303)
EDITS = 6
PREFERENCES = (0.0, 0.2, 0.5, 0.8, 1.0)
MIXES = tuple(i / 10 for i in range(11))
POLICIES = ("shared", "plain", "ranked", "guided")
SIZES = {"web": (32, 5), "gallery": (6, 3), "feed": (6, 3)}
TARGETS = {
    "web": ("relevance", "query_clicks", "url_clicks", "dwell"),
    "gallery": ("click", "long_view", "completion", "seconds"),
    "feed": ("long_view", "completion", "seconds", "like"),
}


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
    Task(domain, TARGETS[domain][a], TARGETS[domain][b])
    for domain, pairs in {
        "web": [(0, 3), (0, 1), (0, 2), (1, 3)],
        "gallery": [(0, 1), (0, 2), (0, 3), (2, 3)],
        "feed": [(0, 1), (0, 3), (2, 1), (2, 3)],
    }.items()
    for a, b in pairs
)
