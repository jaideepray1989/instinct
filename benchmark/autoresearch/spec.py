"""Task metadata shared by the model builders, evaluator and documentation."""

from dataclasses import dataclass
from itertools import product


@dataclass(frozen=True)
class Task:
    slug: str
    version: int
    family: str
    title: str
    problem: str
    source: str
    shift: str
    metric: str
    choices: dict[str, tuple[str, ...]]
    track: str = "quality"
    steps: int = 96
    lr: float = 0.005

    @property
    def id(self):
        return f"v{self.version}-{self.family}-{self.slug}"

    @property
    def baseline(self):
        return {key: options[0] for key, options in self.choices.items()}

    def grid(self):
        for values in product(*self.choices.values()):
            yield dict(zip(self.choices, values, strict=True))
