"""The named suites and shared training settings used by the evaluator and CLI."""

import json
import re
from dataclasses import dataclass
from itertools import product
from pathlib import Path

CONFIGS = Path(__file__).with_name("configs")


def canonical_name(name):
    """Read earlier CLI arguments and session IDs while emitting the current namespace."""
    prefix, dot, suffix = name.partition(".")
    return "search" + dot + suffix if prefix == "public" else name


@dataclass(frozen=True)
class Suite:
    title: str
    private: bool
    plateau: bool
    tie_break: str

    def __post_init__(self):
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("A suite needs a title")
        if not isinstance(self.private, bool) or not isinstance(self.plateau, bool):
            raise TypeError("Suite flags must be booleans")
        if self.tie_break not in ("first", "secondary_metric"):
            raise ValueError(f"Unknown tie rule {self.tie_break}")


@dataclass(frozen=True)
class Protocol:
    trials: int
    batch_size: int
    max_elements: int
    cpu_seconds_per_fit: int
    validation_seeds: tuple[int, ...]
    public_refit_seeds: tuple[int, ...]

    def __post_init__(self):
        limits = (
            self.trials,
            self.batch_size,
            self.max_elements,
            self.cpu_seconds_per_fit,
        )
        if any(type(n) is not int or n <= 0 for n in limits):
            raise ValueError("Protocol limits must be positive integers")
        seeds = self.validation_seeds + self.public_refit_seeds
        if (
            not self.validation_seeds
            or not self.public_refit_seeds
            or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)
            or len(set(seeds)) != len(seeds)
        ):
            raise ValueError(
                "Use nonempty, disjoint sets of distinct 32-bit seed values"
            )


def load_suites(path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not raw or any(not re.fullmatch("[a-z][a-z0-9-]*", key) for key in raw):
        raise ValueError("Use lowercase suite names")
    return {name: Suite(**settings) for name, settings in raw.items()}


def load_protocol(path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    for key in ("validation_seeds", "public_refit_seeds"):
        raw[key] = tuple(raw[key])
    return Protocol(**raw)


SUITES = load_suites(CONFIGS / "suites.json")
PROTOCOL = load_protocol(CONFIGS / "protocol.json")


@dataclass(frozen=True)
class Task:
    slug: str
    suite: str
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

    def __post_init__(self):
        if self.suite not in SUITES:
            raise ValueError(f"Unknown suite {self.suite}")
        if any(
            not re.fullmatch("[a-z0-9][a-z0-9-]*", name)
            for name in (self.family, self.slug)
        ):
            raise ValueError("Expected a family and task slug without dots or paths")

    @property
    def policy(self):
        return SUITES[self.suite]

    @property
    def id(self):
        return f"{self.suite}.{self.family}.{self.slug}"

    @property
    def baseline(self):
        return {key: options[0] for key, options in self.choices.items()}

    def grid(self):
        for values in product(*self.choices.values()):
            yield dict(zip(self.choices, values, strict=True))
