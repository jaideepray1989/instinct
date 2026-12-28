"""The unit of optimization is a reusable harness. Episodes are its inputs."""

from collections.abc import Callable
from dataclasses import dataclass

from benchmark.harness import data, ranking

from . import evaluation, review, split, workflows


@dataclass(frozen=True)
class Task:
    id: str
    goal: str
    metric: str
    sources: tuple[str, ...]
    track: str
    pilots: int
    prompt: int
    rules: tuple[str, ...]
    workflow: Callable

    @property
    def starter(self):
        return {"prompt": ranking.PROMPTS[self.prompt], "tools": self.rules[0]}

    @property
    def variants(self):
        return {"prompt": list(ranking.PROMPTS), "tools": list(self.rules)}

    def validate(self, candidate):
        if (
            not isinstance(candidate, dict)
            or set(candidate) != {"prompt", "tools"}
            or any(candidate[k] not in values for k, values in self.variants.items())
        ):
            raise ValueError(
                f"Expected one supported prompt and tool rule for {self.id}"
            )

    def describe(self):
        return {
            "id": self.id,
            "goal": self.goal,
            "metric": self.metric,
            "sources": list(self.sources),
            "track": self.track,
            "pilot_limit": self.pilots,
            "starter": self.starter,
            "variants": self.variants,
        }


TASKS = (
    Task(
        "batch-planner",
        "Shortlist two architectures to train in parallel before seeing pilot results.",
        "Probability the best competing architecture is in the pair",
        ("search", "transfer"),
        "quality",
        0,
        0,
        workflows.PLAN_TOOLS,
        workflows.plan,
    ),
    Task(
        "plateau-rescue",
        "Decide what to try next, when to stop and whether to replace a strong incumbent.",
        "Fraction of available quality gain, discounted 5% per extra pilot",
        ("plateau", "discovery"),
        "quality",
        3,
        2,
        workflows.RESCUE_TOOLS,
        workflows.rescue,
    ),
    Task(
        "compression-gate",
        "Ship a smaller model only when the measured quality loss is acceptable.",
        "Fraction of feasible size savings recovered",
        ("search", "transfer", "plateau"),
        "perf",
        2,
        1,
        workflows.COMPRESS_TOOLS,
        workflows.compress,
    ),
    Task(
        "adapter-triage",
        "Use one diagnostic intervention to prescribe a single encoder repair.",
        "Percentile of prescribed repair among competing adapters",
        ("diagnosis",),
        "quality",
        1,
        3,
        workflows.TRIAGE_TOOLS,
        workflows.triage,
    ),
    Task(
        "replication-reviewer",
        "Predict if the generic prompt's first choice will clear a material gain on fresh data.",
        "Accuracy of the replication forecast",
        tuple(data.COUNTS),
        "quality",
        1,
        1,
        review.REVIEW_TOOLS,
        review.review,
    ),
    Task(
        "interaction-auditor",
        "Forecast whether the joint change beats both isolated changes after testing only one single.",
        "Accuracy of the joint-over-best-single forecast",
        ("interactions",),
        "quality",
        2,
        2,
        review.AUDIT_TOOLS,
        review.audit,
    ),
)
CATALOG = {task.id: task for task in TASKS}


class Suite:
    catalog = CATALOG
    feedback = evaluation.feedback

    def execute(self, task, key, candidate):
        return evaluation.execute(task, self.episodes[key], self.orders[key], candidate)

    def __init__(self):
        self.episodes = data.load_tasks()
        self.orders = ranking.rankings(self.episodes)
        self.folds = split.partition(self.episodes)

    def examples(self, task):
        groups = {}
        for part, keys in self.folds.items():
            matched = [
                k
                for k in keys
                if self.episodes[k].suite in task.sources
                and self.episodes[k].track == task.track
            ]
            # A full dev pass must fit in both researchers' search budgets.
            if part == "dev" and len(matched) > 12:
                matched = sorted(matched, key=lambda k: data.digest([task.id, k]))[:12]
            groups[part] = matched
        return groups

    def fingerprint(self, names):
        return data.digest(
            {
                "catalog": [CATALOG[name].describe() for name in names],
                "examples": {name: self.examples(CATALOG[name]) for name in names},
                "luna": ranking.metadata(self.episodes),
                "orders": self.orders,
                "validation": {
                    k: [o.scores for o in (e.base, *e.options)]
                    for k, e in self.episodes.items()
                },
            }
        )
