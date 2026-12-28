"""Frozen hard-harness search space. Each execution has one local helper slot."""

from copy import deepcopy
from dataclasses import dataclass

from ..policies import CATALOG as ORIGINAL
from . import helpers
from .protocol import PROMPTS

FIELDS = {
    "bfcl-arguments": ("encode field tags", "calculate aligned packet size"),
    "bfcl-router": ("select primary provider", "find a cross-zone backup"),
    "bfcl-parallel": ("assign execution lanes", "calculate completion time"),
    "bfcl-relevance": ("filter eligible workspaces", "calculate available quota"),
    "api-bank-dialogue": ("resolve session region", "resolve timeout in milliseconds"),
    "when2call-clarify": ("choose service desk", "calculate wait time"),
}
DIRECT = "Submit the first response unchanged."


@dataclass(frozen=True)
class Task:
    id: str

    @property
    def goal(self):
        a, b = FIELDS[self.id]
        return f"{ORIGINAL[self.id].goal} Also {a} and {b}."

    @property
    def variants(self):
        a, b = FIELDS[self.id]
        return {
            "prompt": list(PROMPTS),
            "tools": [
                DIRECT,
                f"Use the helper to {a}.",
                f"Use the helper to {b}.",
                f"On a first-field constraint violation, {a}. Otherwise {b}.",
                f"At high confidence {b}. Otherwise {a}.",
            ],
        }

    @property
    def starter(self):
        return {"prompt": PROMPTS[0], "tools": DIRECT}

    def validate(self, candidate):
        if (
            not isinstance(candidate, dict)
            or candidate.keys() != self.variants.keys()
            or any(candidate[k] not in v for k, v in self.variants.items())
        ):
            raise ValueError(f"Invalid hard policy for {self.id}")

    def describe(self):
        return {
            "id": self.id,
            "goal": self.goal,
            "metric": "Correct decision and both execution fields",
            "model_call_limit": 1,
            "helper_limit": 1,
            "starter": self.starter,
            "variants": self.variants,
        }


CATALOG = {key: Task(key) for key in ORIGINAL}


def plausible(task, state, decision, first):
    """Cheap local checks only. These do not optimize routes or replay history."""
    if task == "api-bank-dialogue":
        return first in ("us", "uk", "de", "jp")
    if task in ("bfcl-router", "when2call-clarify"):
        if type(first) is not int or first < 1:
            return False
        if task == "bfcl-router":
            return (
                first <= len(state["providers"])
                and sum(state["providers"][first - 1][4:]) <= state["limit"]
            )
        return first <= len(state["desks"]) and state["desks"][first - 1][0] in (
            decision,
            "*",
        )
    if not isinstance(first, list) or any(type(i) is not int or i < 1 for i in first):
        return False
    if task == "bfcl-parallel":
        return len(first) == len(decision) and all(
            i <= len(state["ready"]) for i in first
        )
    if first != sorted(set(first)):
        return False
    if task == "bfcl-arguments":
        return (
            bool(decision)
            and len(first) == len(decision[0][1])
            and set(first) <= {v[0] for v in state["fields"].values()}
        )
    return all(i <= len(state["workspaces"]) for i in first)


def execute(task, state, answers, candidate):
    task.validate(candidate)
    prompt = PROMPTS.index(candidate["prompt"])
    rule = task.variants["tools"].index(candidate["tools"])
    confidence, decision, plan = deepcopy(answers[prompt])
    calls = [
        {"prompt": prompt, "confidence": confidence, "decision": decision, "plan": plan}
    ]
    if rule and decision is not None and isinstance(plan, list) and len(plan) == 2:
        if rule == 3:
            field = int(plausible(task.id, state, decision, plan[0]))
        elif rule == 4:
            field = int(confidence == 3)
        else:
            field = rule - 1
        plan = helpers.assist(task.id, state, decision, plan, field)
        calls.append({"helper": FIELDS[task.id][field], "result": plan[field]})
    return {"calls": calls, "output": {"decision": decision, "plan": plan}}
