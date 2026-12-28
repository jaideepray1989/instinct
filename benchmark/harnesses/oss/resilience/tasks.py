"""Choose where to spend one shared helper call across two execution plans."""

from copy import deepcopy
from dataclasses import dataclass

from ..hard import helpers
from ..hard.protocol import PROMPTS
from ..hard.tasks import CATALOG as ORIGINAL
from ..hard.tasks import FIELDS, plausible

DIRECT = "Submit both plans without a helper."
PHASES = ("initial", "updated")


@dataclass(frozen=True)
class Task:
    id: str

    @property
    def goal(self):
        return f"{ORIGINAL[self.id].goal} Plan for both the initial and updated state."

    @property
    def variants(self):
        first, second = FIELDS[self.id]
        return {
            "prompt": list(PROMPTS),
            "tools": [
                DIRECT,
                *(
                    f"For the {phase} plan, {field}."
                    for phase in PHASES
                    for field in (first, second)
                ),
                *(
                    f"For the {phase} plan, {first} on a first-field violation. Otherwise {second}."
                    for phase in PHASES
                ),
                f"Prioritize a first-field violation. Otherwise {second} on the less confident plan. Break ties toward updated.",
                f"Prioritize a first-field violation. Otherwise {first} on the less confident plan. Break ties toward initial.",
                f"Prioritize a first-field violation, updated first. Otherwise audit the updated plan. If its first field stayed the same, {first}. Otherwise {second}.",
            ],
        }

    @property
    def starter(self):
        return {"prompt": PROMPTS[0], "tools": DIRECT}

    def validate(self, candidate):
        choices = self.variants
        if (
            not isinstance(candidate, dict)
            or candidate.keys() != choices.keys()
            or any(candidate[k] not in values for k, values in choices.items())
        ):
            raise ValueError(f"Invalid resilience policy for {self.id}")

    def describe(self):
        return {
            "id": self.id,
            "goal": self.goal,
            "metric": "Correct decision and both fields of both plans",
            "model_call_limit": 2,
            "helper_limit": 1,
            "starter": self.starter,
            "variants": self.variants,
        }


CATALOG = {name: Task(name) for name in ORIGINAL}


def _select(rule, task, states, decision, plans, confidence):
    """Choose a phase and field without computing any candidate correction."""
    if rule <= 4:
        return divmod(rule - 1, 2)

    def valid(phase):
        return plausible(task, states[phase], decision, plans[phase][0])

    if rule in (5, 6):
        phase = rule - 5
        return phase, int(valid(phase))

    # Cross-phase checks prioritize a known violation. On two failures the
    # chosen tie-break is deterministic even though one helper cannot fix both.
    order = (0, 1) if rule == 8 else (1, 0)
    for phase in order:
        if not valid(phase):
            return phase, 0
    if rule == 9:
        return 1, int(plans[0][0] != plans[1][0])
    return min(order, key=confidence.__getitem__), int(rule == 7)


def execute(task, states, answers, candidate):
    """Obtain both proposals before any tool can change one submitted field."""
    task.validate(candidate)
    prompt = PROMPTS.index(candidate["prompt"])
    rule = task.variants["tools"].index(candidate["tools"])
    c0, decision, initial, c1, updated = deepcopy(answers[prompt])
    calls = [
        {"prompt": prompt, "confidence": c0, "decision": decision, "plan": initial},
        {"prompt": prompt, "confidence": c1, "plan": updated},
    ]
    plans = [initial, updated]
    # No single-field helper can reconstruct a missing pair.
    if (
        rule
        and decision is not None
        and all(isinstance(p, list) and len(p) == 2 for p in plans)
    ):
        phase, field = _select(rule, task.id, states, decision, plans, (c0, c1))
        plans[phase] = helpers.assist(
            task.id, states[phase], decision, plans[phase], field
        )
        calls.append(
            {
                "phase": phase,
                "field": field,
                "helper": FIELDS[task.id][field],
                "result": plans[phase][field],
            }
        )
    return {"calls": calls, "output": {"decision": decision, "plans": plans}}
