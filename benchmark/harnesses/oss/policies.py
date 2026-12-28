"""Editable policies over blind Luna proposals and local tool schemas only."""

from collections import Counter
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass

from .packets import PROMPTS

RETRY = "On a malformed response, retry once with a different prompt."
DIRECT = "Submit the first response unchanged."
VOTE = (
    "Ask all three prompts and use a majority vote. Break ties with the primary prompt."
)


@dataclass(frozen=True)
class Task:
    id: str
    goal: str
    rules: tuple[str, ...]
    decide: Callable

    @property
    def variants(self):
        return {"prompt": list(PROMPTS), "tools": [*self.rules, RETRY]}

    @property
    def starter(self):
        return {"prompt": PROMPTS[0], "tools": DIRECT}

    def validate(self, candidate):
        if (
            not isinstance(candidate, dict)
            or candidate.keys() != {"prompt", "tools"}
            or any(candidate[k] not in choices for k, choices in self.variants.items())
        ):
            raise ValueError(f"Unsupported prompt or tool policy for {self.id}")

    def describe(self):
        return {
            "id": self.id,
            "goal": self.goal,
            "metric": "Exact decision accuracy",
            "model_call_limit": len(PROMPTS),
            "starter": self.starter,
            "variants": self.variants,
        }


class Session:
    """The runner can consult a given prompt only once for this example."""

    def __init__(self, tools, responses, primary):
        self.tools = tools
        self.responses = responses
        self.order = [primary, *(p for p in range(len(PROMPTS)) if p != primary)]
        self.calls = []

    def ask(self):
        if len(self.calls) >= len(self.order):
            raise ValueError("Luna call limit exceeded")
        idx = self.order[len(self.calls)]
        # Callers may annotate or modify returned traces during optimization.
        # A trace must never share mutable argument objects with the cache.
        confidence, output = deepcopy(self.responses[idx])
        self.calls.append({"prompt": idx, "confidence": confidence, "proposal": output})
        # A malformed second opinion cannot override a valid primary proposal.
        if (
            idx != self.order[0]
            and output is None
            and self.calls[0]["proposal"] is not None
        ):
            return 0, self.calls[0]["proposal"]
        return confidence, output

    def valid(self, call):
        i, args = call
        if not 1 <= i <= len(self.tools):
            return False
        schema = self.tools[i - 1]["parameters"]
        return (
            set(schema.get("required", []))
            <= args.keys()
            <= schema["properties"].keys()
        )

    def clean(self, call, required_only=False):
        i, args = call
        if not 1 <= i <= len(self.tools):
            return call
        schema = self.tools[i - 1]["parameters"]
        keys = schema.get("required", []) if required_only else schema["properties"]
        return [i, {k: v for k, v in args.items() if k in keys}]


def arguments(session, rule, confidence, output):
    if rule == 1:
        return [session.clean(c) for c in output]
    if rule == 2:
        return [session.clean(c, required_only=True) for c in output]
    if rule == 3:
        if len(output) == 1 and session.valid(output[0]) and confidence == 3:
            return output
        return session.ask()[1]
    # Preserve the primary argument values but require support for optional keys.
    other = session.ask()[1]
    if not output or not other:
        return output or other
    i, params = output[0]
    required = session.tools[0]["parameters"].get("required", [])
    return [
        [
            i,
            {
                k: v
                for k, v in params.items()
                if k in required or other[0][1].get(k) == v
            },
        ]
    ]


def router(session, rule, confidence, output):
    if rule == 1:
        return [c for c in output if session.valid(c)][:1]
    if rule == 2:
        if len(output) == 1 and session.valid(output[0]):
            return output
        return session.ask()[1]
    candidates = [(confidence, output), session.ask(), session.ask()]
    valid = [
        (conf, calls[0])
        for conf, calls in candidates
        if len(calls) == 1 and session.valid(calls[0])
    ]
    if not valid:
        return []
    votes = Counter(c[0] for _, c in valid)
    if rule == 3:
        return [max(valid, key=lambda v: (votes[v[1][0]], v[0]))[1]]
    return [max(valid, key=lambda v: (v[0], len(v[1][1])))[1]]


def parallel(session, rule, confidence, output):
    if rule == 1:
        return [c for n, c in enumerate(output) if c not in output[:n]]
    if rule == 2:
        return [session.clean(c) for c in output]
    if rule == 3:
        _, other = session.ask()
        plans = [[c for c in plan if session.valid(c)] for plan in (output, other)]
        return max(plans, key=len)
    options = [output, session.ask()[1], session.ask()[1]]
    # Compare call counts, including repeated applications of the same tool.
    counts = Counter(map(len, options))
    return max(
        options, key=lambda plan: (counts[len(plan)], sum(map(session.valid, plan)))
    )


def relevance(session, rule, confidence, output):
    if rule == 1:
        return output if confidence == 3 else "decline"
    if rule == 2:
        return output if confidence >= 2 else "decline"
    other = session.ask()[1]
    if rule == 3:
        return "call" if output == other == "call" else "decline"
    return "call" if "call" in (output, other) else "decline"


def clarify(session, rule, confidence, output):
    if rule == 1:
        return "ask" if output == "call" and confidence < 3 else output
    if rule == 2:
        return "ask" if confidence < 3 else output
    second, other = session.ask()
    if rule == 3:
        return output if output == other else "ask"
    return other if second > confidence else output


def dialogue(session, rule, confidence, output):
    if rule == 1:
        return output[-1:]
    if rule == 2:
        return output[:1]
    if rule == 3:
        # The API expects typed integer fields even where the transcript uses strings.
        result = []
        for i, args in output:
            if not 1 <= i <= len(session.tools):
                return output
            schema = session.tools[i - 1]["parameters"]["properties"]
            result.append(
                [
                    i,
                    {
                        k: int(v)
                        if schema.get(k, {}).get("type") == "int"
                        and isinstance(v, str)
                        and v.isdecimal()
                        and len(v) < 12
                        else v
                        for k, v in args.items()
                    },
                ]
            )
        return result
    if confidence < 3 or len(output) != 1 or not session.valid(output[0]):
        return session.ask()[1]
    return output


TASKS = (
    Task(
        "bfcl-arguments",
        "Bind the user's values to a single function schema.",
        (
            DIRECT,
            "Drop arguments absent from the schema.",
            "Send only required arguments.",
            "Retry with another prompt for incomplete, invalid or uncertain calls.",
            "Check optional arguments against a second prompt and keep agreements.",
        ),
        arguments,
    ),
    Task(
        "bfcl-router",
        "Select one tool among distractors and fill its arguments.",
        (
            DIRECT,
            "Route only the first call with valid argument keys.",
            "Retry once if the call count or argument keys are invalid.",
            "Vote on the tool among valid single calls, then prefer higher confidence.",
            "Choose the most confident valid single call, then the one with more fields.",
        ),
        router,
    ),
    Task(
        "bfcl-parallel",
        "Construct a complete batch across one or more tools.",
        (
            DIRECT,
            "Remove identical duplicate calls.",
            "Remove unknown fields from each call.",
            "Compare two plans and keep the longer list of calls with valid keys.",
            "Choose the most common call count across three plans, then maximize valid calls.",
        ),
        parallel,
    ),
    Task(
        "bfcl-relevance",
        "Decide whether the offered function is applicable.",
        (
            DIRECT,
            "Require high confidence to call.",
            "Require medium confidence to call.",
            "Require two prompts to agree before calling.",
            "Call if either of two prompts recommends it.",
            VOTE,
        ),
        relevance,
    ),
    Task(
        "api-bank-dialogue",
        "Use the dialogue history to issue the next API request.",
        (
            DIRECT,
            "Keep only the final proposed request.",
            "Keep only the first proposed request.",
            "Convert digit strings to integers for integer API fields.",
            "Retry with another prompt if uncertain or missing a valid single request.",
        ),
        dialogue,
    ),
    Task(
        "when2call-clarify",
        "Choose between calling, asking for missing information and declining.",
        (
            DIRECT,
            "Ask for clarification on uncertain calls.",
            "Ask for clarification on any uncertain decision.",
            "Ask for clarification if two prompts disagree.",
            "Use the more confident of two judgments.",
            VOTE,
        ),
        clarify,
    ),
)
CATALOG = {task.id: task for task in TASKS}


def execute(task, tools, responses, candidate):
    task.validate(candidate)
    rule = task.variants["tools"].index(candidate["tools"])
    session = Session(tools, responses, PROMPTS.index(candidate["prompt"]))
    confidence, output = session.ask()
    if candidate["tools"] == RETRY:
        if output is None:
            _, output = session.ask()
    elif output is None:
        return {"calls": session.calls, "output": None}
    elif candidate["tools"] == VOTE:
        votes = [output, session.ask()[1], session.ask()[1]]
        output = Counter(votes).most_common(1)[0][0]
    elif rule:
        output = task.decide(session, rule, confidence, output)
    return {"calls": session.calls, "output": output}
