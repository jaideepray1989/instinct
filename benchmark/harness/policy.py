"""The frozen executor, two tool calls and the constrained editor shared by both optimizers."""

from collections import Counter
from statistics import mean

from .ranking import LETTERS, PROMPTS

TOOLS = (
    "Probe the next model in language-model order.",
    "Probe the structurally most different model.",
    "If the first probe improves, test a nearby variant. Otherwise diversify.",
    "Test the smallest remaining model on compression tasks and the largest on quality tasks.",
)
INITIAL = {"prompt": PROMPTS[0], "tools": TOOLS[0]}


def encode(candidate):
    """Two small integers suffice to audit every prompt and tool policy."""
    return [PROMPTS.index(candidate["prompt"]), TOOLS.index(candidate["tools"])]


def decode(indices):
    p, t = indices
    if not all(type(i) is int and i >= 0 for i in indices):
        raise ValueError("Invalid harness indices")
    return {"prompt": PROMPTS[p], "tools": TOOLS[t]}


def gain(task, option, before, after):
    lower = task.metric in ("rmse", "nll")
    delta = before - after if lower else after - before
    if task.track == "quality":
        return delta
    tolerance = 0.05 * before if lower else 0.02
    if delta < -tolerance - 1e-12:
        return None
    return 1 - option.size / task.base.size


def distance(a, b):
    """Jaccard distance over public configuration fields or model descriptions."""

    def terms(o):
        if "config" in o.candidate:
            return set(o.candidate["config"].items())
        return set(o.description.lower().split())

    x, y = terms(a), terms(b)
    return 1 - len(x & y) / len(x | y)


def follow_up(task, order, tool, improved):
    first, *rest = order
    if tool == 0:
        return rest[0]
    if tool == 3:
        sign = 1 if task.track == "perf" else -1
        return min(rest, key=lambda i: sign * task.options[i - 1].size)
    sign = 1 if tool == 2 and improved else -1
    return min(
        rest,
        key=lambda i: sign * distance(task.options[first - 1], task.options[i - 1]),
    )


def execute(task, rankings, candidate):
    """Only probe() can reveal a validation measurement. Never expose the second seed."""
    prompt, tool = encode(candidate)
    order = [LETTERS.index(label) + 1 for label in rankings[prompt]]
    calls = []
    pick, value = 0, 0.0

    def probe(index):
        nonlocal pick, value
        if (
            index not in order
            or len(calls) >= 2
            or any(c["index"] == index for c in calls)
        ):
            raise ValueError("Unknown, excess or repeated model probe")
        option = task.options[index - 1]
        score = option.scores[0]
        delta = gain(task, option, task.base.scores[0], score)
        calls.append({"index": index, "score": score, "gain": delta})
        if delta is not None and delta > value:
            pick, value = index, delta

    probe(order[0])
    probe(follow_up(task, order, tool, value > 0))
    return {
        "suite": task.suite,
        "track": task.track,
        "calls": calls,
        "pick": pick,
        "value": value,
    }


def train_score(task, pick):
    """GEPA feedback only on train/dev. Fraction of best two-seed validation gain."""
    baseline = mean(task.base.scores)
    values = [0.0] + [
        max(0.0, gain(task, opt, baseline, mean(opt.scores)) or 0.0)
        for opt in task.options
    ]
    return values[pick] / max(values) if max(values) > 0 else float(pick == 0)


def alternatives(parent, field, trace):
    """Use failure type to order edits. Never key proposals on a task identifier."""
    p, t = encode(parent)
    if field == "prompt":
        # After an unsuccessful pilot, favor an inductive bias or a simpler design.
        order = (
            [1, 3, 2, 0]
            if trace["track"] == "perf"
            else ([3, 2, 1, 0] if not trace["pick"] else [2, 1, 3, 0])
        )
        return [i for i in order if i != p]
    order = (
        [3, 1, 2, 0]
        if trace["track"] == "perf"
        else ([2, 3, 1, 0] if trace["calls"][0]["gain"] > 0 else [1, 3, 2, 0])
    )
    return [i for i in order if i != t]


class Reflect:
    """GEPA mutation callback. Rotate alternatives for repeated parent/field pairs."""

    def __init__(self):
        self.seen = Counter()

    def __call__(self, parent, field, examples):
        weakest = min(examples, key=lambda ex: ex["score"])
        order = alternatives(parent, field, weakest["trace"])
        key = (*encode(parent), field)
        i = order[self.seen[key] % len(order)]
        self.seen[key] += 1
        return (PROMPTS if field == "prompt" else TOOLS)[i]


def edit(task_id, stage, initial, runs, memory):
    """Harness² callback. Compare probe trajectories and write label-free lessons."""
    base = runs["base"]["trace"]
    context = [base["suite"], base["track"]]
    fields = {"inv1": "prompt", "dom1": "tools"}
    if stage in fields:
        field = fields[stage]
        order = alternatives(initial, field, base)
        # Prefer edits which helped on related tasks. Penalize losses and
        # break ties in favor of less tried alternatives, then the default order.
        record = [lesson[field] for lesson in memory if lesson["context"] == context]

        def evidence(i):
            signs = [sign for variant, sign in record if variant == i]
            return sum(signs) / (len(signs) + 1), -len(signs)

        chosen = max(order, key=evidence)
        bank = PROMPTS if field == "prompt" else TOOLS
        return {**initial, field: bank[chosen]}
    if stage == "agg1":
        combined = initial.copy()
        for label, field in fields.items():
            if runs[label]["trace"]["value"] > base["value"]:
                combined[field] = runs[label]["candidate"][field]
        return combined
    if stage != "experience":
        raise ValueError("Unknown editor stage")
    lesson = {"context": context}
    for index, (label, field) in enumerate(fields.items()):
        diff = runs[label]["trace"]["value"] - base["value"]
        lesson[field] = [
            encode(runs[label]["candidate"])[index],
            int(diff > 0) - int(diff < 0),
        ]
    return lesson
