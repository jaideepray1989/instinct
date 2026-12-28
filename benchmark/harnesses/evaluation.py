"""Execute only authorized calls. Supply independent measurements after the output is fixed."""

from statistics import mean

from benchmark.harness import policy, ranking

from . import review, workflows


def units(item, before, after):
    """Positive means better. Normalize by a useful margin or a loss allowance."""
    loss = item.metric in ("nll", "rmse")
    if item.track == "perf":
        threshold = 0.05 * before if loss else 0.02
    else:
        threshold = 0.01 * before if loss else 0.002
    return (before - after if loss else after - before) / max(1e-9, threshold)


def execute(task, item, orders, candidate):
    task.validate(candidate)
    if item.track != task.track or item.suite not in task.sources:
        raise ValueError(f"Episode outside {task.id}")
    prompt = ranking.PROMPTS.index(candidate["prompt"])
    order = tuple(ranking.LETTERS.index(c) + 1 for c in orders[prompt])
    reference = ranking.LETTERS.index(orders[0][0]) + 1
    calls = []

    def pilot(i):
        if (
            type(i) is not int
            or i not in order
            or len(calls) >= task.pilots
            or any(row["index"] == i for row in calls)
        ):
            raise ValueError("Invalid, repeated or excess pilot")
        value = units(item, item.base.scores[0], item.options[i - 1].scores[0])
        calls.append({"index": i, "units": value})
        return value

    options = tuple(
        workflows.Choice(o.candidate, o.description, o.size) for o in item.options
    )
    tools = workflows.Tools(options, order, reference, item.base.size, pilot)
    output = task.workflow(tools, candidate["tools"])
    return {
        "order": list(order),
        "reference": reference,
        "calls": calls,
        "output": output,
    }


def reward(task, item, trace, scores):
    """Evaluate one frozen decision against a complete panel of paired scores.

    scores[0] is the incumbent. Subsequent entries follow the public menu.
    """
    output = trace["output"]
    values = [units(item, scores[0], s) for s in scores]
    if task.id == "batch-planner":
        best = max(values[1:])
        winners = [i for i in range(1, len(values)) if values[i] == best]
        # With ties, count the fraction of tied winners included in the batch.
        return sum(i in output for i in winners) / len(winners)
    if task.id == "adapter-triage":
        others = [v for i, v in enumerate(values[1:], 1) if i != output]
        return mean(
            float(values[output] > v) + 0.5 * (values[output] == v) for v in others
        )
    if task.id == "replication-reviewer":
        return float(output == (values[trace["reference"]] > 1))
    if task.id == "interaction-auditor":
        joint, singles = review.factorial(item.options)
        return float(output == (values[joint] > max(values[i] for i in singles)))
    if task.id == "compression-gate":
        values = [0.0] + [
            policy.gain(item, opt, scores[0], s) or 0.0
            for opt, s in zip(item.options, scores[1:], strict=True)
        ]
        discount = 1.0
    elif task.id == "plateau-rescue":
        discount = 1 - 0.05 * (len(trace["calls"]) - 1)
    else:
        raise ValueError("Unknown ML research job")
    best = max(values)
    credit = max(0.0, values[output]) / best if best > 0 else float(output == 0)
    return discount * credit


def feedback(suite, task):
    """Produce a researcher callback with only train and dev episodes in scope."""
    groups = suite.examples(task)
    accessible = {
        key: (suite.episodes[key], suite.orders[key])
        for key in groups["train"] + groups["dev"]
    }

    def evaluate(key, candidate):
        if key not in accessible:
            raise ValueError("Episode outside train/development")
        item, orders = accessible[key]
        trace = execute(task, item, orders, candidate)
        targets = [o.scores[1] for o in (item.base, *item.options)]
        return reward(task, item, trace, targets), trace

    return evaluate


def heldout(task, item, trace, packs):
    """Average over the two independent packs for Discovery, one otherwise."""
    return mean(
        reward(
            task,
            item,
            trace,
            [mean(pack[str(i)]) for i in range(len(item.options) + 1)],
        )
        for pack in packs
    )
