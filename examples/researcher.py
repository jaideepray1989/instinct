"""A trusted local policy for the paired benchmark. Replace these two callbacks."""

from itertools import product


def predict(packet, task, history):
    """Predict before any edit. Only Diagnosis and Interactions call this function."""
    score = history[0]["validation"]["score"]
    if task["suite"] == "interactions":
        return "additive", (
            f"At starter {task['metric']} {score:.4g}, use independent effects as the null "
            f"for {task['axes'][0]} and {task['axes'][1]}."
        )
    # A deliberately simple, position-based control for cause identification.
    cause = next(iter(task["causes"]))
    return cause, (
        f"First-batch loss {task['first_batch']['loss']:.4g}. "
        "Without evidence to distinguish branches, take the first listed cause."
    )


def propose(packet, task, history):
    """Return a complete configuration (Discovery uses source) and a hypothesis."""
    if task["suite"] == "discovery":
        # Reuse reviewed templates, in a fixed order independent of the validation scores.
        from examples.researchers.policies import ada_invent

        build = getattr(ada_invent, task["family"])
        return build(task["slug"], len(history) - 2)

    axes = task["choices"]
    tried = [trial["candidate"]["config"] for trial in history]
    eligible = [trial for trial in history if trial.get("eligible")]
    leader = max(eligible, key=lambda trial: trial["gain"])["candidate"]["config"]
    menu = (dict(zip(axes, values, strict=True)) for values in product(*axes.values()))

    def distance(choice):
        return sum(choice[name] != leader[name] for name in axes)

    choice = min((item for item in menu if item not in tried), key=distance)
    changed = ", ".join(name for name in axes if choice[name] != leader[name])
    goal = (
        "fewer elements within the quality gate"
        if task["track"] == "perf"
        else f"better {task['metric']}"
    )
    return choice, f"Test {changed} near the current validation leader for {goal}."
