"""A trusted Python callback can replace the proposer on a single task draw."""

from .experiment import digest, refit, runner, session
from .metrics import choose
from .policy import available
from .suite import DRAWS, EDITS, MIXES, TASKS


def search_one(packets, task, draw, propose):
    """Call propose(task, history) six times without opening the test packet."""
    if task not in TASKS or draw not in DRAWS:
        raise ValueError("Unknown task or draw")

    fit, judge, _ = runner(packets, task, draw, "validation")

    def evaluate(name):
        z = fit(name)
        return [judge.at(z, mix)[0] for mix in MIXES]

    trials, choices = session(task, propose, evaluate)
    row = {
        "task": task.name,
        "draw": draw,
        "trials": trials,
        "locks": {"shared": choose(trials[:1]), "custom": choices},
    }
    return row, digest(row)


def score_one(packets, row, commitment):
    """Score the original validation choices after an external lock."""
    if digest(row) != commitment:
        raise ValueError("Changed submission")
    task = {t.name: t for t in TASKS}[row["task"]]
    trials = row["trials"]
    if (
        row["draw"] not in DRAWS
        or len(trials) != EDITS + 1
        or trials[0]["model"] != "shared"
        or not all(t["model"] in available(task) for t in trials[1:])
        or row["locks"] != {"shared": choose(trials[:1]), "custom": choose(trials)}
    ):
        raise ValueError("Invalid validation submission")
    return refit((packets, task, row))[0]
