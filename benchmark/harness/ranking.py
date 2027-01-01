"""Export blind menu batches and validate frozen GPT-6 Luna response permutations."""

import json
from pathlib import Path

from .data import digest, load_tasks, published_research

MODEL = "gpt-6-luna"
EFFORT = "medium"
PROMPTS = (
    "Is this a promising architecture to test next?",
    "Does this simple change address the main bottleneck without overfitting?",
    "Can this architecture capture missing interactions and complex patterns?",
    "Look for an inductive bias that matches the data. Should this change generalize to unseen examples?",
)
CACHE = Path(__file__).with_name("rankings.json")
# Identify the published study by content, including when the cache is copied.
PUBLISHED_MENUS = "0886dd0a2b73d19587e7efc8b923af86e01c9c0f8f6ae34302aafb145ca6bbf9"
LETTERS = "ABCDEFGH"
INSTRUCTION = (
    "You are the architecture researcher. For each independent task rank all the proposed architectures by expected improvement "
    "over the incumbent, most promising first. Use the following question to guide your ranking. "
    "Respect the objective. On compression tasks reduce elements while retaining quality within 5% relative loss or 0.02 absolute ranking or accuracy. "
    "The letters are arbitrary. Use only this packet and your own ML knowledge, with no tools for research, data access or training. "
    "Return one line per task with its number and a permutation of its letters, for example 001 CADB. No reasons."
)
BATCH = 12


def fingerprint(tasks):
    return digest(
        {
            key: [
                t.metric,
                t.track,
                t.base.size,
                [[o.description, o.size] for o in t.options],
            ]
            for key, t in tasks.items()
        }
    )


def question(task, problem, prompt):
    goal = (
        "compress"
        if task.track == "perf"
        else "minimize"
        if task.metric in ("rmse", "nll")
        else "maximize"
    )
    options = "\n".join(
        f"{label} ({o.size}) {o.description}" for label, o in zip(LETTERS, task.options)
    )
    return f"{prompt}\n{task.family} | {goal} {task.metric} | incumbent {task.base.size} elements\n{problem}\n{options}"


def packets(tasks, problems):
    for p, prompt in enumerate(PROMPTS):
        for start in range(0, len(tasks), BATCH):
            keys = list(tasks)[start : start + BATCH]
            items = [
                f"Task {n:03d}\n" + question(tasks[key], problems[key], prompt)
                for n, key in enumerate(keys, start + 1)
            ]
            yield (
                f"p{p}/{start // BATCH + 1:02d}.txt",
                INSTRUCTION + "\n\n" + "\n\n".join(items) + "\n",
            )


def export(folder, *, current=False):
    from benchmark.autoresearch.engine import TASKS

    tasks = load_tasks(current=current)
    problems = {key: TASKS[key].problem for key in tasks}
    if not current:
        problems.update({k: row["problem"] for k, row in published_research().items()})
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    for name, text in packets(tasks, problems):
        path = folder / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8")
    (folder / "model.json").write_text(
        json.dumps({"model": MODEL, "reasoning_effort": EFFORT}, indent=2) + "\n"
    )


def metadata(tasks):
    return {
        "model": MODEL,
        "reasoning_effort": EFFORT,
        "prompts": list(PROMPTS),
        "instruction": INSTRUCTION,
        "batch": BATCH,
        "menus": fingerprint(tasks),
    }


def collect(folder, path, *, current=False):
    tasks = load_tasks(current=current)
    keys = list(tasks)
    orders = {key: [] for key in tasks}
    for p in range(len(PROMPTS)):
        lines = (Path(folder) / f"p{p}.txt").read_text(encoding="utf-8").splitlines()
        values = {}
        for line in lines:
            if not line.strip():
                continue
            number, *letters = line.split()
            order = "".join(letters)
            idx = int(number)
            if not 1 <= idx <= len(keys) or idx in values:
                raise ValueError(f"Unknown or repeated task number in p{p}: {number}")
            values[idx] = order
        for n, key in enumerate(keys, 1):
            if n not in values:
                raise ValueError(f"Missing p{p} response {n}")
            orders[key].append(values[n])
    validate(tasks, orders)
    with Path(path).open("x", encoding="utf-8") as output:
        json.dump({**metadata(tasks), "orders": orders}, output, indent=2)
        output.write("\n")


def validate(tasks, orders):
    if orders.keys() != tasks.keys():
        raise ValueError("Expected one response set per task")
    for key, group in orders.items():
        expected = LETTERS[: len(tasks[key].options)]
        if len(group) != len(PROMPTS) or any(
            "".join(sorted(order)) != expected for order in group
        ):
            raise ValueError(f"Invalid action ranking for {key}")


def _checked(tasks, record):
    orders = record.pop("orders")
    if record != metadata(tasks):
        raise ValueError("Ranking cache and task menus disagree")
    validate(tasks, orders)
    return orders


def rankings(tasks, path=CACHE):
    return _checked(tasks, json.loads(Path(path).read_text(encoding="utf-8")))


def load(path=CACHE):
    """Bind ranks to the menu revision they describe, then check the full cache."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    tasks = load_tasks(current=record["menus"] != PUBLISHED_MENUS)
    return tasks, _checked(tasks, record)
