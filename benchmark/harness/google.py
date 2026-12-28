"""Run Google's Harness² parallel recursion on the Instinct tool environment.

The OpenCode substrate supplies the editable tree layout only. Local callbacks
perform all edits and executions. No CLI subprocess or model endpoint is used.
"""

import json
import re
from pathlib import Path

from harness2.core import tree
from harness2.core.proposer import Proposer, Reply
from harness2.core.schedule import Namespace, run_domain
from harness2.core.spec import BenchPrompts, BenchSpec, ChannelSpec
from harness2.substrate.opencode import OpencodeSubstrate

FILES = {"prompt": "systemprompt.md", "tools": "tool_descriptions/tool_guidance.md"}
DOMAIN = "architectures"


def _files(candidate):
    if candidate.keys() != FILES.keys() or not all(
        isinstance(v, str) for v in candidate.values()
    ):
        raise ValueError("A harness must contain just prompt and tools text")
    return {path: candidate[key] for key, path in FILES.items()}


class _Adapter:
    def __init__(self, root, initial, execute):
        self.root = root
        self.run = execute
        self.substrate = OpencodeSubstrate()
        channel = ChannelSpec("opencode", "local/instinct")
        self.spec = BenchSpec(
            name="instinct",
            runs_root=root / "runs",
            install_mode="workspace_config",
            prompts=BenchPrompts(work="select a machine learning architecture"),
            channels={"proposer": channel, "selector": channel},
        )
        tree.write_tree(
            self.substrate.surface(), _files(initial), self.base_harness(), stubs=False
        )

    def domain_of(self, task_id):
        return DOMAIN

    def task_prompt(self, task_id):
        return f"{task_id}\nChoose an architecture using the available probes."

    def base_harness(self):
        return self.root / "base"

    def validate_tree(self, harness):
        if any(text and path not in FILES.values() for path, text in harness.items()):
            raise ValueError("Only prompt and tool guidance can change")

    def execute(self, task_id, harness_dir, run_id, *, timeout=None):
        folder = self.root / "executions" / run_id
        folder.mkdir(parents=True, exist_ok=False)
        harness = harness_dir or self.base_harness()
        candidate = {key: (harness / path).read_text() for key, path in FILES.items()}
        trace = self.run(task_id, candidate.copy())
        (folder / "run.json").write_text(
            json.dumps({"candidate": candidate, "trace": trace}, allow_nan=False)
        )
        return folder

    def delivered(self, run_dir):
        return (run_dir / "run.json").is_file()

    def deliverable_text(self, run_dir):
        return (run_dir / "run.json").read_text()

    def trajectory(self, run_dir, *, obs_trunc):
        return self.deliverable_text(run_dir)


def _experience(lesson, values):
    if not lesson:
        return "NO_ENTRY"
    # The library's lesson field is a single line. Preserve structured evidence.
    body = json.dumps(lesson, allow_nan=False).replace("<", r"\u003c")
    evidence = "The base, two probes and composition are recorded in rollouts."
    if all(isinstance(v, (float, int)) for v in values.values()):
        evidence = "First validation gains over the incumbent were " + ", ".join(
            f"{name} {value:+.8g}" for name, value in values.items()
        )
    return (
        "<experience>\ncue: Architecture selection under a probe budget\n"
        f"lesson: {body}\nevidence: {evidence}\n"
        "</experience>"
    )


def _memory(context, earlier):
    """Read only lessons actually delivered by the upstream library."""
    records = []
    for key in earlier:
        path = context / "library" / "harnesses" / key / "EXPERIENCE.md"
        if path.is_file():
            prefix = "- **lesson**: "
            line = next(
                v for v in path.read_text().splitlines() if v.startswith(prefix)
            )
            records.append(json.loads(line.removeprefix(prefix)))
    return records


class _Editor(Proposer):
    def __init__(self, spec, ids, edit):
        super().__init__(spec)
        self.ids = ids
        self.edit = edit

    def call(self, mission, context_dir, label, **kwargs):
        context = Path(context_dir)
        key = (context / "task.md").read_text().splitlines()[0]
        stage = label.split(".")[0]
        # Each proposal sees just the base. The composer receives both probes
        # through pool/, and the reflector receives all four via rollouts/.
        runs = {"base": json.loads((context / "rollouts/base1.md").read_text())}
        if stage == "agg1":
            for name in ("inv1", "dom1"):
                runs[name] = json.loads(
                    (context / "pool" / name / "rollout.md").read_text()
                )
        elif stage == "experience":
            for name in ("inv1", "dom1", "agg1"):
                runs[name] = json.loads(
                    (context / "rollouts" / f"{name}.md").read_text()
                )
        memory = _memory(context, self.ids[: self.ids.index(key)])
        values = {k: run["trace"].get("value") for k, run in runs.items()}
        proposal = self.edit(key, stage, runs["base"]["candidate"].copy(), runs, memory)
        if stage == "experience":
            return Reply(
                label=label, text=_experience(proposal, values), ok=True, attempts=1
            )
        workspace = context / "harness"
        for path, text in _files(proposal).items():
            (workspace / path).write_text(text)
        return Reply(label=label, text="", ok=True, workspace=workspace, attempts=1)


def optimize(
    ids: list[str], initial: dict[str, str], execute, edit, root: Path
) -> dict[str, dict[str, str]]:
    """Run one ordered stream with an empty library and one composition per task."""
    if (
        not ids
        or len(set(ids)) != len(ids)
        or any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", key) for key in ids)
    ):
        raise ValueError("Expected distinct, path-safe task IDs")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("Each Harness² stream requires a fresh directory")
    adapter = _Adapter(root, initial, execute)
    spec = adapter.spec
    result = run_domain(
        DOMAIN,
        ids,
        k=1,
        adapter=adapter,
        prop=_Editor(spec.channels["proposer"], ids, edit),
        runs_root=spec.runs_root,
        library_root=root / "library",
        modes=("agg",),
    )
    if result["failed"]:
        raise RuntimeError([r for r in result["tasks"] if r["status"] != "ok"])
    namespace = Namespace(spec.name, adapter.substrate.name, "agg", 1)
    finals = {}
    for key in ids:
        path = namespace.task_dir(spec.runs_root, key)
        record = json.loads((path / "summary.json").read_text())
        mode = record["modes"]["agg"]
        chosen = record["selections"]["agg"]
        budget = mode["ledger"]
        if (
            mode["fell_back"]
            or chosen["chosen_label"] != "agg1"
            or budget["rollouts"] != ["base1", "inv1", "dom1", "agg1"]
            or budget["session_attempts"] != 3
        ):
            raise RuntimeError(f"Invalid Harness² execution for {key}: {mode}")
        final = Path(chosen["chosen_run_dir"]) / "run.json"
        finals[key] = json.loads(final.read_text())["candidate"]
    return finals
