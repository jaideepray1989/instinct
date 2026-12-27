"""Safety, updating and reproducibility of cross-task architecture memory."""

import json
import tempfile
import unittest
from pathlib import Path

from benchmark.paper_memory import retrieval
from modelgrove import ExperimentMemory, Trial, cli, reflect


def edits(
    dataset,
    deltas,
    *,
    minimum=0.01,
    study="pilot",
    model="slm",
    exposure=(),
    name="",
    direction="min",
):
    for seed, delta in enumerate(deltas, 1):
        run = f"{dataset}/{name}/{seed}"
        fields = {
            "run": run,
            "study": study,
            "model": model,
            "dataset": dataset,
            "split_id": "v",
            "seed": seed,
            "metric": "nll" if direction == "min" else "ndcg@10",
            "direction": direction,
            "exposure": list(exposure),
        }
        yield Trial(**fields, id=run + "/1", step=1, hypothesis="Baseline", score=0.5)
        result = (
            {"status": "failed", "reason": "Timeout"}
            if delta is None
            else {"score": 0.5 + delta * (-1 if direction == "min" else 1)}
        )
        yield Trial(
            **fields,
            id=run + "/2",
            step=2,
            baseline=run + "/1",
            config={"minimum": minimum},
            patterns=["attention"],
            hypothesis=f"Add attention {name}".strip(),
            **result,
        )


class ExperienceTests(unittest.TestCase):
    def setUp(self):
        self.memory = ExperimentMemory()
        self.addCleanup(self.memory.close)

    def learn(self, *args, **kwargs):
        return self.memory.ingest(edits(*args, **kwargs))["snapshot"]

    def ask(self, **kwargs):
        return self.memory.experience(
            "local attention", model="slm", dataset="target", study="pilot", **kwargs
        )

    def test_prior_snapshot_and_task_balanced_support(self):
        first = self.learn("a", [0.1, 0.2])
        earlier = self.ask()
        for i in range(5):
            self.learn("a", [0.04, 0.08], name=f"scale {i}")
        self.assertEqual(self.ask()["support"]["attention"]["support"], 0.333333)
        self.learn("b", [-0.1, -0.2], direction="max")
        current = self.ask()
        self.assertEqual(
            current["support"]["attention"],
            {"tasks": 2, "positive": 1, "negative": 1, "support": 0.0},
        )
        self.assertEqual(
            [e["outcome"] for e in current["examples"]], ["win", "regression"]
        )
        self.assertEqual(self.ask(as_of=first), earlier)
        self.assertEqual(self.ask(as_of=0)["examples"], [])
        with self.assertRaises(ValueError):
            self.ask(as_of=self.memory.snapshot() + 1)

    def test_excludes_target_exposure_other_study_and_model(self):
        for key, options in [
            ("target", {}),
            ("related", {"exposure": ["target"]}),
            ("Target ", {}),
            ("tainted", {"exposure": ["TARGET"]}),
            ("foreign", {"study": "other"}),
            ("rnn", {"model": "gr"}),
        ]:
            self.learn(key, [0.1, 0.2], **options)
        self.assertEqual(self.ask()["counts"], {})
        self.assertEqual(self.ask()["support"], {})

    def test_misses_are_not_all_regressions(self):
        self.learn("partial", [0.1])
        self.learn("crash", [0.05, None])
        self.learn("small", [0.001, 0.002])
        self.learn("split", [0.1, -0.02])
        self.learn("equal", [0.0, 0.0])
        self.learn("duplicate", [0.1, 0.2])
        self.learn("duplicate", [0.3, 0.4], name="extra")
        # Same measured configuration and seeds under different run IDs.
        repeated = list(edits("duplicate", [0.1, 0.2], name="repeat"))
        for t in repeated:
            t.hypothesis = t.hypothesis.removesuffix(" repeat")
        self.memory.ingest(repeated)
        result = self.ask()
        self.assertEqual(result["counts"], {"incomplete": 3, "mixed": 3, "win": 1})
        self.assertEqual(result["support"]["attention"]["tasks"], 4)
        self.assertNotIn("crash", [e["dataset"] for e in result["examples"]])
        self.learn("invalid", [0.1, 0.2], minimum=-1)
        with self.assertRaises(ValueError):
            self.ask()

    def test_combined_cli_and_decision_replay(self):
        scope = {
            "choices": {"mixer": ["rnn", "conv"]},
            "trials": [
                {
                    "config": {"mixer": "rnn"},
                    "score": 1.0,
                    "elements": 10,
                    "eligible": True,
                },
                {
                    "config": {"mixer": "conv"},
                    "score": 1.2,
                    "elements": 10,
                    "eligible": True,
                },
            ],
            "track": "quality",
            "incumbent": 1,
            "actions": [],
        }
        options = {
            "mode": "combined",
            "dataset": "target",
            "model": "slm",
            "graph": retrieval.path("slm"),
            "metric": "nll",
            "direction": "min",
            "scope": scope,
        }
        query = "local attention"
        plain = reflect(query, **options)
        self.assertNotIn("experience", plain)
        for invalid in (
            {"memory": self.memory},
            {"experience_study": "pilot"},
            {"as_of": 0},
        ):
            with self.assertRaises(ValueError):
                reflect(query, **options, **invalid)
        at = self.learn("a", [0.1, 0.2])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger.db"
            with ExperimentMemory(path) as db:
                db.ingest(self.memory.records())
            args = cli.parser().parse_args(
                [
                    "reflect",
                    str(options["graph"]),
                    query,
                    "--mode",
                    "combined",
                    "--dataset",
                    "target",
                    "--model",
                    "slm",
                    "--metric",
                    "nll",
                    "--direction",
                    "min",
                    "--scope",
                    json.dumps(scope),
                    "--memory",
                    str(path),
                    "--experience-study",
                    "pilot",
                    "--as-of",
                    str(at),
                ]
            )
            saved = cli.run(args)
        self.assertNotEqual(plain["packet_id"], saved["packet_id"])
        self.assertEqual(saved["experience"], self.ask())
        options.update(memory=self.memory, experience_study="pilot")
        self.learn("b", [-0.1, -0.2])
        self.assertEqual(saved, reflect(query, **options, as_of=at))
        old = {
            "packet_id": saved["packet_id"],
            "choice": None,
            "why": "Weak match",
            "check": "Measure NLL",
        }
        with self.assertRaisesRegex(ValueError, "Stale"):
            reflect(query, **options, decision=old)
