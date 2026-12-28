"""Validate Combined Reflection offline, with optional replay of the CPU study."""

import json
import unittest
from collections import Counter
from copy import deepcopy
from importlib.util import find_spec

from benchmark.paper_memory import retrieval
from core import cli, reflect

HAS_ML = all(find_spec(name) for name in ("torch", "sklearn", "numpy", "scipy"))
if HAS_ML:
    from benchmark.autoresearch import engine, plateau
    from benchmark.combined import analysis, evaluate, history, inspect_case, protocol
    from benchmark.paper_memory import experiment


class CombinedMode(unittest.TestCase):
    def setUp(self):
        control = {"mixer": "attention", "width": "16"}
        contrast = {
            "donor": "external",
            "axis": "mixer",
            "before": "attention",
            "after": "gru",
            "from_trial": 1,
            "to_trial": 2,
            "metric": "nll",
            "gains": [0.4, 0.5],
            "size_delta": 0.05,
        }
        self.scope = {
            "choices": {"mixer": ["attention", "gru", "conv"], "width": ["16", "8"]},
            "trials": [
                {"config": control, "score": 1.0, "elements": 100, "eligible": True},
                {
                    "config": {"mixer": "gru", "width": "8"},
                    "score": 1.2,
                    "elements": 40,
                    "eligible": False,
                },
                {
                    "config": {"mixer": "conv", "width": "16"},
                    "score": 1.1,
                    "elements": 120,
                    "eligible": False,
                },
            ],
            "track": "perf",
            "incumbent": 1,
            "actions": [
                {
                    "axis": "mixer",
                    "value": "gru",
                    "paper": "slm/1412.3555v1",
                    "analogy": "mixer to gru",
                    "contrasts": [
                        contrast,
                        dict(contrast, from_trial=3, to_trial=4),
                        dict(contrast, donor="worse", gains=[-0.2, -0.4]),
                        dict(contrast, donor="mixed", gains=[-0.3, 0.1]),
                    ],
                }
            ],
        }
        self.args = {
            "mode": "combined",
            "dataset": "target",
            "model": "slm",
            "graph": retrieval.path("slm"),
            "metric": "nll",
            "direction": "min",
            "scope": self.scope,
        }

    def review(self, **kw):
        return reflect("Recurrent mixer", **self.args, **kw)

    def test_control_misses_and_single_vote_per_donor(self):
        action = self.scope["actions"][0]
        self.scope["actions"].extend(
            [
                dict(action, value="conv"),
                dict(action, value="invalid"),
                dict(action, axis="width", value="8", contrasts=[]),
            ]
        )
        result = self.review()
        self.assertEqual(
            result["rejected"],
            {"already_measured": 1, "infeasible": 1, "no_analogy": 1},
        )
        (probe,) = result["candidates"]
        self.assertEqual(probe["control"], "attention")
        self.assertEqual(probe["bundled"], [2])
        self.assertEqual(probe["failures"], [2])
        self.assertEqual(probe["donors"], {"positive": 1, "negative": 1, "mixed": 1})
        self.assertAlmostEqual(result["progress"]["misses"][0]["quality_delta"], -0.2)
        self.assertIsNone(result["decision"])

    def test_feedback_retires_probe_and_old_choice(self):
        packet = self.review()
        choice = {
            "packet_id": packet["packet_id"],
            "choice": packet["candidates"][0]["id"],
            "why": "Test recurrence in isolation",
            "check": "Reject if NLL rises above 1.05",
        }
        self.assertEqual(self.review(decision=choice)["decision"]["status"], "inspect")
        self.assertEqual(
            self.review(agent=lambda _: dict(choice, choice=None))["decision"][
                "status"
            ],
            "abstain",
        )
        self.scope["trials"].append(
            {
                "config": {"mixer": "gru", "width": "16"},
                "score": 1.3,
                "elements": 80,
                "eligible": False,
            }
        )
        self.assertFalse(self.review()["candidates"])
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.review(decision=choice)

    def test_exclude_target_duplicate_nonfinite_and_unpaired_evidence(self):
        data = self.scope["actions"][0]["contrasts"]
        good = deepcopy(data[0])
        for changes in [
            {"donor": "target"},
            {"from_trial": 4, "to_trial": 3},
            {"size_delta": float("inf")},
            {"gains": [0.1]},
            {"gains": [0.2, float("nan")]},
            {"test_gain": 0.2},
        ]:
            data[0] = dict(good, **changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.review()
        data[0] = good
        self.scope["incumbent"] = 2
        with self.assertRaises(ValueError):
            self.review()

    def test_cli_matches_api(self):
        args = cli.parser().parse_args(
            [
                "reflect",
                str(self.args["graph"]),
                "Recurrent mixer",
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
                json.dumps(self.scope),
            ]
        )
        self.assertEqual(cli.run(args), self.review())


@unittest.skipUnless(HAS_ML, "Requires the CPU architecture environment")
class PairedCombinedStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = protocol.ROOT / "results"
        cls.journal = list(evaluate.verified(cls.folder))

    def test_donors_are_distinct_from_evaluation(self):
        records = [r for family in retrieval.LABELS for r in history.records(family)]
        self.assertEqual(len(history.DONORS), 51)
        self.assertEqual(len(records), 544)
        for row in records:
            key = row["donor"]
            task = engine.retired_task(key) or engine.TASKS[key]
            self.assertIn(task.suite, ("search", "transfer"))
            self.assertTrue(task.source.startswith("Simulated "))
            self.assertNotEqual(row["before"], row["after"])
            self.assertEqual(len(row["gains"]), 2)
            inverse = protocol.oriented(row, True)
            self.assertEqual(inverse["gains"], [-v for v in row["gains"]])
            self.assertAlmostEqual(
                protocol.oriented(inverse, True)["size_delta"], row["size_delta"]
            )

    def test_same_tasks_and_trials_with_only_visible_feedback(self):
        for seed in protocol.PLAN["order_seeds"]:
            left, a = experiment.packet(seed, "plain")
            right, b = protocol.packet(seed)
            self.assertEqual(
                left,
                "\n".join(
                    line
                    for line in right.split("\n")
                    if not line.startswith(("Control T", "p1 ", "p2 "))
                ),
            )
            self.assertEqual(a, [dict(r, tags=[]) for r in b])
            self.assertEqual(Counter(len(r["tags"]) for r in b), {1: 1, 2: 29})
        task = engine.TASKS[experiment.order(731)[0]]
        trials = plateau.record(task)["trials"]
        clean = protocol.review(task, trials)
        altered = deepcopy(trials)
        altered[0]["test_gain"] = 100
        self.assertEqual(protocol.review(task, altered), clean)
        with self.assertRaises(ValueError):
            protocol.review(task, trials + trials)

    def test_frozen_controls_and_matched_reviews(self):
        self.assertEqual(len(self.journal), 270)
        frozen, _ = evaluate.controls()
        self.assertEqual(
            [r for r, _, _ in self.journal if r["arm"] != "combined"], frozen
        )
        for item, a, b in self.journal:
            self.assertNotEqual(a["pack"], b["pack"])
            if item["arm"] == "combined":
                first, last = item["decisions"]
                self.assertNotEqual(first["packet_id"], last["packet_id"])
        changed = deepcopy(
            next(r for r, _, _ in self.journal if r["arm"] == "combined")
        )
        changed["decisions"].reverse()
        with self.assertRaises(ValueError):
            evaluate.previous.verify_lock(
                changed,
                changed["run"]["task"],
                "combined",
                changed["order_seed"],
                attribution_for_history=protocol.attribution,
            )

    def test_inspect_example_replays_visible_round_only(self):
        key = "plateau.slm.statement"
        task = engine.TASKS[key]
        item = next(
            r
            for r, _, _ in self.journal
            if r["arm"] == "combined"
            and r["order_seed"] == 731
            and r["run"]["task"] == key
        )
        for step, decision in zip((4, 7), item["decisions"], strict=True):
            rows = inspect_case.history(key, step, 731)
            self.assertEqual(rows, item["run"]["trials"][:step])
            self.assertNotIn(f"T{step + 1}  ", inspect_case.describe(task, rows))
            self.assertEqual(
                protocol.review(task, rows)["packet_id"], decision["packet_id"]
            )
        usage = analysis._alignment(item)
        self.assertTrue(usage["changed"])
        for stage in ("batch", "last"):
            self.assertTrue(usage[stage]["cited_and_tested"])
            self.assertFalse(usage[stage]["locked"])

    def test_replay_all_scores(self):
        data = analysis.summarize(self.journal)
        self.assertEqual(data, json.loads((self.folder / "summary.json").read_text()))
        self.assertEqual(
            analysis.scorecard(self.journal), (protocol.ROOT / "RESULTS.md").read_text()
        )
        self.assertEqual(data["pairs"], 90)
        for arm in ("plain", "reflect"):
            for pack in evaluate.PACKS:
                comparison = data["comparisons"][arm][pack]
                total = (
                    data["arms"]["combined"][pack]["confirmed"]
                    - data["arms"][arm][pack]["confirmed"]
                )
                self.assertAlmostEqual(total / 90, comparison["delta"])
                self.assertEqual(
                    total, comparison["combined_only"] - comparison["control_only"]
                )
