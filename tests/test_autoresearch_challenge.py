"""Check Discovery's public starting point and two-pack scoring without running submissions."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from unittest import mock

HAS_ML = all(find_spec(name) for name in ("torch", "numpy", "sklearn", "scipy"))
if HAS_ML:
    import torch

    from benchmark.autoresearch import (
        __main__,
        challenge,
        discovery_report,
        engine,
        incumbents,
        judge,
        participant,
        study,
    )

KEY = "discovery.sets.peak-load"


@unittest.skipUnless(HAS_ML, "Requires the CPU architecture environment")
class DiscoveryRules(unittest.TestCase):
    def test_headroom_and_direction(self):
        for metric, before, after, minimum in [
            ("rmse", 4, 3, 0.12),
            ("nll", 2, 1.5, 0.06),
            ("ndcg@10", 0.8, 0.85, 0.005),
        ]:
            with self.subTest(metric=metric):
                gain = challenge.compare_scores(metric, [before] * 3, [after] * 3)
                self.assertAlmostEqual(gain["minimum"], minimum)
                self.assertAlmostEqual(gain["headroom_fraction"], 0.25)
                self.assertEqual(gain["wins"], 3)
                loss = challenge.compare_scores(metric, [after] * 3, [before] * 3)
                self.assertAlmostEqual(loss["headroom_fraction"], -0.25)
        self.assertTrue(
            challenge.compare_scores("ndcg@10", [0.7] * 3, [0.9, 0.9, 0.58])["severe"]
        )
        for values in [[1], [1, float("nan")]]:
            with self.assertRaises(ValueError):
                challenge.compare_scores("nll", [1, 1], values)

    def test_tournament_excludes_ineligible_designs(self):
        task = engine.TASKS[KEY]
        starter = {"score": 1, "parameters": 20, "buffers": 0}
        designs = {
            "small": {
                "validation": {**starter, "score": 0.9},
                "selection": {"score": 0.8},
            },
            "large": {
                "validation": {**starter, "score": 0.7, "parameters": 30},
                "selection": {"score": 0.8},
            },
        }
        # Equal selection scores favor smaller models, independently of validation rank.
        self.assertEqual(incumbents.choose(task, starter, designs), "small")
        designs["large"]["selection"]["score"] = 0.6
        self.assertEqual(incumbents.choose(task, starter, designs), "large")
        designs["large"]["validation"]["score"] = 1
        self.assertEqual(incumbents.choose(task, starter, designs), "small")
        designs["small"]["validation"]["score"] = 1.1
        with self.assertRaises(ValueError):
            incumbents.choose(task, starter, designs)

    def locked(self, new_score=0.8):
        # Supply controlled validation fits, leaving session locking and scoring intact.
        task = engine.TASKS[KEY]

        def fits(value):
            info = {"score": value, "parameters": 4, "buffers": 0}
            return {
                **info,
                "fits": [
                    {**info, "seed": s, "cpu_seconds": 0.25, "loss": [1.0, 0.9, 0.8]}
                    for s in engine.VALIDATION
                ],
            }

        with mock.patch.object(
            study, "evaluate", side_effect=[fits(2.0), fits(1.0), fits(new_score)]
        ):
            prefix = study.new_session(task)
            study.attempt(prefix, {"source": "incumbent"}, "Learn the upper tail")
            fixed = prefix["trials"]
            patch = mock.patch.object(
                incumbents, "prefix", side_effect=lambda _: deepcopy(fixed)
            )
            patch.start()
            self.addCleanup(patch.stop)
            run = challenge.start(task)
            study.attempt(run, {"source": "incumbent"}, "Repeated model")
            study.attempt(run, {"source": "edit"}, "Change the readout")
            study.lock(run)
        packs = [
            {
                "pack": str(i) * 64,
                "task": KEY,
                "metric": "rmse",
                "commitment": run["commitment"],
                "selected": run["lock"]["selected"],
                "examples": 10,
                "incumbent_size": 4,
                "final_size": 4,
                "incumbent": [1.0] * 3,
                "final": [value] * 3,
            }
            for i, value in enumerate([0.7, 0.9])
        ]
        return run, packs

    def test_both_packs_and_validation_must_pass(self):
        run, packs = self.locked()
        result = challenge.assess(run, packs)
        self.assertTrue(result["confirmed"] and result["supported"])
        self.assertAlmostEqual(result["points"], 10.0)
        self.assertEqual((result["edits"], result["invalid"]), (2, 1))
        self.assertAlmostEqual(result["points_per_edit"], 5.0)
        self.assertAlmostEqual(result["validation_fit_cpu_seconds"], 0.5)
        for scores in [[0.99] * 3, [0.2, 1.1, 1.1]]:
            packs[1]["final"] = scores
            self.assertFalse(challenge.assess(run, packs)["confirmed"])
        run, packs = self.locked(new_score=0.99)
        self.assertFalse(challenge.assess(run, packs)["confirmed"])

    def test_feedback_matches_incumbent_and_preserves_lock(self):
        run, packs = self.locked(new_score=1.1)
        chosen = run["trials"][run["lock"]["selected"] - 1]
        self.assertEqual(chosen["trial"], 2)
        # The edit beat the original starter, but still lost to the incumbent.
        edit = run["trials"][-1]
        self.assertGreater(edit["gain"], 0)
        shown = __main__.discovery_feedback(run, edit)
        self.assertEqual(shown["reference_trial"], 2)
        self.assertAlmostEqual(shown["gain"], -0.1)
        self.assertAlmostEqual(shown["minimum"], 0.03)
        self.assertEqual(__main__.discovery_feedback(run, chosen)["gain"], 0)
        for pack in packs:
            pack["final"] = pack["incumbent"]
        result = challenge.assess(run, packs)
        self.assertFalse(result["confirmed"])
        self.assertEqual(result["points"], 0)

    def test_single_severe_refit_vetoes_an_improved_mean(self):
        run, packs = self.locked()
        packs[1]["final"] = [0.1, 0.1, 2.0]
        result = challenge.assess(run, packs)
        self.assertGreater(result["test"][1]["delta"], result["test"][1]["minimum"])
        self.assertEqual(result["test"][1]["wins"], 2)
        self.assertTrue(result["severe"])
        self.assertFalse(result["confirmed"])
        self.assertEqual(result["points"], -100)

    def test_reject_stale_or_reused_measurements(self):
        run, packs = self.locked()
        for change in [
            {"pack": packs[0]["pack"]},
            {"commitment": "old"},
            {"final_size": 7},
            {"selected": 2},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                challenge.assess(run, [packs[0], {**packs[1], **change}])
        with self.assertRaises(ValueError):
            challenge.score(run, None, None)
        x = torch.zeros(3)
        for inputs, seeds in [(x, [4, 5, 6]), (x + 1, [3, 4, 5])]:
            with (
                mock.patch.object(
                    judge,
                    "private_data",
                    side_effect=[
                        ((x, x), [1, 2, 3], "a" * 64),
                        ((inputs, x), seeds, "b" * 64),
                    ],
                ),
                self.assertRaisesRegex(ValueError, "fresh packs"),
            ):
                challenge.score(run, None, None, reviewed=True)
        run["trials"][1]["validation"]["score"] = 99
        with self.assertRaises(ValueError):
            challenge.check(run)


@unittest.skipUnless(HAS_ML, "Requires the CPU architecture environment")
class DiscoveryArchive(unittest.TestCase):
    @staticmethod
    def cli(*args):
        buf = io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["autoresearch", *map(str, args)]),
            redirect_stdout(buf),
        ):
            __main__.cli()
        return buf.getvalue()

    def test_panel_verification(self):
        panel = incumbents.panel()
        self.assertEqual(len(panel), 50)
        self.assertFalse(set(incumbents.SEEDS) & set(engine.VALIDATION))
        for row in panel.values():
            incumbents.verify(row)
        row = deepcopy(panel[KEY])
        row["winner"] = next(k for k in row["models"] if k != row["winner"])
        with self.assertRaises(ValueError):
            incumbents.verify(row)
        for field in ("selection", "validation"):
            row = deepcopy(panel[KEY])
            row["models"][row["winner"]][field]["fits"][0]["seed"] = -1
            with self.assertRaises(ValueError):
                incumbents.verify(row)

    def test_paired_calibration_is_reproducible(self):
        rows = list(discovery_report.verified())
        self.assertEqual(len(rows), 50)
        stats = discovery_report.summary(rows)
        saved = discovery_report.RESULTS / "summary.json"
        self.assertEqual(stats, json.loads(saved.read_text()))
        for arm, count in (("independent", 16), ("expanded", 17)):
            self.assertEqual(stats[arm]["incumbent_classic_rules"], count)
            self.assertLess(count, stats[arm]["classic"])
            for row in rows:
                if row[arm]["confirmed"]:
                    self.assertTrue(row[arm]["incumbent_classic_rules"])

    def test_default_and_classic_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "run.json"
            rows = json.loads(self.cli("start", KEY, run))
            self.assertEqual(rows, incumbents.prefix(engine.TASKS[KEY]))
            self.assertGreater(rows[1]["gain"], 0)
            with self.assertRaises(ValueError):
                self.cli("lock", run)
            self.cli("export", KEY, root / "hard")
            info = json.loads((root / "hard/task.json").read_text())
            self.assertEqual(info["mode"], "hard")
            self.assertEqual(info["remaining"], engine.BUDGET - 2)
            self.assertEqual(info["incumbent"]["score"], rows[1]["validation"]["score"])
            self.assertEqual(
                (root / "hard/model.py").read_text(), rows[1]["candidate"]["source"]
            )
            self.assertEqual(
                json.loads(self.cli("show", KEY))["incumbent"], info["incumbent"]
            )
            self.cli("export", KEY, root / "classic", "--classic")
            self.assertEqual(
                (root / "classic/model.py").read_text(),
                participant.starter(engine.TASKS[KEY]),
            )
            old = root / "old.json"
            original = json.loads(self.cli("start", KEY, old, "--classic"))
            self.assertEqual(original["trial"], 1)
            self.assertNotIn("challenge", json.loads(old.read_text()))
