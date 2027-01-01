"""Test the paired comparison with and without the CPU training dependencies."""

import json
import unittest
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.researchers import scorecard
from examples.researchers.router import Router

HAS_ML = all(find_spec(k) for k in ("torch", "numpy", "scipy", "sklearn"))


class Routing(unittest.TestCase):
    def setUp(self):
        self.history = [
            {"trial": 1, "eligible": True, "gain": 0.0},
            {"trial": 2, "eligible": True, "gain": 0.3},
        ]
        self.router = Router("Hybrid", self.history)

    def edit(self, gain, eligible=True, suite="discovery"):
        agent, view = self.router.next(suite, self.history)
        visible = [r["trial"] for r in view]
        row = {"trial": len(self.history) + 1, "gain": gain, "eligible": eligible}
        self.router.observe(row)
        self.history.append(row)
        return agent, visible

    def test_switch_on_next_edit_and_keep_ada_in_selection_pool(self):
        self.assertEqual(self.edit(0.3)[0], "Ada")
        self.assertEqual(self.edit(0.9, eligible=False)[0], "Ada")
        self.assertIsNone(self.router.record()["first_bo"])
        self.assertEqual(self.edit(0.4), ("Bo", [1, 2]))
        self.assertEqual(self.edit(0.5), ("Bo", [1, 2, 5]))
        self.assertEqual(self.router.record()["first_bo"], 3)
        self.assertEqual(len(self.history), 6)

    def test_strict_improvement_resets_and_grid_keeps_full_history(self):
        self.edit(0.1)
        self.edit(0.4)
        self.edit(0.35)
        self.assertEqual(self.edit(None, eligible=False)[0], "Ada")
        self.assertEqual(self.edit(0.45, suite="plateau"), ("Bo", [1, 2, 3, 4, 5, 6]))
        self.assertEqual(self.router.record()["first_bo"], 5)

    def test_plain_arms_never_switch(self):
        for arm in ("Ada", "Bo"):
            router = Router(arm, self.history)
            for i in range(3):
                self.assertEqual(router.next("discovery", self.history)[0], arm)
                router.observe({"trial": 3 + i, "error": "rejected"})
            self.assertIsNone(router.record()["first_bo"])


class ArchivedComparison(unittest.TestCase):
    def test_all_tasks_and_pairings(self):
        rows = scorecard.read_csv()
        counts = Counter(r["task_id"].split(".")[0] for r in rows)
        self.assertEqual(
            counts,
            {
                "search": 20,
                "transfer": 50,
                "plateau": 30,
                "diagnosis": 50,
                "discovery": 50,
                "interactions": 40,
            },
        )
        self.assertEqual(sum(bool(r["first_bo_edit"]) for r in rows), 182)
        self.assertEqual(sum(r["selected_from"] == "Bo" for r in rows), 37)
        self.assertEqual(sum(int(r["changed_vs_ada"]) for r in rows), 37)
        report = " ".join(scorecard.render(rows).split())
        self.assertIn("Overall 240 167 158 166 173 172 172 3/233/4 17/214/9", report)
        self.assertIn(
            "Hard Discovery mean points Ada 10.29 Bo 5.41 Hybrid 9.14", report
        )

    def test_unresolved_forecast_is_neither_hit_nor_miss(self):
        row = next(
            r for r in scorecard.read_csv() if r["task_id"].startswith("interactions.")
        )
        row["ada_success"] = row["hybrid_success"] = ""
        with self.assertRaises(ValueError):
            scorecard.render([row])
        row["bo_success"] = ""
        self.assertIn("Predictions scored on 0/1", scorecard.render([row]))

    def test_reject_double_counting_and_impossible_switch(self):
        row = scorecard.read_csv()[0]
        with self.assertRaises(ValueError):
            scorecard.render([row, row])
        with self.assertRaises(ValueError):
            scorecard.render([dict(row, first_bo_edit="2")])


@unittest.skipUnless(HAS_ML, "Requires the CPU benchmark dependencies")
class PairedRound(unittest.TestCase):
    def test_diagnosis_controls_match_recorded_run(self):
        import csv

        from examples.researchers import diagnosis_audit

        path = scorecard.ARCHIVE.with_name("diagnosis-evidence.csv")
        with path.open(encoding="utf8") as stream:
            recorded = list(csv.DictReader(stream))
        self.assertEqual(diagnosis_audit.audit(), recorded)
        rows = scorecard.read_csv(path.with_name("diagnosis-calibration.csv"))
        self.assertEqual({r["task"] for r in recorded}, {r["task_id"] for r in rows})
        for arm in scorecard.ARMS:
            self.assertEqual(sum(int(r[arm.lower() + "_success"]) for r in rows), 7)
            self.assertEqual(sum(int(r[arm.lower() + "_confirmed"]) for r in rows), 49)

    def test_one_real_discovery_round(self):
        from examples.researchers.runner import benchmark

        key = "discovery.tabular.phase-lock"
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "round"
            rows = benchmark([key], out)
            self.assertEqual(rows, scorecard.read_csv(out / "paired.csv"))
            with self.assertRaises(FileExistsError):
                benchmark([key], out)
            receipts = json.loads((out / "receipts.json").read_text())[key]
            routes = json.loads((out / key / "routes.json").read_text())
            packs = json.loads((out / "packs.json").read_text())
            self.assertEqual(len(set(packs.values())), 2)
            for arm in scorecard.ARMS:
                run = json.loads((out / key / f"{arm}.json").read_text())
                score = json.loads((out / key / f"{arm}.score.json").read_text())
                self.assertEqual(len(routes[arm]["steps"]), 6)
                self.assertEqual(len(run["trials"]), 8)
                self.assertEqual(run["lock"]["invalid"], 0)
                self.assertEqual(
                    run["lock"]["selected"], run["lock"]["validation_best"]
                )
                self.assertEqual(receipts[arm], score["commitment"])
                self.assertEqual(
                    {p["pack"] for p in score["packs"]}, set(packs.values())
                )
                self.assertTrue(all(len(p["final"]) == 3 for p in score["packs"]))
