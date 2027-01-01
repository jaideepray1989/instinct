"""Protocol, scoring, measurement replay and CPU smoke tests for heuristic learning."""

import csv
import json
import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark.heuristics import (
    baselines,
    catalog,
    protocol,
    report,
    scoring,
    session,
    study,
    validation,
)
from benchmark.heuristics.__main__ import compare


class Pilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = session.load(session.REFERENCE)

    def test_calibration_and_coverage(self):
        stats = validation.validate(self.panel, release=True)
        self.assertEqual(stats["sources"], 112)
        self.assertEqual(stats["targets"], 56)
        self.assertEqual(stats["retry_helps"], 28)
        self.assertEqual(stats["retry_hurts"], 28)
        self.assertEqual(stats["transfer_helps"] + stats["transfer_hurts"], 56)
        self.assertGreaterEqual(stats["same_best"], 50)
        report.pages(self.panel)

    def test_bad_arms_labels_and_coverage_are_detected(self):
        for key in ("duplicate", "nan", "shape", "anchors", "leak", "coverage"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                p = deepcopy(self.panel)
                t = next(iter(p["targets"].values()))
                if key == "duplicate":
                    t["packs"][0] = t["packs"][1]
                if key == "nan":
                    t["packs"][0][0][0] = float("nan")
                if key == "shape":
                    t["explore"][0].pop()
                if key == "anchors":
                    a, b = catalog.spec()["event"]["retry"]
                    prior = p["sources"]["event"][0]["observations"]
                    prior[a], prior[b] = prior[b], prior[a]
                if key == "leak":
                    p["sources"]["match"][0]["winner"] = "101"
                if key == "coverage":
                    p["targets"].popitem()
                validation.validate(p)

    def test_only_observed_history_in_packets(self):
        for horizon in catalog.HORIZONS:
            init = protocol.start(self.panel, horizon)
            brief = protocol.packet(self.panel, init)
            self.assertEqual(len(brief["rows"]), 56)
            for code, row in brief["rows"].items():
                self.assertEqual(len(row["history"]), horizon)
                self.assertEqual(
                    set(row),
                    {
                        "family",
                        "problem",
                        "axes",
                        "metric",
                        "cue",
                        "history",
                        "transfer",
                        "retry",
                        "starter",
                    },
                )
                for src in row["history"]:
                    self.assertEqual(set(src), {"cue", "scores"})
                    self.assertEqual(len(src["scores"]), 8)
                self.assertNotIn(protocol.codes(0)[code], json.dumps(row))
            p = deepcopy(self.panel)
            # Private measurements have no influence on any pre-edit observation.
            next(iter(p["targets"].values()))["packs"][0][0][0] = 123
            self.assertEqual(protocol.packet(p, protocol.start(p, horizon)), brief)
        with self.assertRaises(ValueError):
            protocol.start(self.panel, 9)
        self.assertNotEqual(protocol.codes(0), protocol.codes(1))

    def test_shuffle_is_deterministic_and_past_only(self):
        for h in [2, 4, 8]:
            for stream in catalog.STREAMS:
                a = protocol.history(self.panel, stream, h, "raw", 2)
                b = protocol.history(self.panel, stream, h, "shuffled", 2)
                self.assertEqual(
                    b, protocol.history(self.panel, stream, h, "shuffled", 2)
                )
                self.assertCountEqual([x["cue"] for x in a], [x["cue"] for x in b])
                self.assertTrue(
                    all(
                        x["cue"] != y["cue"] and x["scores"] == y["scores"]
                        for x, y in zip(a, b)
                    )
                )

    def test_budget_repeat_and_separate_selection(self):
        r = protocol.start(self.panel)
        plan = {
            c: {"first": "100", "transfer": 0.25, "retry": 0.9, "confidence": 0.5}
            for c in protocol.codes(0)
        }

        def action(code):
            return dict.fromkeys(plan, code)

        r = protocol.advance(r, plan)
        plan["H01"]["first"] = "111"
        obs = protocol.packet(self.panel, r)["rows"]["H01"]
        self.assertEqual(len(obs), 1)
        self.assertEqual(obs[0]["arm"], "100")
        fresh = protocol.advance(r, action("010"))
        repeat = protocol.advance(r, action("100"))
        repeated = protocol.packet(self.panel, repeat)["rows"]["H01"]
        self.assertEqual([o["replicate"] for o in repeated], [0, 1])
        self.assertEqual(
            [o["replicate"] for o in protocol.packet(self.panel, fresh)["rows"]["H01"]],
            [0, 0],
        )
        with self.assertRaises(ValueError):
            protocol.advance(repeat, action("010"))
        with self.assertRaises(ValueError):
            scoring.score(self.panel, repeat)
        fixed = protocol.advance(repeat, action("100"))
        alternate = protocol.advance(fresh, action("000"))
        self.assertEqual(
            protocol.packet(self.panel, fixed), protocol.packet(self.panel, alternate)
        )
        selection = protocol.packet(self.panel, fixed)["rows"]["H01"]
        self.assertEqual(len(selection["scores"]), 8)
        self.assertNotIn("starter", selection)
        locked = protocol.advance(fixed, action("111"))
        self.assertTrue(
            all(v["repeat"] for v in scoring.score(self.panel, locked).values())
        )
        with self.assertRaises(ValueError):
            protocol.advance(locked, action("001"))
        locked["rounds"][2]["H01"] = "000"
        with self.assertRaises(ValueError):
            scoring.score(self.panel, locked)

    def test_bad_decisions_and_mutated_panel(self):
        locked = baselines.run(self.panel)
        init = protocol.start(self.panel)
        for field, bad in [
            ("first", "000"),
            ("first", "001 "),
            ("transfer", True),
            ("retry", float("nan")),
            ("confidence", 1.01),
            ("extra", 0),
        ]:
            plan = deepcopy(locked["rounds"][0])
            plan["H01"][field] = bad
            with self.subTest(field=field), self.assertRaises(ValueError):
                protocol.advance(init, plan)
        with self.assertRaises(ValueError):
            protocol.advance(init, {})
        p = deepcopy(self.panel)
        p["draw"] = "1" * 64
        with self.assertRaises(ValueError):
            scoring.score(p, locked)

    def test_effect_replication_and_metric_direction(self):
        def panel(delta):
            return [[0.5] * 24, [0.5 + delta] * 24]

        for metric, label in [("rmse", "hurts"), ("nll", "hurts"), ("ndcg", "helps")]:
            self.assertEqual(
                scoring.verdict([panel(0.1), panel(0.02)], metric, (0, 1)), label
            )
            self.assertIsNone(
                scoring.verdict([panel(0.1), panel(-0.1)], metric, (0, 1))
            )
            self.assertEqual(
                scoring.verdict([panel(0), panel(0)], metric, (0, 1)), "small"
            )
        uncertain = panel(0)
        uncertain[1] = [0.1, 0.9] * 12
        self.assertIsNone(scoring.verdict([uncertain, uncertain], "rmse", (0, 1)))
        self.assertEqual(scoring.utilities(panel(0), "nll")[2], 20000)

    def test_regret_decomposition_control_and_bootstrap(self):
        cold = baselines.run(self.panel, "association", 0)
        self.assertEqual(cold, baselines.run(self.panel, "neighbors", 0))
        a = scoring.score(self.panel, cold)
        for r in a.values():
            self.assertAlmostEqual(r["regret"], r["search_regret"] + r["choice_regret"])
            self.assertLessEqual(r["search_regret"], r["first_regret"] + 1e-12)
            self.assertEqual(r["selection_regret"], r["leader_regret"])
        self.assertEqual(scoring.paired([a], [a])["saved"], 0)
        summary = scoring.summarize([a])
        self.assertAlmostEqual(summary["selection_hit"], 35 / 56)
        self.assertEqual(summary["matched_pairs"], 55)
        self.assertAlmostEqual(summary["retry_correct"], 46 / 56)
        with self.assertRaises(ValueError):
            scoring.paired([a], [])

    def test_append_only_session_and_paired_join(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            session.save(root / "bad", 0)
            (root / "bad").write_text('{"H01":0,"H01":1}')
            with self.assertRaises(ValueError):
                session.load(root / "bad")
            for horizon in (0, 8):
                folder = root / str(horizon)
                session.begin(folder, session.REFERENCE, horizon)
                r = baselines.run(self.panel, "neighbors", horizon)
                for stage, answers in zip(protocol.STAGES, r["rounds"], strict=True):
                    path = folder / f"out-{stage}.json"
                    session.export(folder, path)
                    self.assertEqual(session.load(path)["stage"], stage)
                    session.submit(folder, answers)
                self.assertEqual(session.restore(folder)[1], r)
            with self.assertRaises(ValueError):
                compare([root / "0", root / "0"], [root / "8"])
            self.assertEqual(compare([root / "0"], [root / "8"])["draws"], 1)
            path = folder / "plan.json"
            bad = session.load(path)
            bad["answers"]["H01"]["retry"] = 0.77777
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                session.restore(folder)

    def test_paired_researchers_and_published_study(self):
        result = study.replay()
        paths = catalog.ROOT / "results"
        self.assertEqual(study.render(result), (paths / "README.md").read_text())
        with TemporaryDirectory() as d:
            out = Path(d) / "targets.csv"
            study.write_targets(result, out)
            with out.open(newline="") as file:
                targets = list(csv.DictReader(file))
            self.assertEqual(len(targets), 56)
            self.assertEqual({t["target"] for t in targets}, set(catalog.tasks()))
            for panel, prefix in (("calibration", ""), ("replication", "replication_")):
                self.assertAlmostEqual(
                    sum(float(row[prefix + "allocation_saved"]) for row in targets)
                    / 56,
                    result[panel]["paired"]["regret"]["saved"],
                )
            with self.assertRaises(FileExistsError):
                study.write_targets(result, out)
        for measurement in result.values():
            self.assertEqual(
                measurement["ceiling"]["at_least_90_percent"],
                {"cold": [], "experienced": ["retry_correct"]},
            )
            self.assertEqual(set(measurement["runs"]), {"cold", "experienced"})
            for group in measurement["runs"].values():
                self.assertEqual(len(group["outcomes"]), 3)
                self.assertTrue(all(len(rows) == 56 for rows in group["outcomes"]))
                self.assertEqual(group["summary"]["retry_matched_pairs"], 56)
            self.assertEqual(
                measurement["runs"]["experienced"]["summary"]["retry_correct"],
                153 / 168,
            )
            self.assertAlmostEqual(
                measurement["runs"]["experienced"]["summary"]["retry_both_correct"],
                139 / 168,
            )
            self.assertEqual(
                measurement["runs"]["cold"]["summary"]["retry_both_correct"], 113 / 168
            )

    def test_replication_rejects_observation_changes_and_pack_reuse(self):
        locked = baselines.run(self.panel)
        replica = session.load(catalog.ROOT / "results" / "replication.json")
        key = next(iter(replica["targets"]))
        for field in ("cue", "explore", "selection", "packs", "draw", "history"):
            p = deepcopy(replica)
            if field == "draw":
                p["draw"] = self.panel["draw"]
            elif field == "history":
                p["sources"]["event"][0]["cue"][0][1] = 10.0
            elif field == "packs":
                p["targets"][key]["packs"][0] = self.panel["targets"][key]["packs"][1]
            else:
                p["targets"][key][field][0][0] += 0.0001
            with self.subTest(field=field), self.assertRaises(ValueError):
                scoring.score(self.panel, locked, replication=p)

    def test_one_sided_policy_cannot_solve_opposite_pairs(self):
        record = protocol.start(self.panel)
        plan = {
            c: {"transfer": 1.0, "retry": 0.5, "first": "001", "confidence": 0.99}
            for c in protocol.codes(0)
        }
        for stage in (plan, *[dict.fromkeys(plan, "001") for _ in range(3)]):
            record = protocol.advance(record, stage)
        summary = scoring.summarize([scoring.score(self.panel, record)])
        self.assertEqual(summary["retry_correct"], 0.5)
        self.assertEqual(summary["both_correct"], 0.0)
        self.assertEqual(summary["retry_both_correct"], 0.0)
        self.assertEqual(summary["repeat_failure"], 0.0)
        self.assertEqual(summary["missed_retry"], 1.0)


@unittest.skipUnless(find_spec("torch"), "Requires CPU PyTorch")
class Training(unittest.TestCase):
    def test_paths_and_cpu_fit_match_saved_evidence(self):
        from benchmark.heuristics import train

        train.torch.set_num_threads(1)
        panel = session.load(session.REFERENCE)
        self.assertEqual(set(train.ENCODERS), set(catalog.STREAMS))
        for s, c in catalog.spec().items():
            with self.subTest(stream=s):
                i = c["targets"][0]
                tid = catalog.target_id(s, i)
                scores = train.train(s, i, "probe", 2, evaluation=64)
                saved = panel["targets"][tid]
                self.assertEqual(train.cues(s, i), saved["cue"])
                for row, expected in zip(scores, saved["explore"], strict=True):
                    for x, y in zip(row, expected, strict=True):
                        self.assertAlmostEqual(x, y, places=4)
                self.assertEqual(len(set(map(tuple, scores))), 8)

    def test_set_encoders_are_permutation_invariant(self):
        from benchmark.heuristics import train

        torch = train.torch
        z = torch.randn(30, 13, 16, generator=torch.Generator().manual_seed(353))
        for stream in ("count", "cloud"):
            alt = z.clone()
            # All bags have at least three real elements. Leave nuisance channels intact.
            alt[:, :2, :3] = z[:, :2, :3].flip(-1)
            before = train.ENCODERS[stream](z)[1]
            after = train.ENCODERS[stream](alt)[1]
            for a, b in zip(before, after, strict=True):
                for left, right in zip(a, b, strict=True):
                    torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-5)
