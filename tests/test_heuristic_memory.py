"""Public information boundaries, compressed rules and late ranking on the 56 tasks."""

import unittest
from copy import deepcopy

from benchmark.heuristics import protocol, session
from benchmark.heuristics.experience import agent, experiment, rules


class Memory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = session.load(session.REFERENCE)
        cls.old = session.load(session.REFERENCE.parent / "astra.json")["cold"][0]
        cls.codes = protocol.codes(0)
        cls.drafts = {k: ["010", "101"] for k in cls.codes}
        cls.rounds = [
            cls.drafts,
            *cls.old["rounds"][:3],
            cls.drafts,
            cls.old["rounds"][3],
        ]
        _, cls.parent, cls.state = experiment.drive(
            cls.panel, "reflection", 0, cls.rounds
        )
        cls.original = protocol.packet(cls.panel, protocol.start(cls.panel, 8))["rows"]
        cls.bank = agent.library(cls.original.values())

    def test_source_only_aggregate_and_cross_validation(self):
        self.assertEqual(len(self.bank), 14)
        self.assertEqual(sum(map(len, self.bank.values())), 42)
        scores = []
        for items in self.bank.values():
            self.assertEqual([r["bit"] for r in items], [1, 2, 3])
            for r in items:
                scores.append(r["loo"])
                self.assertEqual(sum(b["sources"] for b in r["branches"]), 8)
                for b in r["branches"]:
                    self.assertGreaterEqual(b["sources"], 2)
                    self.assertEqual(len(b["by_partner"]), 4)
                    self.assertAlmostEqual(
                        sum(b["by_partner"]) / 4, b["gain"], delta=0.011
                    )
        self.assertEqual(sum(scores), 253)
        prior = self.original["H01"]["history"]
        with self.assertRaises(ValueError):
            rules.extract(prior[:7], "rmse")
        other = deepcopy(prior)
        other[0]["packs"] = []
        with self.assertRaises(ValueError):
            rules.extract(other, "rmse")

    def test_switch_direction_and_ordering_of_partner_contexts(self):
        # Bit 2 has off->on gains in partner order (00,01,10,11).
        prior = [
            {
                "cue": [[0.2, 0.2]] * 3,
                "scores": [0.50, 0.50, 0.51, 0.52, 0.50, 0.50, 0.53, 0.54],
            }
            for _ in range(8)
        ]
        for metric, scale in [("ndcg", 1), ("rmse", -1), ("nll", -1)]:
            card = rules.extract(prior, metric)[1]
            self.assertIsNone(card["cut"])
            self.assertEqual(
                card["branches"][0]["by_partner"],
                [scale * v for v in [25, 50, 75, 100]],
            )
            self.assertEqual(card["loo"], 8)

    def test_no_source_rows_or_target_outcomes_in_either_policy(self):
        panel = deepcopy(self.panel)
        for row in panel["targets"].values():
            row["packs"] = []
            row["selection"] = []
            for x in row["explore"][1:]:
                x[:] = [-9999] * 2
        for mode in ("rules", "reflection"):
            with self.subTest(mode=mode):
                for prefix in ([], [self.drafts]):
                    before = experiment.drive(self.panel, mode, 0, prefix)[0]
                    self.assertEqual(
                        before, experiment.drive(panel, mode, 0, prefix)[0]
                    )
                    for doc in before["rows"].values():
                        self.assertNotIn("history", doc)
                        self.assertNotIn("packs", doc)
                        self.assertNotIn("scores", doc)
                        self.assertNotIn("target", doc)
                        self.assertEqual("rules" in doc, bool(prefix))
                        self.assertEqual(
                            "reflection" in doc, bool(prefix) and mode == "reflection"
                        )

    def test_scope_and_single_switch_proposals(self):
        brief = experiment.drive(self.panel, "reflection", 0, [self.drafts])[0]["rows"]
        for doc in brief.values():
            for item in doc["reflection"]["alternatives"]:
                self.assertTrue(agent._eligible(item, doc["drafts"], False))
                self.assertTrue(item["gain"] > 0)
        row = brief["H01"]
        memory = rules.RuleMemory(self.bank)
        q = memory.recall(row, ["001", "101"])
        self.assertEqual(q.bits[0], 0)
        with self.assertRaises(ValueError):
            rules.RuleMemory({}).reflect(q)
        with self.assertRaises(ValueError):
            memory.recall(row, ["011", "011"])
        missing = memory.recall({**row, "problem": "new scope"}, ["100", "110"])
        self.assertEqual(memory.reflect(missing)["status"], "abstained")

    def test_independent_selection_is_blind_to_previous_drafts_and_results(self):
        alt = {k: ["111", "001"] for k in self.codes}
        other = session.load(session.REFERENCE.parent / "astra.json")["experienced"][0]
        replaced = [alt, *other["rounds"][:3], self.drafts]
        before = experiment.drive(self.panel, "reflection", 0, self.rounds[:5])[0]
        after = experiment.drive(self.panel, "reflection", 0, replaced)[0]
        self.assertEqual(before, after)
        self.assertEqual(before["stage"], "select")
        self.assertNotIn("starter", before["rows"]["H01"])
        self.assertEqual(len(before["rows"]["H01"]["scores"]), 8)

    def test_ranked_abstention_and_strict_partial_locks(self):
        packet = experiment.drive(self.panel, "ranked", 0, [], self.parent)[0]
        votes = dict.fromkeys(self.codes, "")
        _, record, state = experiment.drive(
            self.panel, "ranked", 0, [votes], self.parent
        )
        self.assertEqual(self.state, state)
        self.assertEqual(experiment.replay(self.panel, record, self.parent), state)
        for c, row in packet["rows"].items():
            self.assertEqual(
                set(row),
                {
                    "family",
                    "problem",
                    "axes",
                    "metric",
                    "cue",
                    "rules",
                    "observation",
                    "options",
                },
            )
            self.assertIn(self.old["rounds"][1][c], row["options"].values())
            self.assertIn(self.old["rounds"][0][c]["first"], row["options"].values())
        code = next(k for k, row in packet["rows"].items() if len(row["options"]) >= 2)
        options = packet["rows"][code]["options"]
        with self.assertRaises(ValueError):
            agent.pick(packet["rows"][code], "AA", "010")
        win = next(k for k, v in options.items() if v != self.old["rounds"][1][code])
        votes[code] = win + "".join(k for k in options if k != win)
        packet = experiment.drive(self.panel, "ranked", 0, [votes], self.parent)[0]
        self.assertEqual(set(packet["rows"]), {code})
        self.assertEqual(packet["rows"][code][1]["arm"], options[win])
        with self.assertRaises(ValueError):
            experiment.drive(
                self.panel,
                "ranked",
                0,
                [votes, dict.fromkeys(self.codes, "000")],
                self.parent,
            )
        _, changed, new = experiment.drive(
            self.panel, "ranked", 0, [votes, {code: "000"}], self.parent
        )
        self.assertEqual(new["rounds"][0], self.state["rounds"][0])
        self.assertEqual(new["rounds"][3], self.state["rounds"][3])
        self.assertNotEqual(new["rounds"][1], self.state["rounds"][1])
        self.assertEqual(experiment.replay(self.panel, changed, self.parent), new)

    def test_stale_or_incomplete_receipts_fail_closed(self):
        with self.assertRaises(ValueError):
            experiment.drive(self.panel, "rules", 0, [{}])
        with self.assertRaises(ValueError):
            experiment.drive(self.panel, "ranked", 1, [], self.parent)
        with self.assertRaises(ValueError):
            experiment.drive(self.panel, "reflection", 0, self.rounds + [{}])
        for key in ("answers", "packets", "lock", "commitment", "policy"):
            broken = deepcopy(self.parent)
            if key in ("answers", "packets"):
                broken[key].pop()
            else:
                broken[key] = "rules"
            with self.subTest(key=key), self.assertRaises(ValueError):
                experiment.replay(self.panel, broken)


class Study(unittest.TestCase):
    def test_frozen_comparison_and_ranked_fork(self):
        import csv
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from benchmark.heuristics.experience import audit, report

        result = audit.replay()
        self.assertEqual(report.render(result), (audit.HOME / "RESULTS.md").read_text())
        self.assertEqual(
            report.catalog_page(session.load(session.REFERENCE)),
            (audit.HOME / "RULES.md").read_text(),
        )
        for group in ("calibration", "replication"):
            runs = result[group]["runs"]
            self.assertEqual(len(runs), 5)
            for arm in runs.values():
                self.assertEqual(len(arm["outcomes"]), 3)
                self.assertTrue(all(len(draw) == 56 for draw in arm["outcomes"]))
            before, after = runs["reflection"]["summary"], runs["ranked"]["summary"]
            for field in (
                "first_regret",
                "transfer_correct",
                "retry_correct",
                "selection_regret",
                "selection_hit",
            ):
                self.assertEqual(before[field], after[field])
            comparison = result[group]["paired"]["ranked-reflection"]["regret"]
            self.assertAlmostEqual(
                before["regret"] - after["regret"], comparison["saved"]
            )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "five.csv"
            audit.export(result, path)
            with path.open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 840)
            self.assertEqual(
                len({(r["draw"], r["target"], r["policy"]) for r in rows}), 840
            )
            self.assertEqual(sum(bool(r["ranking_action"]) for r in rows), 168)
            with self.assertRaises(FileExistsError):
                audit.export(result, path)
