"""Grounding, attribution, transfer and decision boundaries for the agent API."""

import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from modelgrove import ExperimentMemory, Trial, reflect
from modelgrove.graph import load, save

TASK = {"question": "description brand", "dataset": "music", "model": "dnn"}
BASE = Trial(
    "base",
    "run",
    1,
    "music",
    "split",
    "dnn",
    7,
    "starter",
    score=0.1,
    config={"edit": "mixed"},
)


def answer(packet, choice):
    return {
        "packet_id": packet["packet_id"],
        "choice": choice,
        "why": "Check coverage before relying on text.",
        "check": "Compare NDCG on the same users.",
    }


class AgentReview(unittest.TestCase):
    def setUp(self):
        self.db = ExperimentMemory()
        self.addCleanup(self.db.close)

    def test_callback_gets_evidence_and_can_disagree(self):
        self.db.seed("tutorial")

        def choose(packet):
            self.assertNotIn("decision", packet)
            item = next(x for x in packet["candidates"] if x["id"] == "ranking/brand")
            self.assertTrue(item["parents"])
            self.assertTrue(all(c["source"] and c["limit"] for c in item["evidence"]))
            self.assertEqual(item["status"], "review")
            item["status"] = "confirm"  # A callback cannot relabel evidence.
            return answer(packet, item["id"])

        policy = reflect(**TASK, memory=self.db)
        reviewed = reflect(**TASK, memory=self.db, agent=choose)
        self.assertEqual(policy["decision"]["choice"], "ranking/description")
        self.assertEqual(reviewed["decision"]["choice"], "ranking/brand")
        self.assertEqual(reviewed["decision"]["source"], "agent")
        self.assertEqual(reviewed["decision"]["status"], "review")
        self.assertEqual(reviewed["candidates"], policy["candidates"])
        self.assertEqual(reviewed["packet_id"], policy["packet_id"])
        self.assertEqual(self.db.snapshot(), 60)

    def test_readonly_snapshot_and_offline_review(self):
        self.db.add(BASE)
        args = dict(**TASK, memory=self.db, run="run")
        packet = reflect(**args)
        decision = answer(packet, None)
        self.db.add(replace(BASE, id="later", step=2, score=0.2, baseline=BASE.id))
        with self.assertRaisesRegex(ValueError, "Stale"):
            reflect(**args, decision=decision)
        again = reflect(**args, as_of=1, decision=decision)
        self.assertEqual(again["decision"]["status"], "abstain")
        self.assertEqual(again["progress"]["incumbent"], "base")
        self.assertNotIn("later", json.dumps(again))
        with self.assertRaisesRegex(ValueError, "Stale"):
            reflect(**args, as_of=1, context="new task", decision=decision)
        with self.assertRaisesRegex(ValueError, "No such"):
            reflect(**args, as_of=0)

    def test_cannot_supply_untrusted_choices(self):
        packet = reflect(**TASK)
        for bad in (
            answer(packet, "invented"),
            dict(answer(packet, None), why=""),
            dict(answer(packet, None), status="approved"),
            {"choice": None},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                reflect(**TASK, decision=bad)
        with self.assertRaises(ValueError):
            reflect(
                **TASK, agent=lambda p: answer(p, None), decision=answer(packet, None)
            )
        with self.assertRaises(ValueError):
            reflect(**TASK, agent=lambda p: None)

    def test_bad_options_and_no_signal(self):
        for opts in (
            {"as_of": 0},
            {"run": "run"},
            {"k": True},
            {"k": 0},
            {"k": 21},
            {"conditions": []},
            {"direction": "up"},
            {"model": " "},
        ):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                reflect(**{**TASK, **opts})
        result = reflect("xyzzy", dataset="a", model="b")
        self.assertEqual(result["candidates"], [])
        self.assertIsNone(result["decision"]["trial_fields"])

    def test_filters_apply_before_ranking(self):
        self.db.seed("tutorial")
        for opts in (
            {"model": "unknown"},
            {"metric": "loss"},
            {"direction": "min"},
            {"conditions": {"epochs": 42}},
            {"baseline": {"edit": "base"}},
            {"as_of": 0},
        ):
            packet = reflect(**{**TASK, **opts}, memory=self.db)
            self.assertTrue(packet["candidates"])
            self.assertFalse(any(c["prior"] for c in packet["candidates"]))
        args = dict(
            **TASK,
            baseline={"edit": "mixed"},
            conditions={"slates": 128, "candidates": 20},
        )
        response = reflect(**args, memory=self.db)
        self.assertTrue(any(c["prior"] for c in response["candidates"]))
        exposed = replace(BASE, dataset="other", exposure=["music"])
        self.db.ingest(
            [
                exposed,
                replace(
                    exposed,
                    id="private",
                    step=2,
                    baseline=BASE.id,
                    hypothesis="private description brand",
                ),
            ]
        )
        self.assertEqual(
            response["candidates"], reflect(**args, memory=self.db)["candidates"]
        )

    def test_preserve_opposite_results_without_crediting_a_topic(self):
        self.db.seed()
        packet = reflect("popularity", dataset="music", model="dnn", memory=self.db)
        item = next(c for c in packet["candidates"] if c["id"] == "ranking/no_pop")
        self.assertEqual(item["status"], "review")
        self.assertEqual(
            {r["dataset"]: r["outcomes"] for r in item["prior"]},
            {"synthetic-tail": {"improved": 3}, "synthetic-head": {"regressed": 3}},
        )
        self.db.ingest(
            [
                BASE,
                replace(
                    BASE,
                    id="alternate",
                    step=2,
                    baseline=BASE.id,
                    hypothesis="Alternate popularity weight",
                    score=0.15,
                    playbooks=["ranking/no_pop"],
                ),
            ]
        )
        packet = reflect("popularity", dataset="other", model="dnn", memory=self.db)
        item = next(
            c
            for c in packet["candidates"]
            if c["idea"] == "Alternate popularity weight"
        )
        self.assertTrue(item["id"].startswith("contrast/"))
        self.assertEqual(item["playbooks"], ["ranking/no_pop"])
        self.assertEqual(item["status"], "review")

    def test_local_attribution_and_explicit_retest(self):
        self.db.seed("tutorial")
        self.db.add(BASE)
        args = {
            "question": "description",
            "dataset": "music",
            "model": "dnn",
            "memory": self.db,
            "run": "run",
        }
        choice = reflect(**args)["decision"]
        self.assertEqual(choice["status"], "probe")
        self.db.add(
            replace(
                BASE,
                id="try",
                step=2,
                baseline=BASE.id,
                hypothesis="text",
                score=0.09,
                **choice["trial_fields"],
            )
        )
        packet = reflect(**args)
        self.assertEqual(packet["candidates"][0]["status"], "hold")
        self.assertEqual(packet["decision"]["status"], "abstain")
        self.assertEqual(reflect(**TASK, memory=self.db)["candidates"][0]["local"], [])
        decision = answer(packet, choice["choice"])
        with self.assertRaisesRegex(ValueError, "retest"):
            reflect(**args, decision=decision)
        again = reflect(
            **args,
            decision=dict(decision, retest="Center the vectors and mask missing text."),
        )
        self.assertEqual(again["decision"]["status"], "retest")
        self.db.add(
            replace(
                BASE,
                id="next",
                step=3,
                baseline=BASE.id,
                score=0.12,
                **again["decision"]["trial_fields"],
            )
        )
        latest = reflect(**args)
        self.assertEqual(latest["progress"]["incumbent"], "next")
        self.assertEqual(latest["candidates"][0]["status"], "review")
        with self.assertRaises(ValueError):
            reflect(**{**args, "model": "gr"})

    def test_failed_idea_cannot_be_forced(self):
        self.db.add(BASE)
        args = dict(**TASK, memory=self.db, run="run")
        first = reflect(**args)["decision"]
        self.db.add(
            replace(
                BASE,
                id="oom",
                step=2,
                status="failed",
                score=None,
                reason="OOM",
                baseline=BASE.id,
                **first["trial_fields"],
            )
        )
        packet = reflect(**args)
        self.assertEqual(packet["blocked"][0]["id"], first["choice"])
        self.assertNotEqual(packet["decision"]["choice"], first["choice"])
        with self.assertRaisesRegex(ValueError, "eligible"):
            reflect(**args, decision=answer(packet, first["choice"]))

    def test_minimize_and_exact_action(self):
        row = replace(BASE, metric="loss", direction="min")
        self.db.add(row)
        link = ["ranking/description"]
        action = load("ranking")["l2"]["description"]["action"]
        self.db.add(
            replace(
                row,
                id="try",
                step=2,
                hypothesis="other",
                baseline=BASE.id,
                score=0.2,
                playbooks=link,
            )
        )
        args = dict(**TASK, metric="loss", direction="min", memory=self.db, run="run")
        self.assertEqual(reflect(**args)["candidates"][0]["local"], [])
        self.db.add(
            replace(
                row,
                id="win",
                step=3,
                hypothesis=action,
                baseline=BASE.id,
                score=0.08,
                playbooks=link,
            )
        )
        packet = reflect(**args)
        self.assertEqual(packet["decision"]["status"], "confirm")
        item = next(row for row in packet["candidates"] if row["id"] in link)
        self.assertAlmostEqual(item["local"][0]["gain"], 0.02)

    def test_custom_graph_and_experiment_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            graph = Path(tmp) / "custom.json"
            save(graph, load("sequence"))
            self.assertEqual(
                reflect("learning rate", graph=graph, dataset="x", model="y", k=1)[
                    "decision"
                ]["choice"],
                "lr",
            )
            self.db.seed("tutorial")
            path = Path(tmp) / "outcomes.json"
            self.db.graph(path)
            with self.assertRaisesRegex(ValueError, "ledger"):
                reflect(**TASK, graph=path)

    def test_cli_two_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "memory.db"
            with ExperimentMemory(ledger) as db:
                db.seed("tutorial")
            cmd = [
                sys.executable,
                "-m",
                "modelgrove",
                "reflect",
                "all",
                TASK["question"],
                "--dataset",
                "music",
                "--model",
                "dnn",
                "--memory",
                str(ledger),
                "--baseline",
                '{"edit":"mixed"}',
                "--as-of",
                "60",
            ]
            packet = json.loads(subprocess.check_output(cmd))

            def submit(obj):
                return subprocess.run(
                    cmd + ["--decision", "-"],
                    input=json.dumps(obj),
                    check=False,
                    text=True,
                    capture_output=True,
                )

            result = submit(answer(packet, "ranking/brand"))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                json.loads(result.stdout)["decision"]["source"], "submitted"
            )
            self.assertEqual(submit(None).returncode, 2)
            self.assertEqual(submit(answer(packet, "nonexistent")).returncode, 2)


class TutorialReview(unittest.TestCase):
    def test_fresh_run_matches_replayed_packet(self):
        with ExperimentMemory() as db, ExperimentMemory() as replica:
            db.seed()
            replica.ingest(db.records())
            options = {
                "dataset": "synthetic-head",
                "model": "dnn",
                "graph": "ranking",
                "k": 3,
                "baseline": {"edit": "mixed"},
                "conditions": {"slates": 128, "candidates": 20},
            }
            first = reflect("description brand", memory=db, **options)
            self.assertEqual(
                first, reflect("description brand", memory=replica, **options)
            )
            self.assertEqual(first["decision"]["choice"], "ranking/description")
            for item in first["candidates"]:
                for evidence in item["prior"]:
                    self.assertEqual(evidence["dataset"], "synthetic-tail")
                    self.assertEqual(evidence["seeds"], 3)
                    self.assertEqual(
                        evidence["source"]["path"], "modelgrove/tutorial.py"
                    )
