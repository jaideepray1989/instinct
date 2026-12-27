"""Exercise blind packets, commitments, factorial inference and the operator archive."""

import json
import tempfile
import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path

HAS_ML = all(find_spec(x) for x in ("numpy", "torch", "sklearn", "scipy"))
if HAS_ML:
    from benchmark.autoresearch import (
        engine,
        judge,
        participant,
        research,
        research_report,
        study,
        validate_research,
    )


@unittest.skipUnless(HAS_ML, "Requires the optional PyTorch environment")
class ResearchDesign(unittest.TestCase):
    def test_public_contracts(self):
        tasks = validate_research.tasks()
        self.assertEqual(len({t.id for t in tasks}), 140)
        self.assertEqual(len({research_report.title(t) for t in tasks}), 140)
        sources = set()
        for t in tasks:
            with self.subTest(task=t.id):
                self.assertTrue(t.policy.private)
                self.assertEqual(t.track, "quality")
                model = participant.starter(t)
                for tag in (
                    "def data(",
                    "def reference(",
                    "def repair(",
                    "def answer(",
                    "import benchmark",
                    "test_seed",
                ):
                    self.assertNotIn(tag, model)
                if t.suite == "diagnosis":
                    owner = engine.OWNERS[t.id]
                    self.assertNotIn(owner.scenario(t), t.title)
                    self.assertIn(owner.answer(t), owner.options(t))
                    self.assertGreaterEqual(len(owner.options(t)), 7)
                    probe = research.diagnostics(t)
                    self.assertTrue(probe["layers"])
                    self.assertTrue(
                        any(m["gradient_norm"] for m in probe["layers"].values())
                    )
                elif t.suite == "discovery":
                    source = engine.OWNERS[t.id].reference(t)
                    self.assertNotEqual(source, model)
                    self.assertNotIn(source, sources)
                    sources.add(source)
                else:
                    self.assertEqual(len(list(t.grid())), 4)
        self.assertEqual(len(sources), 50)

    def test_exported_packet_hides_operator_material(self):
        with tempfile.TemporaryDirectory() as folder:
            for suite in research.SUITES:
                task = next(t for t in validate_research.tasks() if t.suite == suite)
                path = Path(folder) / suite
                participant.export(task, path)
                info = json.loads((path / "task.json").read_text())
                self.assertEqual(
                    {f.name for f in path.iterdir()},
                    {"model.py", "data.npz", "task.json", "TASK.md"},
                )
                self.assertFalse(
                    {
                        "answer",
                        "reference",
                        "rationale",
                        "shift",
                        "repair",
                        "source",
                        "test",
                        "pack",
                    }
                    & info.keys()
                )
                if suite == "discovery":
                    self.assertNotIn("choices", info)
                    self.assertNotIn("baseline", info)
                if suite == "diagnosis":
                    self.assertIn("first_batch", info)
                    self.assertIn("causes", info)
                if suite == "interactions":
                    self.assertEqual(info["effects"], list(research.EFFECTS))

    def test_diagnosis_before_edit_is_distinct_from_repair(self):
        task = engine.TASKS["diagnosis.dnn.probe-244f47"]
        owner = engine.OWNERS[task.id]
        run = study.new_session(task)
        with self.assertRaises(ValueError):
            study.attempt(run, {"config": owner.repair(task)}, "Test a fix")
        self.assertEqual(len(run["trials"]), 1)
        wrong = next(k for k in owner.options(task) if k != owner.answer(task))
        with self.assertRaises(ValueError):
            research.predict(run, wrong, " ")
        research.predict(run, wrong, "Suspect a bottleneck in the output")
        with self.assertRaises(ValueError):
            study.lock(run)
        study.attempt(
            run, {"config": owner.repair(task)}, "Preserve sign with a nonzero slope"
        )
        with self.assertRaises(ValueError):
            research.predict(run, owner.answer(task), "Changed my mind")
        study.lock(run, 2)
        with tempfile.TemporaryDirectory() as folder:
            pack = Path(folder) / "pack"
            judge.provision(pack, [task])
            result = judge.score(run, pack)
        self.assertTrue(result["assessment"]["confirmed"])
        self.assertFalse(result["diagnosis"]["correct"])
        self.assertFalse(result["diagnosis"]["solved"])
        run["prediction"]["choice"] = owner.answer(task)
        with self.assertRaises(ValueError):
            study.check_lock(run)

    def test_validation_noise_cannot_substitute_for_the_correct_repair(self):
        task = next(
            t
            for t in validate_research.tasks()
            if t.suite == "diagnosis" and t.family == "gr"
        )
        owner = engine.OWNERS[task.id]
        wrong = next(
            c for c in task.grid() if c not in (task.baseline, owner.repair(task))
        )
        run = {
            "prediction": {"choice": owner.answer(task)},
            "lock": {"selected": 2},
            "trials": [{}, {"candidate": {"config": wrong}}],
        }
        decision = research.diagnosis_result(
            task, run, {"assessment": {"confirmed": True}}
        )
        self.assertTrue(decision["correct"])
        self.assertFalse(decision["repaired"])
        self.assertFalse(decision["solved"])

    def test_open_implementation_and_reviewer_gate(self):
        task = engine.TASKS["discovery.sets.peak-load"]
        run = study.new_session(task)
        row = study.attempt(run, {"config": {"width": "32"}}, "Try more channels")
        self.assertIn("reviewed", row["error"])
        broken = participant.starter(task).replace(
            "self.project(x).mean(1)", "self.project(x)[:,0]"
        )
        row = study.attempt(run, {"source": broken}, "Use the first row")
        self.assertIn("permutation", row["error"])
        source = engine.OWNERS[task.id].reference(task)
        study.attempt(run, {"source": source}, "Max pooling retains extreme readings")
        study.lock(run, 4)
        self.assertEqual(run["lock"]["invalid"], 2)
        with self.assertRaisesRegex(ValueError, "reviewed"):
            judge.score(run)
        with tempfile.TemporaryDirectory() as folder:
            pack = Path(folder) / "pack"
            judge.provision(pack, [task])
            result = judge.score(run, pack, reviewed=True)
            self.assertEqual(len(result["final"]), 3)

    def test_factorial_is_complete_and_order_independent(self):
        task = engine.TASKS["interactions.slm.byte-bigrams"]
        run = study.new_session(task)
        research.predict(run, "synergy", "Adjacent bytes may disambiguate suffixes")
        self.assertIn(
            "error",
            study.attempt(run, {"source": participant.starter(task)}, "Alter the code"),
        )
        for config in reversed(list(task.grid())[1:]):
            with self.assertRaises(ValueError):
                study.lock(run)
            study.attempt(run, {"config": config}, "Compare the prespecified ablation")
        study.lock(run, 1)
        with tempfile.TemporaryDirectory() as folder:
            pack = Path(folder) / "pack"
            judge.provision(pack, [task])
            result = judge.score(run, pack)
        self.assertEqual(result["baseline"], result["final"])
        info = result["interactions"]
        self.assertEqual(set(info["scores"]), set(research.ARMS))
        self.assertTrue(all(len(s) == 3 for s in info["scores"].values()))
        self.assertEqual(info["scores"]["base"], result["baseline"])
        self.assertNotIn("seed", json.dumps(info))

    def test_contrast_sign_threshold_and_uncertainty(self):
        loss = engine.TASKS["interactions.slm.byte-bigrams"]
        rank = next(t for t in validate_research.tasks() if t.metric == "ndcg@10")
        values = {"base": [0.6] * 3, "A": [0.5] * 3, "B": [0.4] * 3, "AB": [0.25] * 3}
        self.assertAlmostEqual(research.contrast(loss, values)["contrast"], 0.05)
        self.assertEqual(research.contrast(loss, values)["effect"], "synergy")
        self.assertEqual(research.contrast(rank, values)["effect"], "antagonism")
        values["AB"] = [0.3] * 3
        self.assertEqual(research.contrast(loss, values)["effect"], "additive")
        self.assertTrue(research.contrast(loss, values)["supported"])
        values["AB"] = [0.2, 0.3, 0.4]
        self.assertFalse(research.contrast(loss, values)["supported"])

    def test_replaced_workload_preserves_unaffected_locks(self):
        task = engine.TASKS["interactions.dnn.playbook-scale"]
        other = engine.TASKS["interactions.slm.byte-bigrams"]
        rows = [
            (task, {"commitment": "new"}, {"pack": "new1"}, {"pack": "new2"}),
            (other, {"commitment": "same"}, {"pack": "first"}, {"pack": "second"}),
        ]
        receipts = {
            "first_pack": "first",
            "second_pack": "second",
            "locks": study.digest(["old", "same"]),
            "current_locks": study.digest(["new", "same"]),
            "replacements": {
                task.id: {
                    "prior_lock": "old",
                    "first_pack": "new1",
                    "second_pack": "new2",
                }
            },
        }
        research_report.verify_receipts(rows, receipts)
        for index, key, value in (
            (1, "commitment", "old"),
            (2, "pack", "first"),
            (3, "pack", "new1"),
        ):
            bad = deepcopy(rows)
            bad[0][index][key] = value
            with self.assertRaises(ValueError):
                research_report.verify_receipts(bad, receipts)
        receipts["replacements"][task.id]["prior_lock"] = "changed"
        with self.assertRaisesRegex(ValueError, "original research locks"):
            research_report.verify_receipts(rows, receipts)

    def test_reject_tampered_paired_scores(self):
        examples = {}
        for _, t, run, r, _, _ in research_report.verified():
            examples[t.suite] = (t, run, r)
        for t, run, r in examples.values():
            bad = deepcopy(r)
            if t.suite == "interactions":
                bad["interactions"]["scores"]["AB"][0] += 0.1
            elif t.suite == "diagnosis":
                bad["diagnosis"]["correct"] = False
            else:
                bad["assessment"]["confirmed"] = not bad["assessment"]["confirmed"]
            with self.assertRaises(ValueError):
                research_report.verify(t, run, bad)

    def test_fixed_test_sources_remain_within_the_original_partition(self):
        for task in validate_research.tasks():
            if task.suite != "interactions":
                continue
            owner = engine.OWNERS[task.id]
            original, module = owner._DATASETS[owner._BY_SLUG[task.slug].dataset]
            if original.slug in owner._FIXED_PARTITIONS:
                x, y = module.data(original, "test", 1199)
                inputs, labels = engine.draw(task, "test", 1199)
                self.assertEqual(len(labels), len(y) * 9 // 10)
                original_pairs = {
                    (a.numpy().tobytes(), b.item()) for a, b in zip(x, y, strict=True)
                }
                for a, b in zip(inputs, labels, strict=True):
                    self.assertIn((a.numpy().tobytes(), b.item()), original_pairs)
