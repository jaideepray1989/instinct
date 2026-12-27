"""Exercise the Discovery adapter with synthetic validation prefixes only."""

import hashlib
import unittest
from importlib.util import find_spec
from statistics import mean

from modelgrove import ExperimentMemory

HAS_ML = all(find_spec(name) for name in ("torch", "numpy", "sklearn", "scipy"))
if HAS_ML:
    from benchmark.autoresearch import challenge, engine, experience, study


def session(task_id="discovery.sets.peak-load"):
    task = engine.TASKS[task_id]
    rows = []
    # T3 beats T2. T5 and T6 tie on score, with T6 winning the size tiebreak.
    for i, error in enumerate([0.8, 0.6, 0.4, 0.5, 0.3, 0.3, 0.2, 0.7], 1):
        size = {"parameters": 20 - i, "buffers": 1}
        score = 1 - error if task.metric == "ndcg@10" else error
        fits = [
            dict(size, seed=s, score=score + j * 0.02, cpu_seconds=0.1, loss=[1.0])
            for j, s in enumerate(engine.VALIDATION)
        ]
        validation = dict(size, fits=fits, score=mean(f["score"] for f in fits))
        base = rows[0]["validation"] if rows else validation
        rows.append(
            dict(
                trial=i,
                candidate={"source": f"# attention {i}"}
                if rows
                else {"config": task.baseline},
                hypothesis="Shared pooling with residuals.",
                validation=validation,
                **engine.compare(task, base, validation),
            )
        )
    return {"task": task.id, "protocol": study.fingerprint(task), "trials": rows}


def records(run, through=8):
    return list(experience.records(run, study_name="synthetic", through=through))


@unittest.skipUnless(HAS_ML, "Requires the CPU architecture environment")
class DiscoveryExperience(unittest.TestCase):
    def test_pair_uses_prior_leader_on_matching_seed(self):
        for key, direction in [
            ("discovery.sets.peak-load", "min"),
            ("discovery.dnn.catalog-center", "max"),
        ]:
            with self.subTest(key=key), ExperimentMemory() as memory:
                run = session(key)
                task = engine.TASKS[key]
                memory.ingest(records(run, 4))
                memory.ingest(records(run, 6))
                memory.ingest(records(run))
                self.assertEqual(memory.snapshot(), 7 * len(engine.VALIDATION))
                for t in memory.records():
                    row = run["trials"][t.step - 1]
                    fit = row["validation"]["fits"][engine.VALIDATION.index(t.seed)]
                    self.assertEqual(t.score, fit["score"])
                    self.assertEqual(t.direction, direction)
                    self.assertEqual(t.metrics, {"elements": 21 - t.step})
                    self.assertEqual(t.conditions, {"problem": task.problem})
                    self.assertEqual(t.hypothesis, row["hypothesis"])
                    self.assertEqual(
                        set(t.patterns), {"sharing", "pooling", "residual"}
                    )
                    source = row["candidate"]["source"].encode()
                    self.assertEqual(
                        t.config["source_sha256"], hashlib.sha256(source).hexdigest()
                    )
                    self.assertEqual(t.config["trial"], t.step)
                    if t.step == 2:
                        self.assertIsNone(t.baseline)
                        self.assertNotIn("minimum", t.config)
                        continue
                    leader = memory.get(t.baseline)
                    self.assertEqual(leader.seed, t.seed)
                    self.assertEqual(
                        leader.step, {3: 2, 4: 2, 5: 3, 6: 3, 7: 6, 8: 6}[t.step]
                    )
                    reference = run["trials"][leader.step - 1]["validation"]["score"]
                    self.assertEqual(
                        t.config["minimum"], challenge.margin(t.metric, reference)
                    )

    def test_reads_only_requested_prefix(self):
        run = session()
        expected = records(run, 4)
        run["trials"][4:] = [object()]
        self.assertEqual(records(run, 4), expected)
        del run["trials"][4:]
        self.assertEqual(records(run, 4), expected)
        for invalid in [2, 4.0, 5, 6, 8, 10]:
            with self.subTest(through=invalid), self.assertRaises(ValueError):
                records(run, invalid)

    def test_failure_never_becomes_a_measurement_or_leader(self):
        run = session()
        run["trials"][2] = {
            "trial": 3,
            "hypothesis": "Add attention.",
            "candidate": {"source": "malformed code"},
            "error": "SyntaxError",
        }
        with ExperimentMemory() as memory:
            memory.ingest(records(run))
            failed = list(memory.records(status="failed"))
            self.assertEqual([t.seed for t in failed], list(engine.VALIDATION))
            for t in failed:
                self.assertEqual(t.reason, "SyntaxError")
                self.assertEqual(
                    (t.score, t.metrics, t.cost, t.curves), (None, {}, {}, {})
                )
                self.assertEqual(memory.get(t.baseline).step, 2)
            for t in memory.records():
                if t.step in (5, 6):
                    self.assertEqual(memory.get(t.baseline).step, 4)

    def test_rejects_malformed_history(self):
        for field in ["mean", "seed", "gain", "number", "failure", "incumbent"]:
            run = session()
            row = run["trials"][2]
            if field == "mean":
                row["validation"]["score"] += 1
            elif field == "seed":
                row["validation"]["fits"][1]["seed"] = engine.VALIDATION[0]
            elif field == "gain":
                row["gain"] += 1
            elif field == "number":
                row["trial"] = 5
            elif field == "failure":
                row["error"] = "failed"
            else:
                starter, incumbent = run["trials"][:2]
                incumbent["validation"] = starter["validation"]
                incumbent.update(gain=0, size_saving=0, quality_gain=0)
            with self.subTest(field=field), self.assertRaises(ValueError):
                records(run)


@unittest.skipUnless(HAS_ML, "Requires the CPU architecture environment")
class PlateauReview(unittest.TestCase):
    def test_live_gate_matches_archived_validation_progress(self):
        import json

        from benchmark.autoresearch.discovery_replay import RESULTS
        from benchmark.combined.discovery import review

        with (RESULTS / "sessions.jsonl").open() as stream:
            runs = [json.loads(line)["independent"] for line in stream]
        with ExperimentMemory() as memory:
            cutoff = memory.ingest(row for run in runs for row in records(run, 4))[
                "snapshot"
            ]
            self.assertEqual(cutoff, 300)
            decisions = set()
            for run in runs:
                task = engine.TASKS[run["task"]]
                before = run["trials"][1]
                best = study.best_trial(task, run["trials"][:4])
                expected = best["gain"] - before["gain"] + 1e-12 < challenge.margin(
                    task.metric, before["validation"]["score"]
                )
                # Even a complete stored session cannot expose post-decision edits.
                run["trials"].append(object())
                packet = review(
                    run,
                    through=4,
                    memory=memory,
                    experience_study="synthetic",
                    as_of=cutoff,
                )
                decisions.add(expected)
                self.assertEqual(packet is not None, expected)
                if packet:
                    self.assertEqual(packet["experience"]["snapshot"], cutoff)
                    self.assertTrue(packet["candidates"])
                    for item in packet["experience"]["examples"]:
                        self.assertNotEqual(item["dataset"], task.id)
                        self.assertEqual(len(item["ids"]), 2)
            self.assertEqual(decisions, {True, False})
            stalled = next(
                run for run in runs if run["task"] == "discovery.dnn.compatibility"
            )
            donor = session("discovery.dnn.catalog-center")
            memory.ingest(experience.records(donor, study_name="later", through=6))
            with self.assertRaisesRegex(ValueError, "later Discovery rounds"):
                review(stalled, through=4, memory=memory, experience_study="later")
            self.assertEqual(
                review(
                    stalled,
                    through=4,
                    memory=memory,
                    experience_study="later",
                    as_of=cutoff,
                )["experience"]["examples"],
                [],
            )
            with self.assertRaises(ValueError):
                review(runs[0], through=8)
