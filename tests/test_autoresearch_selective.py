"""Check memory gates before the proposed outcome can be observed."""

import unittest
from importlib.util import find_spec

from modelgrove import ExperimentMemory, Trial
from modelgrove.memory.selective import (
    cautions,
    gate,
    lessons,
    plan_route,
    retrieve,
    screen,
)

HAS_ML = all(find_spec(name) for name in ("torch", "numpy", "sklearn", "scipy"))
if HAS_ML:
    from benchmark.autoresearch import challenge, engine
    from benchmark.combined import selective


def proposal(tag):
    return {"hypothesis": "Try " + tag, "patterns": [tag]}


def donor(k, tag, outcome):
    return dict(proposal(tag), ids=[k + "/1", k + "/2"], dataset=k, outcome=outcome)


class PolicyGates(unittest.TestCase):
    def test_routing_and_recovery(self):
        for policy, expected in [
            ("plain", ["plain"] * 4),
            ("plateau", ["plain", "plain", "plateau", "plateau"]),
            ("selective", ["plain", "plain", "diagnose", "diagnose"]),
            ("full", ["plain", "plain", "diagnose", "explore"]),
        ]:
            self.assertEqual(
                [plan_route([False] * i, policy=policy) for i in range(4)], expected
            )
            self.assertEqual(plan_route([False] * 4 + [True], policy=policy), "plain")
        self.assertEqual(plan_route([], policy="full", warnings=[["risk"]]), "screen")
        self.assertEqual(plan_route([], policy="full", warnings=[[], []]), "plain")
        with self.assertRaises(ValueError):
            plan_route([0], policy="full")
        for n in [2.0, True, -1]:
            with self.assertRaises(ValueError):
                gate(n, policy="full", suite="discovery")

    def test_require_separate_negative_tasks(self):
        bad = donor("a", "attention", "regression")
        good = donor("b", "attention", "win")
        other = donor("c", "attention", "regression")
        draft = proposal("attention")
        self.assertFalse(cautions(draft, [bad] * 4))
        self.assertFalse(cautions(draft, [bad, good]))
        self.assertFalse(
            cautions(draft, [bad, other, good, donor("d", "attention", "win")])
        )
        self.assertEqual(cautions(draft, [bad, other, good])[0]["adverse"], ["a", "c"])
        self.assertFalse(cautions(proposal("projection"), [bad, other]))

    def test_diagnosis_and_novelty(self):
        bad = donor("a", "pooling", "regression")
        good = donor("b", "pooling", "win")
        fresh = donor("c", "projection", "win")
        peers = [bad, good, fresh]
        ctx = [proposal("pooling")]
        self.assertEqual(retrieve("screen", ctx, peers, "projection"), [])
        self.assertEqual(retrieve("diagnose", ctx, peers, "projection"), [bad, good])
        self.assertEqual(retrieve("explore", ctx, peers, "pooling"), [fresh])
        self.assertEqual(retrieve("explore", ctx, peers[:2], "pooling"), [])

    def test_prevent_matches_only_failed_trials(self):
        draft = proposal("pooling")
        rows = [
            dict(draft, id=i, outcome=outcome)
            for i, outcome in enumerate(("mixed", "win", "regression", "incomplete"))
        ]
        self.assertEqual(screen(draft, rows), [2, 3])
        self.assertEqual(screen(proposal("gating"), rows), [])
        a = {"hypothesis": "weighted block alignment", "patterns": []}
        b = dict(a, id=4, outcome="regression", hypothesis="weighted block extraction")
        self.assertEqual(screen(a, [b]), [4])

    def test_excludes_future_foreign_and_exposed_donors(self):
        def records(name, exposed=False):
            for seed in [9, 11]:
                run = f"{name}/{seed}"
                opts = {
                    "run": run,
                    "dataset": name,
                    "model": "vision",
                    "split_id": "v",
                    "seed": seed,
                    "study": "test",
                    "exposure": ["target"] if exposed else [],
                }
                yield Trial(
                    **opts, id=run + "/1", step=1, hypothesis="leader", score=0.4
                )
                yield Trial(
                    **opts,
                    id=run + "/2",
                    step=2,
                    hypothesis="gating",
                    patterns=["gating"],
                    baseline=run + "/1",
                    score=0.5,
                )

        with ExperimentMemory() as db:
            db.ingest(records("target"))
            db.ingest(records("foreign", True))
            boundary = db.ingest(records("donor"))["snapshot"]
            db.ingest(records("future"))
            rows = lessons(
                db, dataset="target", model="vision", study="test", as_of=boundary
            )
            self.assertEqual([r["dataset"] for r in rows], ["donor"])
            self.assertEqual(
                lessons(
                    db, dataset="target", model="slm", study="test", as_of=boundary
                ),
                [],
            )


@unittest.skipUnless(HAS_ML, "Requires CPU benchmark dependencies")
class DiscoveryRouting(unittest.TestCase):
    def setUp(self):
        self.task = engine.TASKS["discovery.dnn.compatibility"]
        self.run = challenge.start(self.task)

    def test_boundaries_retest_and_exhaustion(self):
        for n in range(3, 7):
            self.run["trials"].append(
                {
                    "trial": n,
                    "hypothesis": "Add pooling",
                    "candidate": {"source": f"variant {n}"},
                    "error": "failure",
                }
            )
        self.run["trials"].append(object())
        for n, mode in [(2, "screen"), (4, "diagnose"), (6, "explore")]:
            info = selective.discovery(self.run, through=n, policy="full")
            self.assertEqual(info["mode"], mode)
            self.assertEqual(len(info["history"]), n - 2)
            self.assertEqual(bool(info["combined"]), n > 2)
        self.assertEqual(
            selective.discovery(self.run, through=6, policy="selective")["mode"],
            "diagnose",
        )
        with self.assertRaises(ValueError):
            selective.discovery(self.run, through=8, policy="full")
        pair = ["Pool attention weights", "Test gated projection"]
        with self.assertRaises(ValueError):
            selective.submit_pair(info, pair)
        trace = selective.submit_pair(
            info, pair, retest="Replace absolute pooling with masked token pooling"
        )
        self.assertEqual(trace["warnings"], [[3, 4, 5, 6], []])

    def test_progress_clears_both_stalls(self):
        from copy import deepcopy

        for n in range(3, 7):
            row = deepcopy(self.run["trials"][1])
            row.update(
                trial=n,
                hypothesis="New attention head",
                candidate={"source": f"trial {n}"},
            )
            if n == 6:
                val = row["validation"]
                val["score"] = 1.0
                for fit in val["fits"]:
                    fit["score"] = 1.0
                row.update(
                    engine.compare(self.task, self.run["trials"][0]["validation"], val)
                )
            self.run["trials"].append(row)
        p = selective.discovery(self.run, through=6, policy="full")
        self.assertEqual((p["mode"], p["stalls"], p["combined"]), ("screen", 0, None))

    def test_enforce_one_shot_pivot(self):
        draft = [f"Pool features {i}" for i in range(5)]
        choice = {"route": "explore", "draft": draft}
        for order, addition in [
            ("11345", None),
            ("12345", None),
            ("1N234", draft[4]),
            ("1N234", None),
        ]:
            with self.assertRaises(ValueError):
                selective.finalize_plan(
                    choice, order, reason="Change mechanism", alternative=addition
                )
        new = "Learn a token-dependent gate."
        self.assertEqual(
            selective.finalize_plan(
                choice, "N1234", reason="Try a gate", alternative=new
            ),
            [new, *draft[:4]],
        )
        with self.assertRaises(ValueError):
            selective.finalize_plan(dict(choice, route="plain"), "21345")
        self.assertEqual(
            selective.finalize_plan(dict(choice, route="plain"), "12345"), draft
        )

    def test_plan_review_preserves_input(self):
        drafts = {
            "plain": [f"Add attention {i}" for i in range(5)],
            "plateau": [f"Add pooling {i}" for i in range(5)],
        }
        peers = [
            donor("a", "attention", "regression"),
            donor("b", "attention", "regression"),
            donor("c", "gating", "win"),
        ]
        for count, route in [(0, "screen"), (2, "diagnose"), (3, "explore")]:
            p = selective.plan_review(
                drafts,
                outcomes=[False] * count,
                policy="full",
                question="weights",
                peers=peers,
            )
            self.assertEqual(p["route"], route)
            self.assertEqual(p["draft"], drafts["plain" if count == 0 else "plateau"])
