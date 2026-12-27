"""Exercise complementarity decisions with real benchmark validation records."""

from importlib.util import find_spec
import unittest
from copy import deepcopy

HAS_ML = all(find_spec(k) for k in ("torch", "numpy", "scipy", "sklearn"))
if HAS_ML:
    import json
    from modelgrove import ExperimentMemory
    from benchmark.autoresearch import experience
    from benchmark.autoresearch.discovery_replay import RESULTS
    from benchmark.combined.complementary import discovery, plan
    from benchmark.combined.selective import history


@unittest.skipUnless(HAS_ML, "Requires CPU benchmark dependencies")
class ComplementaryStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (RESULTS / "sessions.jsonl").open() as f:
            cls.runs = [json.loads(s)["independent"] for s in f]
        cls.drafts = ["Gated residual layers", "Shallow convolution"]
        cls.stall = next(r for r in cls.runs if history(r, 4)[1])
        cls.gain = next(r for r in cls.runs if not history(r, 4)[1])

    def test_active_only_after_stall_and_no_future(self):
        with ExperimentMemory() as db:
            db.ingest(
                t
                for run in self.runs
                for t in experience.records(run, study_name="test", through=4)
            )
            kw = dict(
                through=4,
                draft=self.drafts,
                memory=db,
                study="test",
                as_of=db.snapshot(),
            )
            p = discovery(self.stall, **kw)
            self.assertTrue(p["trigger"])
            self.assertFalse(discovery(self.gain, **kw)["sources"])
            self.assertTrue(any(k.startswith("D") for k in p["sources"]))
            self.assertTrue(
                all(
                    v.get("dataset") != self.stall["task"]
                    for v in p["sources"].values()
                )
            )
            # The public archive stops at T4. Simulate two later records,
            # keeping the real task and scoring contract unchanged.
            later = deepcopy(self.stall)
            for i in (5, 6):
                t = deepcopy(later["trials"][1])
                t["trial"] = i
                t["candidate"]["source"] += f"\n# synthetic record {i}\n"
                later["trials"].append(t)
            db.ingest(experience.records(later, study_name="test", through=6))
            with self.assertRaises(ValueError):
                discovery(self.stall, **dict(kw, as_of=db.snapshot()))
            changed = dict(self.stall, trials=self.stall["trials"][:4] + [object()])
            self.assertEqual(p, discovery(changed, **kw))

    def test_excluded_papers_and_track_boundary(self):
        args = dict(
            task="unseen",
            family="gr",
            question="Order matters in sequential recommendation",
            draft=list("abcde"),
        )
        p = plan(**args, track="quality")
        blocked = [x["arxiv"] for x in p["sources"].values()]
        q = plan(**args, track="performance", excluded=blocked, memory=object())
        self.assertTrue(
            all(
                x["kind"] == "paper" and x["arxiv"] not in blocked
                for x in q["sources"].values()
            )
        )
        with self.assertRaises(ValueError):
            plan(**args, track="quality", memory=object())
        with self.assertRaises(ValueError):
            plan(**dict(args, draft=["short"]), track="quality")
