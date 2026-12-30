"""Exercise the recorded ranker with real public normalized-load fits."""

import sys
import unittest
from importlib.util import find_spec
from unittest.mock import patch

# The archived label ordering uses Python 3.12's AST representation.
REPLAY = sys.version_info[:2] == (3, 12) and all(
    find_spec(name) for name in ("numpy", "scipy", "sklearn", "torch")
)
if REPLAY:
    from benchmark.autoresearch import study
    from examples.researchers import ranked_demo, reserve


@unittest.skipUnless(REPLAY, "Requires Python 3.12 and CPU benchmark dependencies")
class RankedDemoTests(unittest.TestCase):
    def test_recorded_decisions_fresh_fits(self):
        result = ranked_demo.demo()
        opening, _, final = result["decisions"]
        self.assertEqual(set(opening["probes"]), {"film.direct", "film.residual"})
        self.assertEqual(final["winner"], "film.direct")
        run = result["run"]
        self.assertEqual(study.check_lock(run).id, ranked_demo.TASK)
        self.assertEqual(len(run["trials"]), 8)
        self.assertEqual(run["lock"]["selected"], 8)
        self.assertAlmostEqual(
            run["trials"][-1]["validation"]["score"], 0.03554, places=4
        )

    def test_swapped_programs_keep_independent_backup(self):
        select = reserve.select

        def swap(bank, state, drafts, *, decide, profile):
            def altered(packet):
                pool = packet["candidates"]
                pool["C1"], pool["C3"] = pool["C3"], pool["C1"]
                return decide(packet)

            return select(bank, state, drafts, decide=altered, profile=profile)

        with patch.object(reserve, "select", swap):
            result = ranked_demo.demo()
        final = result["decisions"][-1]
        self.assertEqual(final["action"], "keep")
        self.assertIn("changed review", final["reason"])
        sixth = result["run"]["trials"][-1]
        self.assertEqual(sixth["candidate"]["source"], final["drafts"][1]["source"])
