"""Validate the paired experiment export and the recorded expanded-library run."""

import sys
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from unittest import TestCase, skipUnless
from unittest.mock import patch

from examples.researchers.results.expanded_ranked import summarize

CAN_REPLAY = sys.version_info[:2] == (3, 12) and all(
    find_spec(m) for m in ("numpy", "scipy", "sklearn", "torch")
)


class ExpandedResultTests(TestCase):
    def test_whole_study(self):
        with redirect_stdout(StringIO()):
            summarize.verify()

    def test_reject_unequal_budget(self):
        original = summarize.rows

        def altered(name):
            rows = original(name)
            return rows[:-1] if name == "experiments" else rows

        with (
            patch.object(summarize, "rows", altered),
            self.assertRaisesRegex(ValueError, "Incomplete budget"),
        ):
            summarize.verify()

    @skipUnless(CAN_REPLAY, "Requires the reference Python 3.12 CPU environment")
    def test_replay_full_library(self):
        from benchmark.autoresearch import study
        from examples.researchers import expanded_demo

        data = expanded_demo.demo()
        opening, _, final = data["decisions"]
        evidence = opening["reflection"]["evidence"]
        self.assertIn("mechanism", {v["kind"] for v in evidence.values()})
        self.assertIn("review", final)
        run = data["run"]
        self.assertEqual(study.check_lock(run).id, run["task"])
        self.assertEqual(len(run["trials"]), 8)
        self.assertEqual(run["lock"]["invalid"], 0)
