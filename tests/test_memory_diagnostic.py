"""Guard the standalone diagnostic metrics against omissions and inflated scores."""

import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from examples.research_memory import diagnose as d


def example(targets, retrieved, answered, passed):
    return {
        "gold": targets,
        "citations": answered,
        "graded_pass": passed,
        "counts": {
            m: d.match(targets, answered if m == "citations" else retrieved)
            for m in d.METHODS
        },
        "strict_pass": passed and set(targets) == set(retrieved) == set(answered),
    }


class TestDiagnostic(unittest.TestCase):
    def test_extra_and_missing(self):
        rows = [
            example(["a", "b"], ["a", "c"], ["a"], True),
            example(["d"], [], [], False),
            example([], ["a"], [], True),
        ]
        o = d.summarize(rows)
        self.assertEqual(
            (o["recall"]["tp"], o["recall"]["fp"], o["recall"]["fn"]), (1, 2, 2)
        )
        self.assertEqual(o["recall"]["precision"], 1 / 3)
        self.assertEqual(o["recall"]["recall"], 1 / 3)
        self.assertEqual(o["recall"]["macro_recall"], 0.25)
        self.assertEqual(o["citations"]["precision"], 1)
        self.assertEqual(o["false_abstentions"], 1)
        self.assertEqual(o["strict_pass"], 0)

    def test_an_empty_citation_list_cannot_excuse_a_bad_answer(self):
        o = d.summarize([example([], [], [], False), example([], [], [], True)])
        self.assertEqual(o["correct_abstentions"], 1)
        self.assertEqual(o["empty_on_unsupported"], 2)
        self.assertEqual(o["strict_pass"], 1)

    def test_reject_changed_targets(self):
        bank = d._load(d.DIAG / "questions.json")
        kb = d.Knowledge.load(d.HERE / "data")
        d.validate_panel(bank, kb)
        q = next(k for k, v in bank.items() if v["kind"] == "history")
        for values in [[], ["missing"], ["gru"], bank[q]["ids"] * 2]:
            wrong = deepcopy(bank)
            wrong[q]["ids"] = values
            with self.assertRaises(ValueError):
                d.validate_panel(wrong, kb)

    def test_empty_manifest(self):
        with (
            TemporaryDirectory(dir=d.HERE) as temp,
            patch.object(d, "DIAG", Path(temp)),
        ):
            (d.DIAG / "design.sha256").write_text("")
            with self.assertRaises(ValueError):
                d.verify()

    def test_replay_accounts_for_every_question(self):
        rows, results = d.replay()
        self.assertEqual(len(rows), 200)
        self.assertEqual(len({r["id"] for r in rows}), 200)
        for method in d.METHODS:
            r = results["overall"][method]
            self.assertEqual(r["tp"] + r["fn"], 216)
            self.assertEqual(r["tp"] + r["fp"], sum(len(row[method]) for row in rows))
        self.assertEqual(
            sum(r["strict_pass"] for r in rows),
            sum(
                r["graded_pass"]
                and set(r["gold"]) == set(r["recall"]) == set(r["citations"])
                for r in rows
            ),
        )
