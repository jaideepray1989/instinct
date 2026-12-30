"""Compatibility and provenance checks for the optional literature snapshot."""

import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from core.memory.knowledge import Knowledge
from core.memory.research import ResearchMemory
from examples.researchers import grounding

DATA = Path(__file__).resolve().parents[1] / "examples/research_memory/data"
EXTRA = DATA / "literature.json"


class LiteratureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = Knowledge.load(DATA)
        cls.extended = Knowledge.load(DATA, supplement=EXTRA)
        cls.extra = json.loads(EXTRA.read_text())

    def test_frozen_snapshot_and_every_record_are_unchanged(self):
        self.assertEqual(
            self.base.snapshot,
            "8417ff5a656642367b90c0a3ac982fe26b5fddf7e18a3cd34cdffda7a1d465fe",
        )
        self.assertNotEqual(self.base.snapshot, self.extended.snapshot)
        for k in json.loads((DATA / "cards.json").read_text()):
            self.assertEqual(self.base.record(k), self.extended.record(k))
        for i in range(1, 256):
            for k in (f"H{i:03}", f"-H{i:03}"):
                self.assertEqual(self.base.record(k), self.extended.record(k))
        with self.assertRaises(ValueError):
            self.base.record("covisit")

    def test_coverage_and_source_locators(self):
        kinds = Counter()
        scopes = Counter()
        urls = {
            c["url"] for c in json.loads((DATA / "cards.json").read_text()).values()
        }
        for key in self.extra:
            note = self.extended.record(key)
            kinds[note["kind"]] += 1
            scopes.update(note["families"])
            self.assertNotIn(note["url"], urls)
            urls.add(note["url"])
            for field in ("section", "publisher", "title", "idea", "limit", "check"):
                self.assertTrue(note[field].strip())
        self.assertEqual(kinds, {"paper": 58, "blog": 20})
        self.assertEqual(
            scopes, {"dnn": 28, "gr": 29, "sets": 12, "slm": 15, "tabular": 15}
        )
        self.assertEqual(len(urls), 142)

    def test_blog_is_supporting_evidence_only(self):
        response = {
            "use": ["covisit"],
            "answer": "Try a co-visitation baseline.",
            "check": "Hold the item pool fixed.",
        }
        reader = Mock(side_effect=[{"q": ["covisit", "pointer"]}, {"q": response}])
        extended = ResearchMemory(DATA, reader, supplement=EXTRA)
        recalled = extended.recall("How can previous item visits inform the next item?")
        with self.assertRaisesRegex(ValueError, "snapshot"):
            ResearchMemory(DATA, reader).reflect(recalled)
        answer = extended.reflect(recalled)
        self.assertEqual(list(answer["evidence"]), ["covisit"])
        blog = answer["evidence"]["covisit"]
        self.assertEqual(blog["kind"], "blog")
        self.assertEqual(blog["url"], self.extra["covisit"]["url"])
        self.assertIn(
            "[Engineering post · NVIDIA Technical Blog]",
            reader.call_args_list[0].args[0]["directory"],
        )
        self.assertEqual(
            reader.call_args_list[1].args[0]["cases"]["q"]["evidence"]["covisit"][
                "kind"
            ],
            "blog",
        )
        self.assertFalse(
            grounding.branches("gr", (), ["pointer"], {"pointer": blog}, True)
        )
        self.assertTrue(
            grounding.branches("gr", (), ["pointer"], recalled.evidence, True)
        )

    def test_no_overwriting_papers_or_silent_empty_supplements(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "extra.json"
            for body in (
                "[]",
                "{}",
                '{"a": {}, "a": {}}',
                json.dumps({"pointer": self.extra["covisit"]}),
            ):
                path.write_text(body)
                with self.assertRaises(ValueError):
                    Knowledge.load(DATA, supplement=path)

    def test_malformed_links_and_missing_attribution(self):
        for delta in (
            {"kind": "paper"},
            {"kind": "other"},
            {"url": "https://arxiv.org/abs/1506.03134"},
            {"url": "http://example.org/post"},
            {"url": "https://example.org/"},
            {"url": "https://user@example.org/article"},
            {"url": "https://example.org/post?ref=tracking"},
            {"url": "https://example.org/a b"},
            {"url": "https://[invalid/path"},
            {"publisher": ""},
            {"section": "a|b"},
            {"section": None},
        ):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                Knowledge({"test": dict(self.extra["covisit"], **delta)}, [])
