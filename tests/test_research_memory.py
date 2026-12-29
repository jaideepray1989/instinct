import json
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from core.memory.knowledge import Knowledge
from core.memory.research import ResearchMemory

DATA = Path(__file__).resolve().parents[1] / "examples/research_memory/data"
QUESTION = "What evidence bears on recurrent state and the historical comparison?"


def answer(*keys):
    return {
        "q": {
            "use": list(keys),
            "answer": "Review the evidence." if keys else "Insufficient evidence.",
            "check": "Compare a matched control on two seeds.",
        }
    }


class ResearchMemoryTests(unittest.TestCase):
    def test_two_calls_match_the_existing_reader_protocol(self):
        replies = [{"q": ["gru", "-H001"]}, answer("-H001")]
        original = Mock(side_effect=replies)
        expected = Knowledge.load(DATA).ask(QUESTION, original)
        reader = Mock(side_effect=replies)
        memory = ResearchMemory(DATA, reader)
        self.assertEqual(
            [key for key in dir(memory) if not key.startswith("_")],
            ["recall", "reflect"],
        )
        recalled = memory.recall(QUESTION)
        self.assertEqual(reader.call_count, 1)
        self.assertEqual(recalled.question, QUESTION)
        self.assertEqual(recalled.snapshot, expected["snapshot"])
        self.assertEqual(list(recalled.evidence), ["gru", "-H001"])
        result = memory.reflect(recalled)
        self.assertEqual(result, expected)
        self.assertEqual(reader.call_args_list, original.call_args_list)
        self.assertEqual(list(result["evidence"]), ["-H001"])
        self.assertTrue(result["evidence"]["-H001"]["pairs"])

    def test_reader_and_caller_cannot_edit_recalled_evidence(self):
        def reader(packet):
            if "directory" in packet:
                packet["questions"]["q"] = "different question"
                return {"q": ["gru"]}
            self.assertNotIn("directory", packet)
            packet["cases"]["q"]["evidence"]["gru"]["url"] = "changed"
            return answer("gru")

        memory = ResearchMemory(DATA, reader)
        recalled = memory.recall(QUESTION)
        with self.assertRaises(FrozenInstanceError):
            recalled.question = "different question"
        copy = recalled.evidence
        copy["gru"]["families"].clear()
        self.assertTrue(recalled.evidence["gru"]["families"])
        result = memory.reflect(recalled)
        self.assertEqual(result["question"], QUESTION)
        self.assertEqual(result["evidence"], recalled.evidence)
        result["evidence"]["gru"]["url"] = "changed"
        self.assertEqual(memory.reflect(recalled)["evidence"], recalled.evidence)

    def test_changed_token_or_snapshot_rejected_before_reflection(self):
        reader = Mock(return_value={"q": ["gru", "relative"]})
        memory = ResearchMemory(DATA, reader)
        recalled = memory.recall(QUESTION)
        for invalid in (
            {},
            replace(recalled, question="Another question"),
            replace(recalled, _ids=("relative", "gru")),
            replace(recalled, _records="{}"),
        ):
            with self.assertRaises(ValueError):
                memory.reflect(invalid)
        with TemporaryDirectory() as folder:
            cards = json.loads((DATA / "cards.json").read_text())
            (Path(folder) / "cards.json").write_text(json.dumps(cards))
            (Path(folder) / "comparisons.json").write_text("[]")
            other = ResearchMemory(folder, reader)
            with self.assertRaises(ValueError):
                other.reflect(recalled)
        self.assertEqual(reader.call_count, 1)

    def test_unrecalled_citation_and_invalid_selection(self):
        reader = Mock(side_effect=[{"q": ["gru"]}, answer("relative")])
        memory = ResearchMemory(DATA, reader)
        with self.assertRaises(ValueError):
            memory.reflect(memory.recall(QUESTION))
        for keys in (["missing"], ["H001", "-H001"]):
            with self.assertRaises(ValueError):
                ResearchMemory(DATA, Mock(return_value={"q": keys})).recall(QUESTION)

    def test_abstention(self):
        memory = ResearchMemory(DATA, Mock(side_effect=[{"q": []}, answer()]))
        recalled = memory.recall(QUESTION)
        self.assertEqual(recalled.evidence, {})
        result = memory.reflect(recalled)
        self.assertEqual(result["status"], "abstained")
        self.assertEqual(result["evidence"], {})
