"""The ranked agent can read a joint KB without widening the execution boundary."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from core.memory.expanded import ExpandedKnowledge
from examples.researchers import expanded_ranked as expanded
from examples.researchers import grounding, ranked_blocks

DATA = expanded.DATA
NOTE = "ds-deepset-center"
EXTRA = "choice-residual"


class ExpandedRankedTests(TestCase):
    def test_joint_evidence_and_fixed_paper_anchors(self):
        ids = ["deepsets", NOTE, EXTRA, "-H001"]
        chosen = ids[:2]
        reader = Mock(
            side_effect=[
                {"q": ids},
                {
                    "q": {
                        "use": chosen,
                        "answer": "Center the rows.",
                        "check": "Keep the encoder fixed.",
                    }
                },
            ]
        )
        mem = expanded.memory(reader)
        token = mem.recall("Rank central items in a slate")
        answer = mem.reflect(token)
        self.assertEqual(reader.call_count, 2)
        self.assertEqual(set(token.evidence), set(ids))
        self.assertEqual(set(answer["evidence"]), set(chosen))
        self.assertEqual(token.evidence[NOTE]["kind"], "mechanism")
        self.assertEqual(token.evidence[NOTE]["basis"], "adaptation")
        self.assertEqual(token.evidence["-H001"]["kind"], "validation")
        self.assertEqual(token.snapshot, answer["snapshot"])
        single = expanded.memory(
            Mock(return_value={"q": ["deepsets"]}), library="original"
        ).recall(token.question)
        self.assertEqual(token.evidence["deepsets"], single.evidence["deepsets"])
        self.assertNotEqual(token.snapshot, single.snapshot)
        self.assertTrue(
            grounding.branches("dnn", (16, 8), ["deepsets"], answer["evidence"], True)
        )
        self.assertFalse(
            grounding.branches(
                "dnn",
                (16, 8),
                ["deepsets"],
                {"deepsets": answer["evidence"][NOTE]},
                True,
            )
        )

    def test_scope_abstention_and_single_budget(self):
        for library, key in [("original", EXTRA), ("literature", NOTE)]:
            with self.assertRaises(ValueError):
                expanded.memory(
                    Mock(return_value={"q": [key]}), library=library
                ).recall("x")
        with self.assertRaises(ValueError):
            expanded.memory(
                Mock(return_value={"q": ["deepsets", "dcn", EXTRA, NOTE, "H001"]})
            ).recall("x")
        with self.assertRaises(ValueError):
            expanded.memory(None, library="unknown")
        answer = {
            "q": {
                "use": [],
                "answer": "Insufficient evidence.",
                "check": "Collect independent trials.",
            }
        }
        mem = expanded.memory(Mock(side_effect=[{"q": []}, answer]))
        self.assertEqual(mem.reflect(mem.recall("x"))["status"], "abstained")
        with self.assertRaises(ValueError):
            expanded.memory(None).reflect(
                expanded.memory(
                    Mock(return_value={"q": []}), library="literature"
                ).recall("x")
            )

    def test_no_aliases_or_mutable_mechanisms(self):
        note = json.loads((DATA / "mechanisms.json").read_text())[0]
        with TemporaryDirectory() as folder:
            fn = Path(folder) / "mechanisms.json"
            fn.write_text(json.dumps([dict(note, id="dcn")]))
            with self.assertRaises(ValueError):
                ExpandedKnowledge.load(DATA, mechanisms=fn)
            fn.write_text(json.dumps([note]))
            kb = ExpandedKnowledge.load(DATA, mechanisms=fn)
            request = kb.request({"q": "q"})
            ids = {"q": [note["id"]]}
            packet = kb.review(request, ids)
            packet["cases"]["q"]["evidence"][note["id"]]["operator"] = "altered"
            with self.assertRaises(ValueError):
                kb.resolve(request, ids, packet, {})
            self.assertEqual(kb.record(note["id"])["operator"], note["operator"])
            fn.write_text(json.dumps([dict(note, risk="New limitation")]))
            self.assertNotEqual(
                ExpandedKnowledge.load(DATA, mechanisms=fn).snapshot, kb.snapshot
            )

    def test_template_choices_and_same_operator_family(self):
        menus = {}
        for t in ranked_blocks.BLOCKS:
            if t.split(".")[1] in ("dnn", "gr"):
                default = expanded.implementations(t)
                self.assertEqual(default, ranked_blocks.BLOCKS[t])
                menu = expanded.implementations(t, alternatives=True)
                self.assertEqual({b.card for b in menu}, {default[0].card})
                self.assertEqual(len({b.name for b in menu}), len(menu))
                self.assertEqual(menu[0], default[0])
                menus[t] = len(menu)
        self.assertEqual(len(menus), 14)
        self.assertEqual(sum(v > 1 for v in menus.values()), 10)
        with self.assertRaises(ValueError):
            expanded.implementations("unreviewed")
