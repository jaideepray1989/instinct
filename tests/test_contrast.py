"""Synthetic two-paper decisions against the shipped mechanism records."""

from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from core.memory.expanded import ExpandedKnowledge
from examples.researchers import agent, expanded_ranked
from examples.researchers.evidence_blocks import authored, contrast

POOL = "ds-deepset-equiv"
RIVALS = "ds-directed-cdm"
THIRD = "ds-conditional-slope"
SOURCE = "class Correction:\n    pass\n"


def draft(i):
    return {
        "idea": f"Plan {i}",
        "hypothesis": f"Try feature {i}.",
        "source": f"def build(task): return synthetic_{i}()",
    }


class ContrastTests(TestCase):
    @classmethod
    def setUpClass(cls):
        root = expanded_ranked.DATA
        cls.kb = ExpandedKnowledge.load(
            root,
            supplement=root / "literature.json",
            mechanisms=root / "mechanisms.json",
        )

    def setUp(self):
        probe = patch.object(authored, "probe", return_value={})
        self.probe = probe.start()
        self.addCleanup(probe.stop)
        self.task = SimpleNamespace(family="dnn", problem="Rank the items.")
        self.opening = [draft(3), draft(4)]
        self.final = [draft(7), draft(8)]
        self.state = {
            "problem": self.task.problem,
            "task_id": "synthetic.dnn.private",
            "family": self.task.family,
            "metric": "ndcg@10",
            "input": [16, 8],
            "steps": 80,
            "through": 6,
            "leader": dict(draft(5), trial=5, score=0.75),
            "programs": [agent.program_key(draft(i)["source"]) for i in range(2, 7)],
            "observations": [dict(draft(i), trial=i) for i in range(3, 7)],
        }
        self.design = {
            "target": "fixed_lead",
            "change": "Sum directed pair effects instead of using a shared pool.",
            "contrast": "A new rival could hurt just one of two alternatives.",
            "risk": "The pair effects may be noisy.",
            "evidence": "There are 16 alternatives.",
            "record": RIVALS,
            "source": SOURCE,
        }
        self.author = Mock(return_value=self.design)
        self.screen = Mock(
            return_value={
                mode: {
                    "task_fit": True,
                    "plan_fit": True,
                    "mechanism_fit": True,
                    "reason": "Compares each item with its rivals.",
                }
                for mode in ("direct", "residual")
            }
        )

    def memory(self, *ids):
        memory = Mock()
        hit = SimpleNamespace(
            question=contrast.question(self.state, self.opening, self.final),
            snapshot=self.kb.snapshot,
            evidence={key: self.kb.record(key) for key in ids},
        )
        memory.recall.return_value = hit
        memory.reflect.return_value = {
            "question": hit.question,
            "snapshot": hit.snapshot,
            "evidence": deepcopy(hit.evidence),
            "status": "answered",
            "answer": "Compare pair effects with pooled features.",
            "check": "Insert a distractor.",
        }
        return memory

    def consult(self, memory):
        return contrast.consult(self.state, self.opening, self.final, memory)

    def prepare(self, **kwargs):
        return contrast.prepare(
            self.task,
            self.state,
            self.opening,
            self.final,
            author=self.author,
            decide=self.screen,
            approved_sources={authored.digest(SOURCE)},
            **kwargs,
        )

    def test_question_uses_both_pairs_after_four_edits_without_code_or_task_id(self):
        question = contrast.question(self.state, self.opening, self.final)
        for plan in self.opening + self.final:
            self.assertIn(plan["idea"], question)
            self.assertIn(plan["hypothesis"], question)
        self.assertNotIn("synthetic_", question)
        self.assertNotIn(self.state["task_id"], question)
        memory = self.memory(POOL, RIVALS)
        self.state.update(through=4, observations=self.state["observations"][:2])
        with self.assertRaises(ValueError):
            self.consult(memory)
        memory.recall.assert_not_called()

    def test_only_reflected_mechanisms_survive_a_larger_recall(self):
        reader = Mock(
            side_effect=[
                {"q": [THIRD, POOL, RIVALS]},
                {
                    "q": {
                        "use": [POOL, RIVALS],
                        "answer": "Compare pair effects with pooled features.",
                        "check": "Insert a distractor.",
                    }
                },
            ]
        )
        evidence = self.consult(expanded_ranked.memory(reader))
        self.assertEqual(reader.call_count, 2)
        self.assertEqual(set(evidence["pairs"]), {POOL, RIVALS})
        for key in (POOL, RIVALS):
            self.assertEqual(evidence["pairs"][key]["record"], self.kb.record(key))

    def test_both_papers_must_match_the_task_family(self):
        self.state.update(family="gr", input=[12, 20])
        keys = ("gh-local-alignment", "gh-gap-key")
        self.assertEqual(set(self.consult(self.memory(*keys))["pairs"]), set(keys))
        self.assertEqual(self.consult(self.memory(keys[0], RIVALS)), {})

    def test_need_exactly_two_distinct_papers_and_operations(self):
        for ids in (
            (),
            (POOL,),
            (POOL, RIVALS, THIRD),
            (POOL, "ds-deepset-sum"),  # Different operations in the same paper.
            (POOL, "ds-lattice-peak"),  # Blog.
            (RIVALS, "ds-deepset-center"),  # Local adaptation.
            (RIVALS, "deepsets"),  # Paper card, not a mechanism.
        ):
            with self.subTest(ids=ids):
                self.assertEqual(self.consult(self.memory(*ids)), {})

    def test_response_must_match_the_recall_and_trusted_records(self):
        for mismatch in (
            {"snapshot": "stale"},
            {"question": "unrelated"},
            {"status": "abstained"},
            {"answer": ""},
            {"check": " "},
            {"evidence": {k: self.kb.record(k) for k in (POOL, THIRD)}},
        ):
            with self.subTest(field=next(iter(mismatch))):
                memory = self.memory(POOL, RIVALS)
                memory.reflect.return_value.update(mismatch)
                self.assertEqual(self.consult(memory), {})
        for field in ("title", "source", "id", "operator"):
            with self.subTest(tampered=field):
                memory = self.memory(POOL, RIVALS)
                records = memory.recall.return_value.evidence
                records[RIVALS][field] = records[POOL][field]
                memory.reflect.return_value["evidence"] = deepcopy(records)
                self.assertEqual(self.consult(memory), {})

    def test_prepare_consults_once_and_attributes_only_the_chosen_operation(self):
        memory = self.memory(POOL, RIVALS)
        self.screen.return_value["direct"]["mechanism_fit"] = False
        bank, evidence = self.prepare(memory=memory)
        memory.recall.assert_called_once_with(evidence["question"])
        memory.reflect.assert_called_once_with(memory.recall.return_value)
        self.assertEqual(self.author.call_args.args[0]["evidence"], evidence)
        self.assertEqual(self.screen.call_args.args[0]["design"], self.design)
        (candidate,) = bank.candidates.values()
        self.probe.assert_called_once_with(self.task, candidate["source"])
        proof = candidate["grounding"]
        self.assertEqual(proof["snapshot"], self.kb.snapshot)
        self.assertEqual(proof["adaptation"]["mode"], "residual")
        self.assertEqual(proof["adaptation"]["parent"], 5)
        self.assertEqual(
            proof["adaptation"]["operator_digest"], authored.digest(SOURCE)
        )
        record = self.kb.record(RIVALS)
        self.assertEqual(proof["mechanism_record"], record)
        paper = proof["paper"]
        for field in ("url", "title", "locator", "basis"):
            self.assertEqual(paper[field], record[field])
        self.assertEqual(paper["mechanism"], record["operator"])
        self.assertEqual(paper["limit"], record["risk"])
        self.assertEqual(paper["control"], record["control"])

    def test_invalid_or_missing_evidence_never_falls_back_to_independent(self):
        memory = self.memory(POOL, RIVALS)
        memory.reflect.side_effect = TimeoutError()
        for invalid in (memory, self.memory(POOL)):
            bank, evidence = self.prepare(memory=invalid)
            self.assertEqual(evidence, {})
            self.assertFalse(bank.candidates)
        self.author.assert_not_called()
        self.screen.assert_not_called()
        self.probe.assert_not_called()

    def test_design_requires_just_one_retained_id_only_in_memory_arm(self):
        memory = self.memory(POOL, RIVALS)
        independent = self.design.copy()
        independent.pop("record")
        for design in (
            independent,
            dict(self.design, record=THIRD),
            dict(self.design, extra=POOL),
            dict(self.design, source="class ("),
        ):
            with self.subTest(design=design):
                self.author.return_value = design
                bank, _ = self.prepare(memory=memory)
                self.assertFalse(bank.candidates)
        self.author.return_value = self.design
        bank, evidence = self.prepare()
        self.assertIsNone(evidence)
        self.assertFalse(bank.candidates)
        self.screen.assert_not_called()
        self.probe.assert_not_called()

    @patch.object(authored.diversity, "profile", return_value={})
    def test_same_implementation_gets_identical_blind_review(self, profile):
        def review(bank):
            reviewer = Mock(return_value={})
            pair, log = authored.choose(
                self.task, bank, self.state, self.final, decide=reviewer
            )
            self.assertEqual(pair, tuple(self.final))
            self.assertEqual(log["action"], "keep")
            packet = reviewer.call_args.args[0]
            self.assertEqual(len(packet["candidates"]), 3)
            self.assertIn(self.final[1]["source"], packet["candidates"].values())
            return packet

        bank, _ = self.prepare(memory=self.memory(POOL, RIVALS))
        grounded = review(bank)
        self.assertNotIn(RIVALS, str(grounded))
        self.assertIsNone(self.consult(None))
        independent = self.design.copy()
        independent.pop("record")
        self.author.return_value = independent
        bank, evidence = self.prepare()
        self.assertIsNone(evidence)
        for candidate in bank.candidates.values():
            self.assertEqual(candidate["grounding"]["origin"], "independent")
        self.assertEqual(review(bank), grounded)
        self.assertEqual(profile.call_count, 2)

    def test_approval_and_complete_boolean_review_are_both_required(self):
        memory = self.memory(POOL, RIVALS)
        self.author.return_value = dict(self.design, source=SOURCE + "\n")
        bank, _ = self.prepare(memory=memory)
        self.assertFalse(bank.candidates)
        self.author.return_value = self.design
        self.screen.return_value["direct"]["task_fit"] = 1
        bank, _ = self.prepare(memory=memory)
        self.assertFalse(bank.candidates)
        self.probe.assert_not_called()
