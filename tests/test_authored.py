"""Synthetic authoring and admission tests. No proposed source is executed."""

from copy import deepcopy
from textwrap import indent
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from core.memory.expanded import ExpandedKnowledge
from examples.researchers import agent, expanded_ranked
from examples.researchers.evidence_blocks import authored

CARD = "deepsets"
RECORD = "ds-deepset-center"
SOURCE = "class Correction:\n    pass\n"


def draft(i):
    return {
        "idea": f"Plan {i}",
        "hypothesis": f"Try feature {i}.",
        "source": f"def build(task): return synthetic_{i}()",
    }


class Memory:
    def __init__(self, records):
        self.records = deepcopy(records)
        self.calls = []
        self.override = {}

    def recall(self, question):
        self.calls.append("recall")
        self.hit = SimpleNamespace(
            question=question, snapshot="opening", evidence=self.records
        )
        return self.hit

    def reflect(self, hit):
        self.calls.append("reflect")
        if hit is not self.hit:
            raise AssertionError("Expected the original recall")
        return {
            "question": hit.question,
            "snapshot": hit.snapshot,
            "evidence": hit.evidence,
            "status": "answered",
            "answer": "Compare with the slate.",
            "check": "Remove the slate summary.",
            **self.override,
        }


class AuthoredTests(TestCase):
    @classmethod
    def setUpClass(cls):
        root = expanded_ranked.DATA
        kb = ExpandedKnowledge.load(
            root,
            supplement=root / "literature.json",
            mechanisms=root / "mechanisms.json",
        )
        cls.records = {key: kb.record(key) for key in (CARD, RECORD)}

    def setUp(self):
        probe = patch.object(authored, "probe", return_value={})
        profile = patch.object(authored.diversity, "profile", return_value={})
        self.probe = probe.start()
        self.addCleanup(probe.stop)
        self.profile = profile.start()
        self.addCleanup(profile.stop)
        self.task = SimpleNamespace(family="dnn", problem="Rank the items.")
        self.opening = [draft(3), draft(4)]
        self.final = [draft(7), draft(8)]
        self.state = {
            "problem": self.task.problem,
            "family": self.task.family,
            "metric": "ndcg@10",
            "input": [16, 8],
            "steps": 80,
            "through": 6,
            "leader": dict(draft(5), trial=5, score=0.75),
            "programs": [agent.program_key(draft(i)["source"]) for i in range(2, 7)],
            "observations": [{"trial": i} for i in range(3, 7)],
        }
        self.start = dict(
            self.state,
            through=2,
            leader=dict(draft(2), trial=2, score=0.5),
            observations=[],
            programs=self.state["programs"][:1],
        )
        self.memory = Memory(self.records)
        self.design = {
            "target": "fixed_lead",
            "change": "Compare each item to a pooled vector.",
            "contrast": "Different slates can reverse the same pair.",
            "risk": "An outlier could dominate the pool.",
            "evidence": "There are 16 alternatives.",
            "record": RECORD,
            "source": SOURCE,
        }
        self.author = Mock(return_value=self.design)
        self.screen = Mock(
            return_value={
                mode: {
                    "task_fit": True,
                    "plan_fit": True,
                    "mechanism_fit": True,
                    "reason": "Fits the slate.",
                }
                for mode in ("direct", "residual")
            }
        )

    def consult(self):
        return authored.consult(self.start, self.opening, self.memory)

    def prepare(self, evidence):
        return authored.prepare(
            self.task,
            self.state,
            self.opening,
            self.final,
            evidence,
            author=self.author,
            decide=self.screen,
            approved_sources={authored.digest(SOURCE)},
        )

    def test_recall_then_reflect_both_plans_at_opening_only(self):
        evidence = self.consult()
        self.assertEqual(self.memory.calls, ["recall", "reflect"])
        for plan in self.opening:
            self.assertIn(plan["hypothesis"], evidence["question"])
            self.assertNotIn(plan["source"], evidence["question"])
        self.assertEqual(set(evidence["pairs"]), {RECORD})
        with self.assertRaises(ValueError):
            authored.consult(self.state, self.opening, self.memory)
        self.assertEqual(len(self.memory.calls), 2)

    def test_both_pinned_records_must_survive_the_same_reflection(self):
        for key in self.records:
            with self.subTest(tampered=key):
                self.memory = Memory(self.records)
                self.memory.records[key]["title"] = "Modified"
                self.assertEqual(self.consult(), {})
            with self.subTest(omitted=key):
                self.memory = Memory(self.records)
                self.memory.override["evidence"] = {key: self.records[key]}
                self.assertEqual(self.consult(), {})
        for bad in ({"question": "another task"}, {"snapshot": "stale"}):
            self.memory.override = bad
            self.assertEqual(self.consult(), {})

    def test_cannot_swap_evidence_or_rebind_to_another_opening(self):
        for key in ("paper", "record", "reference"):
            with self.subTest(key=key):
                evidence = self.consult()
                pair = evidence["pairs"][RECORD]
                if key == "reference":
                    pair[key] += "\n# changed"
                else:
                    pair[key]["title"] = "Modified"
                self.assertFalse(self.prepare(evidence).candidates)
        evidence = self.consult()
        self.opening[0]["hypothesis"] = "Different plan with identical code"
        self.assertFalse(self.prepare(evidence).candidates)
        self.assertFalse(self.prepare({}).candidates)
        self.author.assert_not_called()
        self.probe.assert_not_called()

    def test_stale_program_history_is_rejected_before_authoring(self):
        for index in (1, 2, 3):  # Both opening plans and the current leader.
            with self.subTest(index=index):
                state = deepcopy(self.state)
                state["programs"][index] = "stale"
                with self.assertRaises(ValueError):
                    authored.request(state, self.opening, self.final, None)

    def test_wrong_target_unsupported_or_repeated_operator_stops_before_screen(self):
        evidence = self.consult()
        reference = evidence["pairs"][RECORD]["reference"]
        for edit in (
            {"target": "leader"},
            {"record": "unretained"},
            {"source": "class ("},
            {"evidence": "No observation."},
            {"source": reference + "\n# same"},
        ):
            with self.subTest(field=next(iter(edit))):
                self.author.return_value = self.design | edit
                self.assertFalse(self.prepare(evidence).candidates)
        self.screen.assert_not_called()
        self.probe.assert_not_called()

    def test_semantically_identical_but_unapproved_source_never_reaches_probe(self):
        self.design["source"] += "\n"
        self.assertEqual(
            agent.program_key(SOURCE), agent.program_key(self.design["source"])
        )
        bank = self.prepare(self.consult())
        self.screen.assert_called_once()
        self.probe.assert_not_called()
        review = Mock()
        pair, log = authored.choose(
            self.task, bank, self.state, self.final, decide=review
        )
        self.assertEqual(pair, tuple(self.final))
        self.assertEqual(log["action"], "keep")
        review.assert_not_called()
        self.profile.assert_not_called()

    def test_screen_requires_boolean_votes_and_gates_each_attachment(self):
        evidence = self.consult()
        self.screen.return_value["direct"]["plan_fit"] = 1
        self.assertFalse(self.prepare(evidence).candidates)
        self.probe.assert_not_called()
        self.screen.return_value["direct"]["plan_fit"] = False
        bank = self.prepare(evidence)
        self.assertEqual(set(bank.candidates), {CARD + ".residual"})
        candidate = bank.candidates[CARD + ".residual"]
        self.probe.assert_called_once_with(self.task, candidate["source"])
        proof = candidate["grounding"]
        self.assertEqual(proof["paper"]["card"], CARD)
        self.assertEqual(proof["snapshot"], "opening")
        self.assertEqual(proof["mechanism_record"], self.records[RECORD])
        adaptation = proof["adaptation"]
        self.assertEqual(adaptation["parent"], 5)
        self.assertEqual(adaptation["operator_digest"], authored.digest(SOURCE))
        self.assertEqual(
            adaptation["program_key"], agent.program_key(candidate["source"])
        )

    def test_same_implementation_gets_identical_blind_review_with_or_without_memory(
        self,
    ):
        def rank(evidence):
            bank = self.prepare(evidence)
            review = Mock(return_value={})
            pair, log = authored.choose(
                self.task, bank, self.state, self.final, decide=review
            )
            self.assertEqual(pair, tuple(self.final))
            self.assertEqual(log["action"], "keep")
            packet = review.call_args.args[0]
            self.assertEqual(len(packet["candidates"]), 3)
            self.assertIn(self.final[1]["source"], packet["candidates"].values())
            return packet

        grounded = rank(self.consult())
        self.design.pop("record")
        independent = rank(authored.consult(self.start, self.opening, None))
        self.assertEqual(grounded, independent)
        self.assertNotIn(RECORD, str(grounded))
        self.assertEqual(self.probe.call_count, 4)

    def test_mutating_callbacks_cannot_change_inputs_or_approved_source(self):
        evidence = self.consult()
        original = deepcopy((self.state, self.opening, self.final, evidence))

        def mutate(packet):
            packet["opening"]["fixed_lead"].clear()
            packet["final"]["replaceable_backup"].clear()
            packet["state"].clear()
            packet["evidence"]["pairs"].clear()
            if packet["stage"] == "author":
                return self.design
            packet["options"]["direct"] = "unapproved"
            packet["design"]["source"] = "unapproved"
            return self.screen.return_value

        self.author.side_effect = self.screen.side_effect = mutate
        bank = self.prepare(evidence)
        self.assertEqual((self.state, self.opening, self.final, evidence), original)
        self.assertEqual(bank.trace["design"]["source"], SOURCE)
        self.assertEqual(len(bank.candidates), 2)
        for call in self.probe.call_args_list:
            self.assertIn(indent(SOURCE, "    "), call.args[1])

    def test_selected_candidate_replaces_only_backup_with_an_isolated_proof(self):
        bank = self.prepare(self.consult())
        direct = bank.candidates[CARD + ".direct"]

        def prefer_direct(packet):
            pool = packet["candidates"]
            return {
                "order": sorted(pool, key=lambda key: pool[key] != direct["source"]),
                "clear": True,
                "reasons": {key: "Prefer a standalone change." for key in pool},
            }

        (lead, selected), log = authored.choose(
            self.task, bank, self.state, self.final, decide=prefer_direct
        )
        self.assertEqual(log["action"], "replace")
        self.assertEqual(lead, self.final[0])
        self.assertEqual(selected["source"], direct["source"])
        self.assertEqual(selected["grounding"], direct["grounding"])
        self.assertIn(self.records[CARD]["url"], selected["hypothesis"])
        selected["grounding"]["mechanism_record"].clear()
        self.assertEqual(log["grounding"]["mechanism_record"], self.records[RECORD])
        self.assertEqual(direct["grounding"]["mechanism_record"], self.records[RECORD])
