"""Pair selection can be tested without importing PyTorch or executing proposals."""

import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from core.memory.knowledge import Knowledge
from examples.researchers import corrections, grounding, selection, specialists
from examples.researchers.agent import GROUNDED_OPEN, compose, program_key, propose_pair

DATA = Path(__file__).resolve().parents[1] / "examples/research_memory/data"


def on_topic(packet):
    """Script a positive relevance verdict independently of the ranking ballot."""
    return {
        mode: {
            "task_fit": True,
            "plan_fit": True,
            "mechanism_fit": True,
            "reason": "The interaction models dependencies between the target plan's inputs.",
        }
        for mode in packet["candidates"]
    }


class ProgramKeyTests(unittest.TestCase):
    def test_python_312_key_and_ast_equivalence(self):
        # Existing reviews and archived rank order depend on this 3.12 key.
        original = "def build(task):\n    return task\n"
        formatted = "def build(task): return task  # same program"
        changed = "def build(task): return None"
        self.assertEqual(
            program_key(original),
            "52d9f9e5bc4263a6772febdf058cbdd669dbaaaf13945404a54fd9ef86d71109",
        )
        self.assertEqual(program_key(original), program_key(formatted))
        self.assertNotEqual(program_key(original), program_key(changed))


class ProposalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = Knowledge.load(DATA)

    def setUp(self):
        self.parent = "def build(task): return Parent()"
        self.drafts = [
            {
                "idea": name,
                "hypothesis": "Test " + name,
                "source": f"def build(task): return {name}()",
            }
            for name in ("Lead", "Backup")
        ]
        self.paper = self.kb.record("dcn")
        self.reflection = {
            "status": "answered",
            "snapshot": self.kb.snapshot,
            "evidence": {"dcn": self.paper},
        }
        self.memory = Mock(spec_set=["recall", "reflect"])

        def recall(question):
            self.memory.recall.return_value = SimpleNamespace(
                question=question,
                snapshot=self.kb.snapshot,
                evidence=deepcopy(self.reflection["evidence"]),
            )
            return self.memory.recall.return_value

        self.memory.recall.side_effect = recall
        self.memory.reflect.side_effect = lambda token: {
            "question": token.question,
            **self.reflection,
        }
        self.plan = {
            "card": "dcn",
            "anchor": 2,
            "target": "fixed_lead",
            "intent": "complement",
            "change": "Model interactions between the query and each item.",
            "gap": "Missing crosses",
            "prediction": "Improve NDCG",
            "failure": "NDCG falls",
        }
        self.vote = {
            "choice": "replace",
            "reason": "Adds crosses absent from both drafts",
        }
        self.state = {
            "family": "dnn",
            "input": [16, 8],
            "metric": "ndcg@10",
            "problem": "Rank items",
            "leader": {"trial": 2, "source": self.parent, "score": 0.8},
            "minimum_gain": 0.005,
            "programs": [program_key(self.parent)],
            "through": 2,
            "observations": [],
            "stalls": 0,
            "tried": [],
        }
        self.check = Mock(return_value={"parameters": 128})

    def burst_answers(self):
        plan = dict(
            self.plan,
            leader_edge="Model query-dependent interactions absent from the leader.",
            transfer_risk="The interaction could be specific to one slate.",
            displaced_value="The backup changes width but retains the lead's inputs.",
        )
        vote = dict(self.vote)
        for key, reason in (
            ("leader", "Neither the leader nor the fixed lead crosses features."),
            ("transfer", "The same query coordinates appear across slates."),
            ("opportunity", "The backup largely repeats the fixed lead."),
        ):
            vote[key] = {"pass": True, "reason": reason}
        return [plan, vote]

    def propose(self, policy="6", *, decide=None, specialize=False, tournament=False):
        self.memory.reset_mock()
        self.check.reset_mock()
        answers = self.burst_answers() if policy == "5" else [self.plan, self.vote]
        self.decide = decide or Mock(side_effect=answers)
        self.filter = Mock(side_effect=on_topic)
        stages = []

        def dispatch(packet):
            stage = packet["stage"]
            if stage == "filter":
                self.assertEqual(stages, ["adapt"])
                self.check.assert_not_called()
                stages.append(stage)
                return self.filter(packet)
            if stage == "review":
                self.assertEqual(stages, ["adapt", "filter"])
                self.check.assert_called()
            else:
                self.assertEqual(stage, "adapt")
                self.assertEqual(stages, [])
            stages.append(stage)
            return self.decide(packet)

        before = deepcopy((self.state, self.drafts, self.reflection))
        pair, trace = propose_pair(
            self.state,
            self.drafts,
            policy=policy,
            memory=self.memory,
            decide=dispatch,
            check=self.check,
            specialize=specialize,
            tournament=tournament,
        )
        self.assertEqual((self.state, self.drafts, self.reflection), before)
        self.assertEqual(self.filter.call_count, int(self.check.called))
        self.assertEqual(len(pair), 2)
        self.assertEqual(pair[0], self.drafts[0])
        if trace["action"] == "keep":
            self.assertEqual(pair[1], self.drafts[1])
        return pair[1], trace

    def history(self, through, stalls):
        self.state.update(
            through=through,
            stalls=stalls,
            observations=[
                {
                    "trial": t,
                    "idea": f"probe-{t}",
                    "compared_with": 2,
                    "gains": [-0.01, -0.02],
                    "outcome": "regression",
                }
                for t in range(3, through + 1)
            ],
        )
        self.plan["anchor"] = through

    def test_policy_and_phase(self):
        for n, stalls, active in [(2, 0, "46"), (4, 0, ""), (4, 1, "56"), (6, 2, "56")]:
            self.history(n, stalls)
            for policy in "1456":
                with self.subTest(n=n, stalls=stalls, policy=policy):
                    _, trace = self.propose(policy)
                    enabled = policy in active
                    self.assertEqual(trace["action"], "replace" if enabled else "keep")
                    self.assertEqual(self.memory.recall.call_count, int(enabled))
                    self.assertEqual(self.memory.reflect.call_count, int(enabled))
                    self.assertEqual(self.decide.call_count, 2 * enabled)
                    self.assertEqual(self.filter.call_count, int(enabled))
                    self.assertEqual(self.check.call_count, int(enabled))
        self.memory.reflect.assert_called_once_with(self.memory.recall.return_value)
        question = self.memory.recall.call_args.args[0]
        self.assertIn("probe-6", question)
        self.assertNotIn("probe-4", question)

    def test_grounded_open_reserves_only_the_second_edit(self):
        for mode in ("direct", "residual"):
            with self.subTest(mode=mode):
                design = dict(self.plan, block="outer", head="linear", mode=mode)
                author = Mock(side_effect=[design])
                proposal, trace = self.propose(
                    GROUNDED_OPEN, decide=author, specialize=True, tournament=True
                )
                self.memory.recall.assert_called_once()
                self.memory.reflect.assert_called_once_with(
                    self.memory.recall.return_value
                )
                author.assert_called_once()
                packet = author.call_args.args[0]
                self.assertEqual(packet["stage"], "adapt")
                self.assertEqual(
                    set(self.filter.call_args.args[0]["candidates"]), {mode}
                )
                self.assertNotIn("gap_order", packet["branches"]["dcn"])
                self.assertAlmostEqual(packet["comparison"]["target_score"], 0.805)
                self.assertEqual(trace["action"], "replace")
                self.assertNotIn("review", trace)
                proof = trace["grounding"][mode]
                self.assertEqual(proof["anchor"], 2)
                self.assertEqual(proof["paper"]["url"], self.paper["url"])
                self.assertEqual(
                    proof["adaptation"]["program_key"], program_key(proposal["source"])
                )
                self.assertEqual(self.parent in proposal["source"], mode == "residual")
                self.check.assert_called_once_with(proposal["source"])
        for n, stalls in [(4, 0), (4, 1), (6, 0), (6, 2)]:
            self.history(n, stalls)
            self.assertEqual(self.propose(GROUNDED_OPEN)[1]["action"], "keep")
            self.decide.assert_not_called()
            self.memory.recall.assert_not_called()
            self.memory.reflect.assert_not_called()
            self.check.assert_not_called()

    def test_grounded_open_requires_a_verified_distinct_design(self):
        plan = dict(self.plan, block="outer", head="linear", mode="direct")
        for invalid in (
            {},
            dict(plan, anchor=3),
            dict(plan, block="distance"),
            dict(plan, card="deepsets", block="center"),
            dict(plan, source="untrusted"),
            dict(plan, failure=""),
            dict(plan, target="incumbent"),
            dict(plan, intent="copy"),
            dict(plan, change=" "),
        ):
            self.assertEqual(
                self.propose(GROUNDED_OPEN, decide=Mock(return_value=invalid))[1][
                    "action"
                ],
                "keep",
            )
            self.check.assert_not_called()
        author = Mock(return_value=plan)
        self.check.side_effect = ValueError("Probe failed")
        self.assertEqual(
            self.propose(GROUNDED_OPEN, decide=author)[1]["action"], "keep"
        )
        self.check.assert_called_once()
        self.drafts[1]["source"] = self.check.call_args.args[0]
        self.assertEqual(
            self.propose(GROUNDED_OPEN, decide=author)[1]["action"], "keep"
        )
        self.check.assert_not_called()
        self.paper["url"] = "https://arxiv.org/abs/0000.00000"
        self.assertEqual(self.propose(GROUNDED_OPEN)[1]["action"], "keep")
        self.decide.assert_not_called()
        self.check.assert_not_called()

    def test_grounded_open_requires_a_fresh_incumbent(self):
        for change in (
            {"stalls": 1},
            {"tried": ["dcn"]},
            {"family": "vision"},
            {"leader": dict(self.state["leader"], trial=1)},
            {"leader": dict(self.state["leader"], score=1.0)},
        ):
            before = deepcopy(self.state)
            self.state.update(change)
            self.assertEqual(self.propose(GROUNDED_OPEN)[1]["action"], "keep")
            self.memory.recall.assert_not_called()
            self.state = before

    def test_burst_compares_current_leader_and_recent_paired_evidence(self):
        self.history(4, 1)
        early, recent = self.state["observations"]
        early.update(gains=[-0.01, 0.001], outcome="mixed")
        recent.update(gains=[0.001, 0.002], outcome="mixed")
        self.state["leader"].update(trial=4, score=0.8015)
        self.assertEqual(self.propose("5")[1]["action"], "replace")
        for call in self.decide.call_args_list:
            packet = call.args[0]
            self.assertEqual(packet["state"]["observations"][1]["compared_with"], 2)
            comparison = packet["comparison"]
            self.assertAlmostEqual(comparison["target_score"], 0.8065)
            self.assertEqual(comparison["edits_left_after_pair"], 2)
            self.assertEqual(comparison["anchor_trials"], [3, 4])
            self.assertEqual(comparison["seed_disagreements"], [3])

        self.history(6, 2)
        self.state["observations"][0].update(gains=[-0.01, 0.001], outcome="mixed")
        self.state.update(
            family="tabular", input=[16], metric="rmse", minimum_gain=0.024
        )
        self.state["leader"].update(trial=2, score=0.8)
        self.reflection["evidence"] = {"film": self.kb.record("film")}
        self.plan["card"] = "film"
        self.assertEqual(self.propose("5")[1]["action"], "replace")
        for call in self.decide.call_args_list:
            comparison = call.args[0]["comparison"]
            self.assertAlmostEqual(comparison["target_score"], 0.776)
            self.assertEqual(comparison["edits_left_after_pair"], 0)
            self.assertEqual(comparison["anchor_trials"], [5, 6])
            self.assertEqual(comparison["seed_disagreements"], [])

    def test_burst_distinguishes_prior_backup_from_redundant_lead(self):
        self.history(4, 1)
        self.state["programs"].append(program_key(self.drafts[1]["source"]))
        for duplicate in (False, True):
            if duplicate:
                self.drafts[1]["source"] = self.drafts[0]["source"] + "\n# same"
            self.propose("5")
            info = self.decide.call_args.args[0]["comparison"]
            self.assertEqual(info["backup_already_tried"], not duplicate)
            self.assertEqual(info["backup_duplicates_lead"], duplicate)

    def test_burst_abstains_without_a_reachable_target_or_complete_anchor(self):
        self.history(4, 1)
        self.state["leader"]["score"] = 0.999
        self.assertEqual(self.propose("5")[1]["action"], "keep")
        self.decide.assert_not_called()
        self.state["leader"]["score"] = 0.8
        first, second = self.state["observations"]
        first.update(gains=[], outcome="incomplete")
        second.update(gains=[float("nan"), -0.01])
        self.assertEqual(self.propose("5")[1]["action"], "keep")
        self.decide.assert_not_called()

    def test_burst_rejects_incomplete_or_stale_design_before_probe(self):
        self.history(6, 2)
        plan, vote = self.burst_answers()
        for field in ("leader_edge", "transfer_risk", "displaced_value"):
            for value in (" ", 1):
                with self.subTest(field=field, value=value):
                    invalid = dict(plan, **{field: value})
                    _, trace = self.propose("5", decide=Mock(side_effect=[invalid]))
                    self.assertEqual(trace["action"], "keep")
                    self.check.assert_not_called()
        for invalid in (self.plan, dict(plan, anchor=4)):
            _, trace = self.propose("5", decide=Mock(side_effect=[invalid, vote]))
            self.assertEqual(trace["action"], "keep")
            self.check.assert_not_called()

    def test_burst_needs_three_explicit_positive_reviews(self):
        self.history(4, 1)
        plan, vote = self.burst_answers()
        for gate in ("leader", "transfer", "opportunity"):
            for value in (False, 1, "true", None):
                with self.subTest(gate=gate, value=value):
                    changed = deepcopy(vote)
                    if value is None:
                        del changed[gate]
                    else:
                        changed[gate]["pass"] = value
                    _, trace = self.propose(
                        "5", decide=Mock(side_effect=[plan, changed])
                    )
                    self.assertEqual(trace["action"], "keep")
        for malformed in (
            self.vote,
            dict(vote, choice="keep"),
            dict(vote, transfer={"pass": True, "reason": " "}),
            dict(vote, opportunity=True),
        ):
            _, trace = self.propose("5", decide=Mock(side_effect=[plan, malformed]))
            self.assertEqual(trace["action"], "keep")

    def test_excluded_families_never_consult_memory_at_a_stall(self):
        self.history(4, 1)
        for family, shape in [("temporal", [24, 2]), ("vision", [1, 8, 8])]:
            self.state.update(family=family, input=shape)
            self.assertEqual(self.propose("5")[1]["action"], "keep")
            self.memory.recall.assert_not_called()
            self.memory.reflect.assert_not_called()
            self.decide.assert_not_called()
            self.check.assert_not_called()

    def test_only_complete_prefixes_with_slots_remaining(self):
        for n, count in [(3, 1), (4, 1), (8, 6)]:
            self.state.update(through=n, observations=[{}] * count)
            with self.assertRaises(ValueError):
                self.propose()
            self.memory.recall.assert_not_called()

    def test_only_reviewed_template_can_reach_source(self):
        injection = "raise Exception('untrusted text')"
        self.reflection["answer"] = self.plan["prediction"] = self.vote["reason"] = (
            injection
        )
        self.plan["change"] = injection
        stages = []

        def decide(packet):
            stages.append(packet["stage"])
            packet["state"]["leader"]["source"] = injection
            self.assertEqual(packet["independent"]["fixed_lead"], self.drafts[0])
            self.assertEqual(
                packet["independent"]["replaceable_backup"], self.drafts[1]
            )
            packet["independent"].clear()
            packet["reflection"]["evidence"].clear()
            if packet["stage"] == "adapt":
                return self.plan
            self.assertEqual(packet["probe"], self.check.return_value)
            self.assertEqual(packet["candidate"], self.check.call_args.args[0])
            packet["plan"]["card"] = injection
            return self.vote

        proposal, trace = self.propose(decide=decide)
        self.assertEqual(stages, ["adapt", "review"])
        self.assertEqual(trace["plan"]["card"], "dcn")
        self.assertEqual(
            proposal["source"], compose(self.parent, "dnn", (16, 8), "dcn")
        )
        self.assertNotIn(injection, proposal["source"])
        self.assertNotIn(injection, proposal["hypothesis"])
        self.assertNotIn(injection, str(proposal["grounding"]))
        self.assertIn(self.paper["url"], proposal["hypothesis"])
        self.assertEqual(proposal["grounding"], trace["grounding"]["residual"])

    def test_specialist_options_are_scoped_and_fail_closed(self):
        self.history(4, 1)
        plan, vote = self.burst_answers()
        design = dict(plan, block="outer", head="linear", mode="direct")
        bad = "raise RuntimeError('injection')"
        for change in [
            {"block": "neighbors"},
            {"block": "gap_order"},
            {"block": []},
            {"mode": bad},
            {"head": False},
            {"block": bad},
            {"mode": " "},
            {"source": bad},
            {"anchor": 2},
        ]:
            proposal, trace = self.propose(
                "5", specialize=True, decide=Mock(return_value=design | change)
            )
            self.assertEqual(proposal, self.drafts[1])
            self.assertEqual(trace["action"], "keep")
            self.check.assert_not_called()
        for mode in ("direct", "residual"):
            choice = design | {"gap": bad, "mode": mode}
            callback = Mock(side_effect=[choice, vote])
            proposal, trace = self.propose("5", specialize=True, decide=callback)
            packet, review = [call.args[0] for call in callback.call_args_list]
            self.assertEqual(set(packet["branches"]), {"dcn"})
            self.assertIn("outer", packet["branches"]["dcn"])
            self.assertNotIn("gap_order", packet["branches"]["dcn"])
            self.assertEqual(trace["action"], "replace")
            self.assertEqual(review["candidate"], proposal["source"])
            self.assertNotIn(bad, proposal["source"])
            self.assertNotIn(bad, proposal["hypothesis"])
            self.assertEqual(proposal["grounding"]["adaptation"]["mode"], mode)
            self.assertEqual(self.parent in proposal["source"], mode == "residual")
            self.assertEqual(self.check.call_count, 1)
        vote["opportunity"]["pass"] = False
        _, trace = self.propose(
            "5", specialize=True, decide=Mock(side_effect=[design, vote])
        )
        self.assertEqual(trace["action"], "keep")
        self.history(2, 0)
        self.propose("5", specialize=True)
        self.memory.recall.assert_not_called()

    def tournament_plan(self):
        spec = {
            "card": "dcn",
            "block": "outer",
            "head": "linear",
            "target": "fixed_lead",
            "intent": "challenge",
            "change": "Compare a full query-item cross against the lead.",
            "prediction": "Crosses improve NDCG",
            "failure": "NDCG falls",
        }
        return {
            "anchor": self.state["through"],
            "gap": "Missing crosses",
            "direct": spec,
            "residual": dict(
                spec,
                block="aligned",
                head="nonlinear",
                target="replaceable_backup",
                intent="strengthen",
                change="Add a correction using aligned feature products.",
            ),
        }

    def tournament(self, *answers):
        return self.propose(
            "5", specialize=True, tournament=True, decide=Mock(side_effect=answers)
        )

    def ballot(self, order="ABC"):
        return {
            "order": list(order),
            "margin": "clear",
            "grades": {
                k: {
                    "complete": True,
                    "transfer": True,
                    "edge": True,
                    "unique": False,
                    "reason": "Captures the interaction",
                }
                for k in "ABC"
            },
            "reason": "The top option has the simplest readout.",
        }

    def test_tournament_requires_a_stall_and_retained_evidence(self):
        for n, stalls in [(2, 0), (4, 0), (6, 0)]:
            self.history(n, stalls)
            self.assertEqual(self.tournament()[1]["action"], "keep")
            self.memory.recall.assert_not_called()
            self.decide.assert_not_called()
            self.check.assert_not_called()
        self.history(4, 1)
        self.state["tried"] = ["dcn"]
        self.assertEqual(self.tournament()[1]["action"], "keep")
        self.memory.recall.assert_called_once()
        self.memory.reflect.assert_called_once_with(self.memory.recall.return_value)
        self.decide.assert_not_called()
        self.check.assert_not_called()

    def test_tournament_rejects_partial_or_unsupported_designs_before_probing(self):
        self.history(6, 2)
        plan = self.tournament_plan()
        for invalid in (
            {},
            None,
            TimeoutError(),
            dict(plan, anchor=4),
            dict(plan, anchor=6.0),
            dict(plan, gap=" "),
            dict(plan, source="injected"),
            dict(plan, direct=None),
            dict(plan, direct=dict(plan["direct"], block="neighbors")),
            dict(plan, residual=dict(plan["residual"], block="distance")),
            dict(plan, direct=dict(plan["direct"], card="deepsets", block="center")),
            dict(plan, direct=dict(plan["direct"], mode="residual")),
            dict(plan, residual=dict(plan["residual"], head=[])),
            dict(plan, residual=dict(plan["residual"], failure="")),
            dict(plan, direct=dict(plan["direct"], target="incumbent")),
            dict(plan, residual=dict(plan["residual"], intent="copy")),
            dict(plan, direct=dict(plan["direct"], change=" ")),
        ):
            with self.subTest(invalid=invalid):
                self.assertEqual(self.tournament(invalid)[1]["action"], "keep")
                self.decide.assert_called_once()
                self.check.assert_not_called()

    def test_tournament_rejects_partial_or_malformed_ballots(self):
        self.history(4, 1)
        plan, vote = self.tournament_plan(), self.ballot()
        grades = vote["grades"]

        def bad_grade(**change):
            return dict(vote, grades=dict(grades, C=grades["C"] | change))

        for invalid in (
            {},
            TimeoutError(),
            dict(vote, reason=" "),
            dict(vote, margin="likely"),
            dict(vote, order="ABC"),
            dict(vote, order=["A", "A", "C"]),
            dict(vote, order=["A", "B", "C", "D"]),
            dict(vote, source="injected"),
            dict(vote, grades={"A": grades["A"], "B": grades["B"]}),
            bad_grade(reason=""),
            bad_grade(complete=1),
            bad_grade(transfer="false"),
            bad_grade(edge=None),
            bad_grade(unique=[]),
            bad_grade(source="injected"),
        ):
            with self.subTest(invalid=invalid):
                self.assertFalse(selection.valid_ballot(invalid))
                self.assertEqual(self.tournament(plan, invalid)[1]["action"], "keep")
                self.assertEqual(self.decide.call_count, 2)

    def test_tournament_needs_two_distinct_passing_challengers(self):
        self.history(4, 1)
        plan = self.tournament_plan()
        direct = specialists.compose(
            self.parent, "dnn", (16, 8), dict(plan["direct"], mode="direct")
        )
        self.state["programs"].append(program_key(direct + "\n# already tried"))
        self.assertEqual(self.tournament(plan)[1]["action"], "keep")
        self.check.assert_not_called()
        self.state["programs"].pop()
        self.check.side_effect = [{"parameters": 10}, ValueError("bad branch")]
        self.assertEqual(self.tournament(plan)[1]["action"], "keep")
        self.assertEqual(self.check.call_count, 2)
        self.decide.assert_called_once()

    def test_tournament_blind_review_selects_only_reviewed_source(self):
        self.history(6, 2)
        plan = self.tournament_plan()
        self.reflection["evidence"]["deepsets"] = self.kb.record("deepsets")
        self.reflection["answer"] = "Replace the backup with slate centering."
        self.reflection["check"] = "Compare centering with the backup."
        plan["residual"].update(
            card="deepsets",
            block="center",
            change="Add distances from the mean of the slate.",
        )
        plan["gap"] = "raise RuntimeError('untrusted rationale')"
        sources = {
            mode: specialists.compose(
                self.parent, "dnn", (16, 8), dict(plan[mode], mode=mode)
            )
            for mode in ("direct", "residual")
        }
        sources["backup"] = self.drafts[1]["source"]

        def decide(packet):
            self.assertEqual(packet["state"], self.state)
            packet["state"]["leader"].clear()
            if packet["stage"] == "adapt":
                self.assertEqual(
                    packet["reflection"],
                    dict(
                        self.reflection, question=self.memory.recall.call_args.args[0]
                    ),
                )
                packet["reflection"].clear()
                self.assertEqual(set(packet["branches"]), {"dcn", "deepsets"})
                packet["independent"].clear()
                return plan
            self.assertEqual(packet["stage"], "review")
            self.assertEqual(packet["evidence"], self.reflection["evidence"])
            self.assertNotIn(self.memory.recall.call_args.args[0], str(packet))
            self.assertNotIn(self.reflection["answer"], str(packet))
            self.assertNotIn(self.reflection["check"], str(packet))
            self.assertNotIn(self.drafts[1]["hypothesis"], str(packet))
            packet["evidence"].clear()
            self.assertEqual(packet["fixed_lead"], self.drafts[0]["source"])
            self.assertFalse(
                {
                    "design",
                    "adapt",
                    "filter",
                    "reflection",
                    "plan",
                    "independent",
                    "labels",
                    "probes",
                    "grounding",
                    "mechanisms",
                }
                & packet.keys()
            )
            self.assertNotIn(plan["gap"], str(packet))
            candidates = packet["candidates"]
            self.assertEqual(set(candidates), set("ABC"))
            self.assertCountEqual(candidates.values(), sources.values())
            label = next(
                k for k, source in candidates.items() if source == sources[winner]
            )
            candidates[label] = plan["gap"]
            return self.ballot([label, *(k for k in candidates if k != label)])

        for winner in ("direct", "residual", "backup"):
            with self.subTest(winner=winner):
                self.check.side_effect = [{"parameters": 11}, {"parameters": 22}]
                proposal, trace = self.propose(
                    "5", specialize=True, tournament=True, decide=decide
                )
                self.memory.recall.assert_called_once()
                self.memory.reflect.assert_called_once_with(
                    self.memory.recall.return_value
                )
                self.assertEqual(
                    [c.args[0] for c in self.check.call_args_list],
                    [sources["direct"], sources["residual"]],
                )
                self.assertEqual(
                    set(self.filter.call_args.args[0]["candidates"]),
                    {"direct", "residual"},
                )
                self.assertEqual(trace["probes"]["residual"], {"parameters": 22})
                self.assertEqual(trace["labels"][trace["ballot"]["order"][0]], winner)
                self.assertEqual(proposal["source"], sources[winner])
                self.assertEqual(set(trace["grounding"]), {"direct", "residual"})
                for mode, proof in trace["grounding"].items():
                    record = self.kb.record(plan[mode]["card"])
                    self.assertEqual(proof["paper"]["url"], record["url"])
                    self.assertEqual(proof["paper"]["limit"], record["limit"])
                    self.assertEqual(proof["adaptation"]["block"], plan[mode]["block"])
                    self.assertEqual(
                        proof["adaptation"]["program_key"], program_key(sources[mode])
                    )
                    self.assertEqual(proof["anchor"], plan["anchor"])
                    self.assertEqual(proof["snapshot"], self.kb.snapshot)
                if winner == "backup":
                    self.assertEqual(trace["action"], "keep")
                    self.assertNotIn("grounding", proposal)
                else:
                    self.assertEqual(trace["route"], "ranked")
                    self.assertEqual(trace["action"], "replace")
                    self.assertEqual(trace["plan"]["mode"], winner)
                    self.assertEqual(trace["card"], plan[winner]["card"])
                    self.assertEqual(proposal["grounding"], trace["grounding"][winner])
                    self.assertIn(
                        proposal["grounding"]["paper"]["url"], proposal["hypothesis"]
                    )
                    self.assertNotIn(plan["gap"], proposal["hypothesis"])

    def test_tournament_protects_a_valuable_unique_backup(self):
        labels = {"A": "residual", "B": "direct", "C": "backup"}
        vote = self.ballot()
        vote["grades"]["C"]["unique"] = True
        for through in (4, 6):
            self.assertEqual(
                selection.choose(vote, labels, through), ("backup", "protected")
            )
        vote["grades"]["C"]["unique"] = False
        vote.update(order=["A", "C", "B"], margin="close")
        self.assertEqual(selection.choose(vote, labels, 4), ("backup", "keep"))

    def test_tournament_exploration_only_funds_a_competitive_standalone_early(self):
        labels = {"A": "backup", "B": "direct", "C": "residual"}
        vote = self.ballot()
        vote["margin"] = "close"
        for grade in vote["grades"].values():
            grade["edge"] = False
        self.assertEqual(selection.choose(vote, labels, 4), ("direct", "explore"))
        self.assertEqual(selection.choose(vote, labels, 6), ("backup", "keep"))
        for flag in ("transfer", "complete"):
            vote["grades"]["B"][flag] = False
            self.assertEqual(selection.choose(vote, labels, 4), ("backup", "keep"))
            vote["grades"]["B"][flag] = True
        for order, margin in [("ABC", "clear"), ("ACB", "close"), ("CAB", "close")]:
            vote.update(order=list(order), margin=margin)
            self.assertEqual(selection.choose(vote, labels, 4), ("backup", "keep"))

    def test_repeated_or_unsupported_mechanism(self):
        for key, value in [
            ("tried", ["dcn"]),
            ("input", [4, 4]),
            ("tried", ["dcn", "deepsets"]),
        ]:
            original = self.state[key]
            self.state[key] = value
            self.assertEqual(self.propose()[1]["action"], "keep")
            self.decide.assert_not_called()
            self.state[key] = original
        duplicate = compose(self.parent, "dnn", (16, 8), "dcn")
        self.state["programs"].append(program_key(duplicate + "\n# different comment"))
        self.assertEqual(self.propose()[1]["action"], "keep")
        self.check.assert_not_called()

    def test_missing_or_stale_evidence(self):
        for record in [dict(self.paper, families=["gr"]), {"kind": "validation"}]:
            self.reflection["evidence"] = {"dcn": record}
            self.assertEqual(self.propose()[1]["action"], "keep")
            self.decide.assert_not_called()
        self.reflection["status"] = "abstained"
        self.assertEqual(self.propose()[1]["action"], "keep")
        self.memory.reflect.side_effect = ValueError("stale snapshot")
        self.assertIn("stale", self.propose()[1]["reason"])
        self.decide.assert_not_called()

    def test_only_the_reviewed_paper_record_can_authorize_a_design(self):
        self.history(4, 1)
        for note in (
            None,
            {"kind": "paper", "families": ["dnn"]},
            dict(self.paper, source="deepsets"),
            dict(self.paper, title="A new operator"),
            dict(self.paper, url="https://arxiv.org/abs/1703.06114v3"),
            dict(self.paper, idea="Replace explicit crosses with adaptive sorting."),
            dict(self.paper, limit="Universal gains."),
            self.kb.record("deepsets"),
        ):
            with self.subTest(note=note):
                # Simulate identical fabricated records in recall and reflection.
                self.reflection["evidence"] = {"dcn": note}
                self.assertEqual(self.tournament()[1]["action"], "keep")
                self.decide.assert_not_called()
                self.check.assert_not_called()

    def test_even_a_real_paper_must_be_retained_from_this_recall(self):
        self.history(4, 1)
        for change in (
            {"snapshot": "unrelated"},
            {"question": "Another task"},
            {"evidence": {"deepsets": self.kb.record("deepsets")}},
            {"evidence": []},
        ):
            with self.subTest(change=change):
                self.memory.reflect.side_effect = lambda token, change=change: {
                    **self.reflection,
                    "question": token.question,
                    **change,
                }
                self.assertEqual(self.tournament()[1]["action"], "keep")
                self.decide.assert_not_called()
                self.check.assert_not_called()

    def test_whole_pair_requires_approved_mechanisms_before_either_probe(self):
        self.history(4, 1)
        self.state.update(family="gr", input=[12, 20])
        self.reflection["evidence"] = {
            k: self.kb.record(k) for k in ("pointer", "gru4rec")
        }
        plan = self.tournament_plan()
        plan["direct"].update(card="pointer", block="aligned")
        plan["residual"].update(card="pointer", block="factors")
        self.assertEqual(self.tournament(plan)[1]["action"], "keep")
        branches = self.decide.call_args.args[0]["branches"]
        self.assertIn("factors", branches["gru4rec"])
        self.assertNotIn("factors", branches["pointer"])
        self.check.assert_not_called()

    def test_reviewed_menus_match_real_notes_and_available_compilers(self):
        self.assertEqual(set(grounding.PAPERS), set(grounding.MECHANISMS))
        evidence = {card: self.kb.record(card) for card in grounding.PAPERS}
        covered = set()
        for family, shape in corrections._TEMPLATES:
            cards = corrections.supported(family, shape)
            fixed = grounding.branches(family, shape, cards, evidence, False)
            self.assertEqual(set(fixed), set(cards))
            covered.update(fixed)
            if family in specialists.FAMILIES:
                menu = grounding.branches(family, shape, cards, evidence, True)
                self.assertEqual(set(menu), set(cards))
                for card, blocks in menu.items():
                    self.assertEqual(set(blocks), set(grounding.BLOCKS[family, card]))
                    self.assertTrue(blocks)
        self.assertEqual(covered, set(grounding.PAPERS))

    def test_stall_needs_recent_complete_nonwinning_anchor(self):
        self.history(6, 2)
        self.state["observations"][-2].update(outcome="incomplete", gains=[])
        self.state["observations"][-1]["outcome"] = "win"
        for anchor in [4, 5, 6]:
            self.plan["anchor"] = anchor
            self.assertEqual(self.propose()[1]["action"], "keep")
            self.check.assert_not_called()

    def test_untrusted_design_or_vote_cannot_force_replacement(self):
        plan, vote = self.plan, self.vote
        for self.plan in (
            {},
            dict(plan, source="injected"),
            dict(plan, card="deepsets"),
            dict(plan, failure=" "),
            dict(plan, anchor=True),
            TimeoutError(),
        ):
            self.assertEqual(self.propose()[1]["action"], "keep")
            self.check.assert_not_called()
        self.plan = plan
        for self.vote in (
            {},
            dict(vote, choice="keep"),
            dict(vote, source="injected"),
            dict(vote, reason=""),
            ValueError(),
        ):
            self.assertEqual(self.propose()[1]["action"], "keep")
        self.check.side_effect = ValueError("failed shape check")
        self.assertIn("failed shape check", self.propose()[1]["reason"])
        self.assertEqual(self.decide.call_count, 1)


@unittest.skipUnless(
    all(find_spec(k) for k in ("torch", "numpy", "scipy", "sklearn")),
    "Requires CPU training dependencies",
)
class DiscoveryIntegration(unittest.TestCase):
    def test_burst_tasks_only_include_five_discovery_families(self):
        from benchmark.autoresearch import engine
        from examples.researchers import agent_run

        scope = {"dnn", "gr", "sets", "slm", "tabular"}
        tasks = [t for t in engine.TASKS.values() if t.suite == "discovery"]
        selected = agent_run.burst_tasks()
        self.assertEqual(selected, sorted(t.id for t in tasks if t.family in scope))
        self.assertEqual(len(selected), 35)
        for t in tasks:
            if t.family not in scope:
                with self.assertRaises(ValueError):
                    agent_run.run(t.id, memory=None, decide=None)
                with self.assertRaises(ValueError):
                    agent_run.run(t.id, policy=GROUNDED_OPEN, memory=None, decide=None)

    def test_all_specialist_attachments_and_heads(self):
        from examples.researchers import agent_run, burst, specialists

        self.assertEqual(set(specialists.FAMILIES), burst.FAMILIES)
        counts = [
            len(blocks)
            for lib in specialists.FAMILIES.values()
            for blocks in lib.MENU.values()
        ]
        self.assertTrue(all(counts))
        self.assertEqual(agent_run.check_specialists(), 4 * sum(counts))

    def test_probe_all_public_incumbents(self):
        import json

        from benchmark.autoresearch import engine
        from examples.researchers import agent_run, corrections

        cards = json.loads((agent_run.DATA / "cards.json").read_text())
        tasks = [t for t in engine.TASKS.values() if t.suite == "discovery"]
        self.assertEqual(len(tasks), 50)
        for task in tasks:
            shape = engine.public_data(task.id, "train")[0].shape[1:]
            mechanisms = corrections.supported(task.family, shape)
            self.assertGreaterEqual(len(mechanisms), 2)
            for card in mechanisms:
                self.assertIn(task.family, cards[card]["families"])
        self.assertEqual(agent_run.check_all(), 101)

    def test_nested_leader_and_disconnected_branch(self):
        import torch

        from benchmark.autoresearch import challenge, engine
        from examples.researchers.agent_run import probe

        task = engine.TASKS["discovery.tabular.panel-match"]
        parent = challenge.start(task)["trials"][1]["candidate"]["source"]
        first = compose(parent, "tabular", (16,), "film")
        second = compose(first, "tabular", (16,), "fourier")
        before = torch.random.get_rng_state()
        self.assertGreater(probe(task, second)["max_probe_change"], 0.0)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        disconnected = first.replace("base + delta", "base + delta * 0")
        with self.assertRaisesRegex(ValueError, "Disconnected"):
            probe(task, disconnected)

    def test_grounded_generation_six_edits_with_one_memory_consultation(self):
        from benchmark.autoresearch import challenge, study
        from core.memory.research import ResearchMemory
        from examples.researchers.agent_run import run

        def reader(packet):
            if "directory" in packet:
                return {"q": ["film"]}
            note = packet["cases"]["q"]["evidence"]["film"]
            return {
                "q": {"use": ["film"], "answer": note["idea"], "check": note["check"]}
            }

        read = Mock(side_effect=reader)
        design = Mock(
            return_value={
                "card": "film",
                "block": "alignment",
                "mode": "direct",
                "head": "linear",
                "anchor": 2,
                "target": "fixed_lead",
                "intent": "complement",
                "change": "Modulate aligned panel readings using the matching sensors.",
                "gap": "The panels may interact across matching sensors.",
                "prediction": "Condition aligned panel responses to lower RMSE.",
                "failure": "Validation RMSE misses the target.",
            }
        )
        stages = []

        def decide(packet):
            stages.append(packet["stage"])
            if packet["stage"] == "filter":
                return on_topic(packet)
            return design(packet)

        result = run(
            "discovery.tabular.panel-match",
            policy=GROUNDED_OPEN,
            memory=ResearchMemory(DATA, read),
            decide=decide,
        )
        session = result["run"]
        challenge.check(session, require_edit=True)
        study.check_lock(session)
        self.assertEqual(session["lock"]["invalid"], 0)
        self.assertEqual(session["lock"]["trials_used"], 8)
        self.assertEqual(read.call_count, 2)
        self.assertEqual(stages, ["adapt", "filter"])
        design.assert_called_once()
        packet = design.call_args.args[0]
        self.assertEqual(packet["state"]["observations"], [])
        self.assertEqual([v["trial"] for v in packet["state"]["fit_history"]], [2])
        self.assertNotIn("packs", packet["state"])
        self.assertEqual(
            [v["action"] for v in result["decisions"]], ["replace", "keep", "keep"]
        )
        proof = result["decisions"][0]["grounding"]["direct"]
        self.assertEqual(proof["paper"]["card"], "film")
        self.assertEqual(
            proof["adaptation"]["program_key"],
            program_key(session["trials"][3]["candidate"]["source"]),
        )
        for step, decision in enumerate(result["decisions"]):
            for i, draft in enumerate(decision["drafts"]):
                if (step, i) != (0, 1):
                    self.assertEqual(
                        session["trials"][2 + 2 * step + i]["candidate"]["source"],
                        draft["source"],
                    )

    def test_live_six_slot_session(self):
        from benchmark.autoresearch import challenge, study
        from core.memory.research import ResearchMemory
        from examples.researchers import agent_run
        from examples.researchers.agent_run import run

        def reader(packet):
            if "directory" in packet:
                return {"q": ["film"]}
            return {
                "q": {
                    "use": ["film"],
                    "answer": "Learn conditional scales and shifts.",
                    "check": "Disable modulation.",
                }
            }

        stages = []

        def decide(packet):
            stages.append(packet["stage"])
            if packet["stage"] == "filter":
                return on_topic(packet)
            state = packet["state"]
            self.assertNotIn("trials", state)
            self.assertNotIn("packs", state)
            self.assertGreaterEqual(state["leader"]["trial"], 2)
            if packet["stage"] == "adapt":
                return {
                    "card": "film",
                    "anchor": 2,
                    "target": "replaceable_backup",
                    "intent": "strengthen",
                    "change": "Condition panel features on the first four readings.",
                    "gap": "Missing conditional scale",
                    "prediction": "Reduce RMSE",
                    "failure": "RMSE increases",
                }
            return {
                "choice": "replace",
                "reason": "Probe conditional modulation alongside the first design.",
            }

        result = run(
            "discovery.tabular.panel-match",
            policy="4",
            memory=ResearchMemory(agent_run.DATA, reader),
            decide=decide,
        )
        session = result["run"]
        study.check_lock(session)
        challenge.check(session, require_edit=True)
        self.assertEqual(stages, ["adapt", "filter", "review"])
        self.assertEqual(session["lock"]["invalid"], 0)
        self.assertEqual(len(session["trials"]), 8)
        self.assertEqual(
            [d["action"] for d in result["decisions"]], ["replace", "keep", "keep"]
        )
        self.assertEqual(
            session["trials"][3]["candidate"]["source"],
            compose(
                session["trials"][1]["candidate"]["source"], "tabular", (16,), "film"
            ),
        )
        proof = result["decisions"][0]["grounding"]["residual"]
        self.assertEqual(proof["paper"]["card"], "film")
        self.assertIn(proof["paper"]["url"], session["trials"][3]["hypothesis"])
        self.assertEqual(proof["adaptation"]["parent"], 2)
        for step, decision in enumerate(result["decisions"]):
            self.assertEqual(
                decision["drafts"][0]["source"],
                session["trials"][2 + 2 * step]["candidate"]["source"],
            )
        # Recover the state before the last pair, without either future outcome.
        trials = session["trials"][:6]
        names = ["incumbent", "lead", "film", "lead", "backup"]
        state, _ = agent_run._state(dict(session, trials=trials), names, ["film"])
        leader = trials[state["leader"]["trial"] - 1]["validation"]["fits"]
        self.assertNotIn("fit_history", state)
        diagnostics, _ = agent_run._state(
            dict(session, trials=trials), names, ["film"], diagnostics=True
        )
        self.assertEqual(
            diagnostics["leader_seed_spread"],
            abs(leader[1]["score"] - leader[0]["score"]),
        )
        self.assertEqual(
            [r["trial"] for r in diagnostics["fit_history"]], list(range(2, 7))
        )
        for row, trial in zip(diagnostics["fit_history"], trials[1:], strict=True):
            self.assertEqual(
                row["loss_traces"], [fit["loss"] for fit in trial["validation"]["fits"]]
            )
        for row in state["observations"]:
            fits = trials[row["trial"] - 1]["validation"]["fits"]
            self.assertEqual(
                row["gains_vs_current_leader"],
                [a["score"] - b["score"] for a, b in zip(leader, fits, strict=True)],
            )
