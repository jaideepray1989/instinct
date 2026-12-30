"""Public contract tests for source-bound proposals, abstention and ranking."""

from hashlib import sha256
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

from core.memory.expanded import ExpandedKnowledge
from core.memory.records import encode
from examples.researchers import evidence_blocks as policy
from examples.researchers import expanded_ranked, reserve

ML = all(find_spec(k) for k in ("numpy", "scipy", "torch", "sklearn"))
if ML:
    from benchmark.autoresearch import challenge, engine, study
    from examples.researchers import agent_run


class RegistryTests(TestCase):
    def test_each_binding_is_a_real_distinct_record(self):
        root = expanded_ranked.DATA
        kb = ExpandedKnowledge.load(
            root,
            supplement=root / "literature.json",
            mechanisms=root / "mechanisms.json",
        )
        seen = set()
        for family, shape in [("dnn", [16, 8]), ("gr", [12, 20])]:
            for block in policy.implementations(family, shape):
                record = kb.record(block.name)
                self.assertEqual(record["family"], family)
                self.assertEqual(record["kind"], "mechanism")
                self.assertEqual(
                    policy.PINS[block.name], sha256(encode(record).encode()).hexdigest()
                )
                self.assertNotIn(block.name, seen)
                seen.add(block.name)
        self.assertEqual(seen, set(policy.PINS))
        with self.assertRaises(ValueError):
            policy.implementations("gr", [16, 8])

    def test_either_seed_can_retire_one_record(self):
        def row(a, b):
            fits = [{"seed": 1, "score": a}, {"seed": 2, "score": b}]
            return {"trial": 3, "validation": {"fits": fits}}

        for a, b, retired in [
            (0.51, 0.53, False),
            (0.49, 0.55, True),
            (0.7, 0.5, True),
        ]:
            choices = {s: {"plan": {"block": s[0]}} for s in ("a1", "a2", "b1")}
            bank = reserve.Bank("", "", choices, {})
            check = policy.retire(bank, "a", row(0.5, 0.5), row(a, b))
            self.assertEqual(check["retired"], retired)
            self.assertEqual(set(bank.candidates), {"b1"} if retired else set(choices))


@skipUnless(ML, "Requires CPU benchmark dependencies")
class RoutingTests(TestCase):
    def setUp(self):
        self.task = engine.TASKS["discovery.dnn.distinctiveness"]
        self.state, released = agent_run._state(
            challenge.start(self.task), ["incumbent"], []
        )
        self.drafts = agent_run.ada_pair(self.task.id, released)
        self.name = "ds-deepset-center"
        self.retained = ["deepsets", self.name]
        self.events = []
        self.clear = True
        self.allowed = True

    def reader(self, p):
        if "directory" in p:
            self.events.append("recall")
            for draft in self.drafts:
                self.assertIn(draft["hypothesis"], p["questions"]["q"])
                self.assertNotIn(draft["source"], p["questions"]["q"])
            return {"q": ["deepsets", "ds-deepset-center", "ds-edge-rank"]}
        self.events.append("reflect")
        return {
            "q": {
                "use": self.retained,
                "answer": "Check a local distance.",
                "check": "Compare sensitivity to a distant item.",
            }
        }

    def decide(self, packet):
        self.events.append(packet["stage"])
        if packet["stage"] == "adapt":
            self.assertEqual(list(packet["branches"]["deepsets"]), [self.retained[-1]])
            return {
                "deepsets": {
                    "block": self.name,
                    "target": "fixed_lead",
                    "intent": "challenge",
                    "evidence": "All rows contain four item coordinates.",
                    "change": "Compare squared against absolute distance.",
                    "gap": "Shared head",
                    "prediction": "Higher validation NDCG",
                    "failure": "Sparse outliers",
                }
            }
        options = packet["candidates"]
        if packet["stage"] == "filter":
            self.sources = {key: item["source"] for key, item in options.items()}
            for item in options.values():
                self.assertEqual(item["grounding"]["mechanism_record"]["id"], self.name)
            return {
                key: {
                    "task_fit": True,
                    "plan_fit": self.allowed,
                    "mechanism_fit": True,
                    "reason": "Compare row deviation to the current slate.",
                }
                for key in options
            }
        self.assertEqual(packet["stage"], "review")
        self.assertEqual(packet["state"]["tried"], [])
        self.assertNotIn("reflection", packet)
        self.assertNotIn("grounding", packet)
        if packet["state"]["through"] == 4:
            self.assertIn("fourth experiment", packet["instructions"])
        order = sorted(
            options, key=lambda k: options[k] != self.sources["deepsets.direct"]
        )
        return {
            "order": order,
            "clear": self.clear,
            "reasons": {k: "Scripted vote for interface testing." for k in options},
        }

    def prepare(self):
        return policy.prepare(
            self.task,
            self.state,
            self.drafts,
            memory=expanded_ranked.memory(self.reader),
            decide=self.decide,
        )

    def test_admission_reacts_to_reflection_with_the_same_task_id(self):
        direct = self.prepare().candidates["deepsets.direct"]["source"]
        self.name = self.retained[-1] = "ds-edge-rank"
        changed = self.prepare().candidates["deepsets.direct"]["source"]
        self.assertNotEqual(changed, direct)
        self.name = "ds-deepset-center"
        self.assertFalse(self.prepare().candidates)  # Retrieved but dropped.
        self.name = "ds-edge-rank"
        with patch.dict(policy.PINS, {self.name: "0" * 64}):
            self.assertFalse(self.prepare().candidates)
        for kept in [["deepsets"], [self.name]]:
            self.retained = kept
            self.events.clear()
            self.assertFalse(self.prepare().candidates)
            self.assertEqual(self.events, ["recall", "reflect"])

    def test_filter_then_uncertain_review(self):
        self.allowed = False
        self.assertFalse(self.prepare().candidates)
        self.assertEqual(self.events, ["recall", "reflect", "adapt", "filter"])
        self.allowed = True
        self.clear = False
        bank = self.prepare()
        state = dict(self.state, through=4, observations=[{}, {}])
        pair, trace = reserve.select(
            bank,
            state,
            self.drafts,
            decide=self.decide,
            middle=True,
            require_clear=True,
        )
        self.assertEqual(tuple(self.drafts), pair)
        self.assertEqual(trace["action"], "keep")
        with self.assertRaises(ValueError):
            reserve.select(bank, state, self.drafts, decide=self.decide)

    def test_six_edits_protected_opening_and_standard_lock(self):
        example = policy.run(
            self.task.id,
            memory=expanded_ranked.memory(self.reader),
            decide=self.decide,
            draft=agent_run.ada_pair,
        )
        run = example["run"]
        self.assertEqual(len(run["trials"]), 8)
        self.assertEqual(run["lock"]["selected"], run["lock"]["validation_best"])
        study.check_lock(run)
        for i, draft in enumerate(self.drafts):
            self.assertEqual(
                run["trials"][i + 2]["candidate"]["source"], draft["source"]
            )
        self.assertEqual(
            self.events[:5], ["recall", "reflect", "adapt", "filter", "review"]
        )
        self.assertEqual(self.events.count("recall"), 1)
        self.assertEqual(example["decisions"][1]["action"], "replace")
        self.assertEqual(
            run["trials"][5]["candidate"]["source"], self.sources["deepsets.direct"]
        )
        self.assertIsInstance(example["decisions"][1]["follow_up"]["retired"], bool)

    def test_timed_out_challenger_consumes_slot_without_fake_gains(self):
        evaluate = study.evaluate

        def fit(task, candidate, seeds, data):
            if candidate["source"] == self.sources["deepsets.direct"]:
                raise TimeoutError("Exceeded CPU limit")
            return evaluate(task, candidate, seeds, data)

        with patch.object(study, "evaluate", side_effect=fit) as calls:
            example = policy.run(
                self.task.id,
                memory=expanded_ranked.memory(self.reader),
                decide=self.decide,
                draft=agent_run.ada_pair,
            )
        run = example["run"]
        self.assertEqual(calls.call_count, 6)
        self.assertEqual(len(run["trials"]), 8)
        self.assertEqual(run["lock"]["invalid"], 1)
        self.assertNotEqual(run["lock"]["selected"], 6)
        study.check_lock(run)
        middle, last = example["decisions"][1:]
        self.assertEqual(middle["timeouts"], [6])
        self.assertEqual(middle["follow_up"]["paired_gains"], [])
        self.assertTrue(middle["follow_up"]["retired"])
        self.assertEqual(middle["follow_up"]["reason"], "timeout")
        self.assertEqual(last["action"], "keep")
        self.assertEqual(self.events.count("review"), 1)

    def test_other_invalid_edits_still_raise(self):
        with (
            patch.object(study, "evaluate", side_effect=ValueError("bad program")),
            self.assertRaisesRegex(ValueError, "bad program"),
        ):
            policy.run(
                self.task.id,
                memory=expanded_ranked.memory(self.reader),
                decide=self.decide,
                draft=agent_run.ada_pair,
            )

    def test_rescue_uses_both_new_plans_and_the_actual_leader(self):
        from examples.researchers.agent import program_key

        def draft(task_id, history):
            self.final_plans = agent_run.ada_pair(task_id, history)
            self.events.append("draft")
            return self.final_plans

        def reader(packet):
            if "questions" in packet:
                self.drafts = self.final_plans
                text = packet["questions"]["q"]
                self.assertIn('"trial":6', text)
                self.assertNotIn("independent.direct", text)
            return self.reader(packet)

        result = policy.run(
            self.task.id,
            draft=draft,
            decide=self.decide,
            memory=expanded_ranked.memory(reader),
            independent=lambda *_: {},
            rescue_only=True,
        )
        run = result["run"]
        self.assertEqual(
            self.events,
            ["draft"] * 3 + ["recall", "reflect", "adapt", "filter", "review"],
        )
        self.assertEqual(len(run["trials"]), 8)
        self.assertEqual(
            run["trials"][6]["candidate"]["source"], self.final_plans[0]["source"]
        )
        last = result["decisions"][-1]
        self.assertEqual(last["action"], "replace")
        trace = last["rescue"]
        best = study.best_trial(self.task, run["trials"][:6])
        self.assertEqual(trace["leader"], best["trial"])
        proof = trace["grounding"]["deepsets.residual"]
        self.assertEqual(proof["adaptation"]["parent"], best["trial"])
        self.assertEqual(proof["anchor"], 6)
        self.assertTrue(
            self.sources["deepsets.residual"].startswith(
                best["candidate"]["source"].rstrip()
            )
        )
        self.assertEqual(
            last["grounding"]["adaptation"]["program_key"],
            program_key(run["trials"][7]["candidate"]["source"]),
        )
        study.check_lock(run)

    def test_viable_independent_challenger_suppresses_rescue(self):
        from unittest.mock import Mock

        block = policy.implementations("dnn", (16, 8))[0]
        author = Mock(
            return_value={
                "source": block.source,
                "target": "fixed_lead",
                "hypothesis": "Try a learned distance.",
                "evidence": "Shared query attributes.",
            }
        )

        def decide(packet):
            self.events.append(packet["stage"])
            if packet["stage"] == "screen":
                return {
                    k: [True, "Compare learned distances."] for k in packet["options"]
                }
            self.assertEqual(packet["stage"], "review")
            return {}

        memory = Mock()
        result = policy.run(
            self.task.id,
            draft=agent_run.ada_pair,
            decide=decide,
            memory=memory,
            independent=author,
            rescue_only=True,
        )
        author.assert_called_once()
        self.assertEqual(self.events, ["screen", "review", "review"])
        memory.recall.assert_not_called()
        memory.reflect.assert_not_called()
        self.assertNotIn("rescue", result["decisions"][2])
        study.check_lock(result["run"])
        with self.assertRaisesRegex(ValueError, "trusted independent"):
            policy.run(
                self.task.id,
                draft=agent_run.ada_pair,
                decide=decide,
                memory=memory,
                rescue_only=True,
            )

    def test_every_active_branch(self):
        for key in (self.task.id, "discovery.gr.comeback"):
            t = engine.TASKS[key]
            state = agent_run._state(challenge.start(t), ["incumbent"], [])[0]
            for block in policy.implementations(t.family, state["input"]):
                for mode in ("direct", "residual"):
                    with self.subTest(name=block.name, mode=mode):
                        policy.probe(t, reserve.compose(state, block, mode))

    def test_independent_fallback_and_citation_boundary(self):
        from unittest.mock import Mock

        block = policy.implementations("dnn", (16, 8))[0]
        author = Mock(
            return_value={
                "source": block.source,
                "hypothesis": "Test a learned prototype distance.",
                "target": "fixed_lead",
                "evidence": "Four shared query fields per row.",
            }
        )
        memory = expanded_ranked.memory(self.reader)
        bank = policy.prepare(
            self.task,
            self.state,
            self.drafts,
            memory=memory,
            decide=self.decide,
            independent=author,
        )
        self.assertTrue(bank.candidates)
        author.assert_not_called()
        self.retained = ["deepsets"]
        self.events.clear()

        def decide(packet):
            self.events.append(packet["stage"])
            if packet["stage"] == "screen":
                self.assertNotIn("reflection", packet)
                self.assertIsNone(packet["mechanism"])
                self.direct = packet["options"]["independent.direct"]
                return {
                    k: [k.endswith("direct"), "Check the prototype alone."]
                    for k in packet["options"]
                }
            opts = packet["candidates"]
            return {
                "order": sorted(opts, key=lambda key: opts[key] != self.direct),
                "clear": True,
                "reasons": {k: "Scripted comparison." for k in opts},
            }

        bank = policy.prepare(
            self.task,
            self.state,
            self.drafts,
            memory=memory,
            decide=decide,
            independent=author,
        )
        first, second = author.call_args.args
        self.assertEqual(first, self.state)
        self.assertEqual(list(second.values()), self.drafts)
        self.assertNotIn("reflection", first)
        self.assertEqual(list(bank.candidates), ["independent.direct"])
        state = dict(self.state, through=4, observations=[{}, {}])
        pair, trace = reserve.select(
            bank, state, self.drafts, decide=decide, middle=True, require_clear=True
        )
        self.assertEqual(self.events, ["recall", "reflect", "screen", "review"])
        self.assertEqual(pair[0], self.drafts[0])
        self.assertEqual(pair[1]["source"], self.direct)
        self.assertEqual(trace["grounding"]["origin"], "independent")
        self.assertNotIn("paper", trace["grounding"])
        self.assertEqual(pair[1]["hypothesis"], author.return_value["hypothesis"])

    def test_independent_fallback_fails_closed_before_execution(self):
        from unittest.mock import Mock

        self.retained = ["deepsets"]
        author = Mock(
            return_value={
                "source": "this is not executable",
                "hypothesis": "A learned distance.",
                "target": "fixed_lead",
                "evidence": "Four attributes.",
            }
        )
        with patch.object(policy, "probe") as probe:
            bank = policy.prepare(
                self.task,
                self.state,
                self.drafts,
                memory=expanded_ranked.memory(self.reader),
                decide=lambda _: {},
                independent=author,
            )
            self.assertFalse(bank.candidates)
            self.assertIn("Incomplete", bank.trace["fallback"]["reason"])
            probe.assert_not_called()
