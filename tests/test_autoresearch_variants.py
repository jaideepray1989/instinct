"""Ranked openings share the plan-aware memory boundary and one experiment slot."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import Mock

from core.memory.research import ResearchMemory
from examples.researchers import variants

HAS_ML = all(find_spec(name) for name in ("torch", "numpy", "sklearn", "scipy"))
if HAS_ML:
    from benchmark.autoresearch import challenge, engine
    from examples.researchers import agent, agent_run


@skipUnless(HAS_ML, "Requires the CPU architecture environment")
class RankedOpeningTests(TestCase):
    def setUp(self):
        self.task = engine.TASKS["discovery.tabular.risk-band"]
        self.state, _ = agent_run._state(challenge.start(self.task), ["incumbent"], [])
        self.drafts = [
            {
                "idea": name,
                "hypothesis": "Test " + name,
                "source": f"def build(task): return {name}()",
            }
            for name in ("Lead", "Backup")
        ]
        self.calls = []
        self.check = Mock(return_value={"verified": True})
        self.reject = set()
        self.bad_vote = {}
        self.choice = "fourier.direct"
        self.design = {
            "target": "fixed_lead",
            "intent": "complement",
            "change": "Pool harmonics",
            "gap": "Interval edges",
            "prediction": "Smaller error",
            "failure": "Ringing",
            "head": "linear",
            "block": "bands",
        }

    def read(self, packet):
        if "directory" in packet:
            self.calls.append("recall")
            for draft in self.drafts:
                self.assertIn(draft["hypothesis"], packet["questions"]["q"])
            return {"q": ["fourier", "film"]}
        self.calls.append("reflect")
        note = packet["cases"]["q"]["evidence"]["fourier"]
        return {
            "q": {
                "use": ["fourier", "film"],
                "answer": note["idea"],
                "check": note["check"],
            }
        }

    def decide(self, packet):
        self.calls.append(packet["stage"])
        if packet["stage"] == "adapt":
            return {
                "fourier": self.design,
                "film": dict(self.design, block="contrast", change="Modulate features"),
            }
        if packet["stage"] == "filter":
            self.sources = {k: row["source"] for k, row in packet["candidates"].items()}
            return {
                k: {
                    "task_fit": k not in self.reject,
                    "plan_fit": True,
                    "mechanism_fit": True,
                    "reason": "Check edges",
                }
                for k in self.sources
            }
        self.assertEqual(packet["stage"], "review")
        self.assertEqual(
            set(packet),
            {
                "stage",
                "instructions",
                "state",
                "fixed_lead",
                "comparison",
                "candidates",
            },
        )
        choices = packet["candidates"]
        self.assertIn(self.drafts[1]["source"], choices.values())
        self.assertNotIn(self.drafts[0]["source"], choices.values())
        for k in self.reject:
            self.assertNotIn(self.sources[k], choices.values())
        chosen = self.sources.get(self.choice, self.drafts[1]["source"])
        order = sorted(choices, key=lambda key: choices[key] != chosen)
        vote = {
            "order": order,
            "clear": True,
            "reasons": {k: "Preserves boundaries" for k in order},
        }
        choices.clear()  # The reviewer cannot rewrite a program.
        return {**vote, **self.bad_vote}

    def propose(self):
        return agent.propose_pair(
            self.state,
            self.drafts,
            policy=agent.RANKED_OPEN,
            memory=ResearchMemory(agent_run.DATA, self.read),
            decide=self.decide,
            check=self.check,
        )

    def test_compare_two_variants_per_paper_and_backup(self):
        pair, trace = self.propose()
        self.assertEqual(self.calls, ["recall", "reflect", "adapt", "filter", "review"])
        self.assertEqual(
            set(trace["labels"].values()),
            {
                "backup",
                "fourier.direct",
                "fourier.residual",
                "film.direct",
                "film.residual",
            },
        )
        self.assertEqual(self.check.call_count, 4)
        self.assertEqual(pair[0], self.drafts[0])
        self.assertEqual(pair[1]["source"], self.sources[self.choice])
        proof = pair[1]["grounding"]
        self.assertEqual(proof, trace["grounding"][self.choice])
        self.assertEqual(
            proof["adaptation"]["program_key"], agent.program_key(pair[1]["source"])
        )
        self.assertIn(proof["paper"]["url"], pair[1]["hypothesis"])

    def test_screen_before_rank_and_keep_survivors(self):
        self.reject = {"film.direct", "fourier.direct"}
        self.choice = "fourier.residual"
        pair, trace = self.propose()
        self.assertEqual(trace["winner"], self.choice)
        self.assertEqual(pair[1]["source"], self.sources[self.choice])
        self.assertEqual(self.check.call_count, 2)
        self.assertEqual(set(trace["rejected"]), self.reject)

    def test_backup_wins_and_ambiguity_abstains(self):
        for choice, override in (
            ("backup", {}),
            ("film.direct", {"clear": False}),
            ("film.direct", {"clear": 1}),
            ("film.direct", {"reasons": {}}),
            ("film.direct", {"order": ["C1"] * 5}),
            ("film.direct", {"order": [{}]}),
        ):
            with self.subTest(override=override):
                self.choice, self.bad_vote = choice, override
                self.assertEqual(self.propose()[0], tuple(self.drafts))

    def test_failed_probes_and_unsupported_block(self):
        self.design["block"] = "invented"
        self.check.side_effect = ValueError("Over budget")
        pair, trace = self.propose()
        self.assertEqual(pair, tuple(self.drafts))
        self.assertEqual(
            set(trace["rejected"]), {"fourier", "film.direct", "film.residual"}
        )
        self.assertNotIn("review", self.calls)

    def test_no_second_consultation_at_a_stall(self):
        self.state.update(through=4, stalls=1, observations=[{}, {}])
        self.assertEqual(self.propose()[0], tuple(self.drafts))
        self.assertFalse(self.calls)


@skipUnless(HAS_ML, "Requires the CPU architecture environment")
class FixedVariantTests(TestCase):
    def test_signal_and_image_modes(self):
        for task in engine.TASKS.values():
            if task.suite != "discovery" or task.family not in ("temporal", "vision"):
                continue
            state, _ = agent_run._state(challenge.start(task), ["incumbent"], [])
            for card in agent.corrections.supported(task.family, state["input"]):
                for mode in ("direct", "residual"):
                    with self.subTest(task=task.id, card=card, mode=mode):
                        source = variants._compose(state, {"card": card, "mode": mode})
                        agent_run.probe(task, source)
