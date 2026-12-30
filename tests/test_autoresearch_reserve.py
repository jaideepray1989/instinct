"""Test a single memory call at generation and a protected final slot."""

from functools import partial
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import Mock

from core.memory.research import ResearchMemory
from examples.researchers import reserve

HAS_ML = all(find_spec(name) for name in ("torch", "numpy", "sklearn", "scipy"))
if HAS_ML:
    from benchmark.autoresearch import challenge, engine
    from examples.researchers import agent, agent_run

BLOCK = reserve.ReviewedBlock(
    "fourier",
    "harmonic",
    "Average a sine and cosine pair over observations.",
    """import torch
from torch import nn

class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Linear(2,1,bias=False)

    def forward(self,x):
        return self.readout(torch.stack((x.sin(),x.cos()),-1).mean(1))
""",
)


@skipUnless(HAS_ML, "Requires the CPU architecture environment")
class ReserveTests(TestCase):
    def setUp(self):
        self.task = engine.TASKS["discovery.tabular.risk-band"]
        self.start, _ = agent_run._state(challenge.start(self.task), ["incumbent"], [])
        self.end = dict(self.start, through=6, observations=[{}] * 4)
        self.drafts = [
            {
                "idea": k,
                "hypothesis": "Test " + k,
                "source": f"def build(task): return {k}()",
            }
            for k in ("Lead", "Backup")
        ]
        self.events = []
        self.design = {
            "block": "harmonic",
            "target": "replaceable_backup",
            "intent": "challenge",
            "evidence": "The inputs are grouped into four panels.",
            "change": "Share the same Fourier pair across panels.",
            "gap": "Band edges",
            "prediction": "Reduced edge bias",
            "failure": "Saturation",
        }
        self.reject = set()
        self.mode = "fourier.direct"
        self.vote = {}
        self.probe = Mock(side_effect=partial(agent_run.probe, self.task))

    def reader(self, p):
        if "directory" in p:
            self.events.append("recall")
            for x in self.drafts:
                self.assertIn(x["hypothesis"], p["questions"]["q"])
            return {"q": ["fourier"]}
        self.events.append("reflect")
        note = p["cases"]["q"]["evidence"]["fourier"]
        return {
            "q": {"use": ["fourier"], "answer": note["idea"], "check": note["check"]}
        }

    def decide(self, p):
        self.events.append(p["stage"])
        if p["stage"] == "adapt":
            return {"fourier": self.design}
        if p["stage"] == "filter":
            self.sources = {k: r["source"] for k, r in p["candidates"].items()}
            return {
                k: {
                    "task_fit": True,
                    "plan_fit": k not in self.reject,
                    "mechanism_fit": True,
                    "reason": "Edge sensitivity",
                }
                for k in self.sources
            }
        self.assertEqual(p["stage"], "review")
        self.assertEqual(
            set(p),
            {
                "stage",
                "instructions",
                "state",
                "fixed_lead",
                "training_observations",
                "candidates",
            },
        )
        self.assertEqual(p["state"]["through"], 6)
        options = p["candidates"]
        self.assertIn(self.drafts[1]["source"], options.values())
        self.assertNotIn(p["fixed_lead"], options.values())
        for k in self.reject:
            self.assertNotIn(self.sources[k], options.values())
        selected = self.sources.get(self.mode, self.drafts[1]["source"])
        order = sorted(options, key=lambda k: options[k] != selected)
        result = {
            "order": order,
            "clear": False,
            "reasons": {k: "More coverage" for k in options},
            **self.vote,
        }
        options.clear()
        return result

    def prepare(self):
        return reserve.prepare(
            self.start,
            self.drafts,
            blocks=[BLOCK],
            memory=ResearchMemory(agent_run.DATA, self.reader),
            decide=self.decide,
            check=self.probe,
        )

    def test_six_edits_keep_the_first_five_and_consult_memory_once(self):
        drafts = []

        def draft(task_id, history):
            self.drafts = agent_run.ada_pair(task_id, history)
            drafts.extend(self.drafts)
            return self.drafts

        result = agent_run.run(
            self.task.id,
            policy=agent.PROTECTED,
            draft=draft,
            reviewed_blocks=[BLOCK],
            memory=ResearchMemory(agent_run.DATA, self.reader),
            decide=self.decide,
        )
        self.assertEqual(
            self.events, ["recall", "reflect", "adapt", "filter", "review"]
        )
        self.assertEqual(
            [d["action"] for d in result["decisions"]], ["keep", "keep", "replace"]
        )
        self.assertEqual(len(drafts), 6)
        self.assertEqual(result["run"]["lock"]["invalid"], 0)
        self.assertEqual(
            [t["candidate"]["source"] for t in result["run"]["trials"][2:]],
            [d["source"] for d in drafts[:5]] + [self.sources[self.mode]],
        )

    def test_only_final_slot_is_contested(self):
        bank = self.prepare()
        self.assertEqual(self.events, ["recall", "reflect", "adapt", "filter"])
        self.assertEqual(bank.trace["action"], "keep")
        self.assertEqual(self.probe.call_count, 2)
        pair, decision = reserve.select(bank, self.end, self.drafts, decide=self.decide)
        self.assertEqual(
            self.events, ["recall", "reflect", "adapt", "filter", "review"]
        )
        self.assertIs(pair[0], self.drafts[0])
        self.assertEqual(pair[1]["source"], self.sources[self.mode])
        self.assertIn(pair[1]["grounding"]["paper"]["url"], pair[1]["hypothesis"])
        self.assertEqual(decision["winner"], self.mode)
        self.assertEqual(
            agent.program_key(pair[1]["source"]),
            decision["grounding"]["adaptation"]["program_key"],
        )

    def test_survivor_after_independent_filter(self):
        self.reject = {"fourier.direct"}
        self.mode = "fourier.residual"
        chosen, _ = reserve.select(
            self.prepare(), self.end, self.drafts, decide=self.decide
        )
        self.assertEqual(chosen[1]["source"], self.sources[self.mode])
        self.assertEqual(self.probe.call_count, 1)

    def test_no_injected_source_or_unreviewed_design(self):
        for changes in (
            {"source": "print(1)"},
            {"block": "unlisted"},
            {"target": "private"},
        ):
            self.design.update(changes)
            self.assertFalse(self.prepare().candidates)
            self.design.pop("source", None)
            self.design.update(block="harmonic", target="fixed_lead")
        self.probe.assert_not_called()

    def test_stale_and_tampered_candidates(self):
        bank = self.prepare()
        for changes in ({"through": 4}, {"problem": "other"}, {"programs": ["other"]}):
            with self.assertRaises(ValueError):
                reserve.select(
                    bank, dict(self.end, **changes), self.drafts, decide=self.decide
                )
        bank.candidates[self.mode]["source"] = "def build(task): return Damaged()"
        with self.assertRaises(ValueError):
            reserve.select(bank, self.end, self.drafts, decide=self.decide)

    def test_incomplete_vote_or_winning_backup(self):
        bank = self.prepare()
        for override in (
            {"order": ["C1", "C1"]},
            {"clear": "True"},
            {"reasons": {}},
            {},
        ):
            self.vote = override
            self.mode = "backup" if not override else "fourier.direct"
            pair, d = reserve.select(bank, self.end, self.drafts, decide=self.decide)
            self.assertEqual(pair, tuple(self.drafts))
            self.assertEqual(d["action"], "keep")

    def test_duplicate_pool_never_reaches_ranking(self):
        bank = self.prepare()
        self.end["programs"] = [
            *self.start["programs"],
            *(agent.program_key(x) for x in self.sources.values()),
        ]
        pair, _ = reserve.select(bank, self.end, self.drafts, decide=self.decide)
        self.assertEqual(pair, tuple(self.drafts))
        self.assertNotIn("review", self.events)


SET_BLOCK = reserve.ReviewedBlock(
    "pool",
    "location",
    "Combine the mean and maximum readings with a shared linear map.",
    """from torch import nn
import torch

class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = nn.Linear(2, 1)

    def forward(self, x):
        v = x[..., 2]
        return self.readout(torch.stack((v.mean(1), v.amax(1)), dim=-1))
""",
)


@skipUnless(HAS_ML, "Requires the CPU architecture environment")
class StableRankingTests(TestCase):
    def setUp(self):
        self.task = engine.TASKS["discovery.sets.peak-load"]
        self.state, _ = agent_run._state(challenge.start(self.task), ["incumbent"], [])
        self.drafts = [
            {
                "source": f"""from torch import nn
def build(task):
    class Base(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Linear(1,1)
        def forward(self,x):
            return self.scale(x[...,2].{op}(1,keepdim=True))
    return Base()
""",
                "idea": op,
                "hypothesis": "Test " + op,
            }
            for op in ("mean", "amax")
        ]
        self.final = dict(self.state, through=6, observations=[{}] * 4)
        self.calls = []

    def reader(self, p):
        if "directory" in p:
            self.calls.append("recall")
            for d in self.drafts:
                self.assertIn(d["hypothesis"], p["questions"]["q"])
            return {"q": ["pool"]}
        self.calls.append("reflect")
        note = p["cases"]["q"]["evidence"]["pool"]
        return {"q": {"use": ["pool"], "answer": note["idea"], "check": note["check"]}}

    def decide(self, p):
        stage = p["stage"]
        self.calls.append(stage)
        if stage == "adapt":
            self.assertIn("equal-weight blend", p["instructions"])
            return {
                "pool": {
                    "block": "location",
                    "target": "replaceable_backup",
                    "intent": "complement",
                    "change": "Mix the peak with the mean level",
                    "gap": "Peak bias",
                    "prediction": "Smaller absolute error",
                    "failure": "Oversmoothing",
                    "evidence": "Sensor levels can vary across readings.",
                }
            }
        if stage == "filter":
            self.assertEqual(set(p["candidates"]), {"pool.direct", "pool.blend"})
            self.blend = p["candidates"]["pool.blend"]["source"]
            return {
                k: {
                    "task_fit": True,
                    "plan_fit": True,
                    "mechanism_fit": True,
                    "reason": "Combines two symmetric reductions",
                }
                for k in p["candidates"]
            }
        self.assertEqual(stage, "review")
        self.assertEqual(p["initialization"].keys(), p["candidates"].keys())
        self.assertEqual(len(p["candidates"]), 3)
        self.assertEqual(
            {
                v
                for v in p["candidates"].values()
                if v in (d["source"] for d in self.drafts)
            },
            {self.drafts[1]["source"]},
        )
        self.assertNotIn("labels", p)
        order = sorted(p["candidates"], key=lambda k: p["candidates"][k] != self.blend)
        return {
            "order": order,
            "clear": True,
            "reasons": {k: "Compare peak bias" for k in order},
        }

    def prepare(self):
        return reserve.prepare(
            self.state,
            self.drafts,
            blocks=[SET_BLOCK],
            memory=ResearchMemory(agent_run.DATA, self.reader),
            decide=self.decide,
            check=partial(agent_run.probe, self.task),
            stable=True,
        )

    def test_rank_uses_blind_profiles_and_both_opening_plans(self):
        import torch

        bank = self.prepare()
        self.assertIn(self.drafts[1]["source"].strip(), self.blend)
        profile = partial(reserve.initialization_profile, self.task)
        before = torch.random.get_rng_state()
        pair, trace = reserve.select(
            bank, self.final, self.drafts, decide=self.decide, profile=profile
        )
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(self.calls, ["recall", "reflect", "adapt", "filter", "review"])
        self.assertEqual(pair[0], self.drafts[0])
        self.assertEqual(pair[1]["source"], self.blend)
        self.assertEqual(
            trace["grounding"]["adaptation"]["partner_key"],
            agent.program_key(self.drafts[1]["source"]),
        )
        net = engine.build(self.task, {"source": self.blend})
        x = engine.public_data(self.task.id, "train")[0][:8]
        self.assertTrue(torch.allclose(net(x), (net.base(x) + net.correction(x)) / 2))
        net(x).mean().backward()
        self.assertGreater(net.base.scale.weight.grad.abs().sum(), 0)
        self.assertGreater(net.correction.readout.weight.grad.abs().sum(), 0)

    def test_missing_or_failed_profile_preserves_independent_pair(self):
        bank = self.prepare()
        for fn in (None, Mock(side_effect=ValueError("invalid output"))):
            pair, trace = reserve.select(
                bank, self.final, self.drafts, decide=self.decide, profile=fn
            )
            self.assertEqual(tuple(self.drafts), pair)
            self.assertEqual(trace["action"], "keep")
        self.assertNotIn("review", self.calls)

    def test_language_profile_uses_logit_gaps(self):
        task = engine.TASKS["discovery.slm.letter-case"]
        source = """from torch import nn
def build(task):
    net=nn.Sequential(nn.Embedding(129,1),nn.Flatten(),nn.Linear(24,2))
    nn.init.zeros_(net[-1].weight)
    nn.init.constant_(net[-1].bias,2.5)
    return net
"""
        m = reserve.initialization_profile(task, source)
        self.assertEqual(m["peak_magnitude"], 0.0)
        self.assertEqual(m["rms_seed_sd"], 0.0)
        self.assertRaises(
            ValueError,
            reserve.initialization_profile,
            task,
            source.replace("24,2", "24,3"),
        )
