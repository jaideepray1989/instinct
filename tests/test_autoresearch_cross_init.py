"""Local DCN priors, using only synthetic inputs and no optimizer steps."""

from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from examples.researchers import agent, expanded_ranked
from examples.researchers import evidence_blocks as policy

BLOCK = "dx-cross-matrix"
STATE = {
    "problem": "Rank a slate against a query.",
    "family": "dnn",
    "input": [16, 8],
    "metric": "ndcg@10",
    "minimum_gain": 0.01,
    "through": 2,
    "leader": {
        "trial": 2,
        "score": 0.5,
        "source": "def build(task): return lambda x: x[..., 4]",
    },
    "observations": [],
    "tried": [],
    "stalls": 0,
}
DRAFTS = [
    {
        "idea": name,
        "hypothesis": "Try " + name,
        "source": f"def build(task): return {name}()",
    }
    for name in ("Lead", "Backup")
]


class CrossTests(TestCase):
    def prepare(self, initializer=None, *, enabled=True, retained=("dcn", BLOCK)):
        self.events = []

        def reader(q):
            if "questions" in q:
                self.events.append("recall")
                return {"q": ["dcn", BLOCK]}
            self.events.append("reflect")
            return {
                "q": {
                    "use": list(retained),
                    "answer": "Use crosses.",
                    "check": "Tie rows.",
                }
            }

        def decide(q):
            self.events.append(q["stage"])
            if q["stage"] == "adapt":
                self.assertEqual("initializers" in q, enabled)
                if enabled:
                    self.assertEqual(
                        set(q["initializers"][BLOCK]), {"alignment", "distance"}
                    )
                design = {
                    "block": BLOCK,
                    "target": "fixed_lead",
                    "intent": "complement",
                    "gap": "Missing crosses",
                    "evidence": "Four paired fields.",
                    "change": "Test a full cross with paired fields.",
                    "prediction": "Improve alignment",
                    "failure": "No useful correspondence",
                }
                if initializer is not None:
                    design["initializer"] = initializer
                return {"dcn": design}
            self.assertEqual(q["stage"], "filter")
            return {
                key: {
                    "task_fit": True,
                    "plan_fit": True,
                    "mechanism_fit": True,
                    "reason": "Paired fields.",
                }
                for key in q["candidates"]
            }

        with patch.object(policy, "probe", return_value={}):
            return policy.prepare(
                SimpleNamespace(family="dnn"),
                STATE,
                DRAFTS,
                memory=expanded_ranked.memory(reader),
                decide=decide,
                cross_initializers=enabled,
            ).candidates

    def test_opt_in_and_binding(self):
        old = self.prepare(enabled=False)
        self.assertNotIn("initializer", old["dcn.direct"]["plan"])
        keys = set()
        for name in ("distance", "alignment"):
            candidates = self.prepare(name)
            self.assertEqual(self.events, ["recall", "reflect", "adapt", "filter"])
            self.assertEqual(set(candidates), {"dcn.direct", "dcn.residual"})
            for key, item in candidates.items():
                proof = item["grounding"]
                self.assertEqual(proof["paper"]["card"], "dcn")
                self.assertEqual(proof["mechanism_record"]["id"], BLOCK)
                self.assertEqual(proof["adaptation"]["initializer"], name)
                self.assertEqual(item["plan"]["initializer"], name)
                digest = agent.program_key(item["source"])
                self.assertEqual(proof["adaptation"]["program_key"], digest)
                keys.add(digest)
                if name == "distance":
                    self.assertEqual(item["source"], old[key]["source"])
        self.assertEqual(len(keys), 4)

    def test_reject_unknown_or_unpinned_before_filtering(self):
        for choice in (None, "custom", ["distance"], True):
            self.assertFalse(self.prepare(choice))
            self.assertEqual(self.events[-1], "adapt")
        self.assertFalse(self.prepare("alignment", enabled=False))
        for keep in (["dcn"], [BLOCK]):
            self.assertFalse(self.prepare("alignment", retained=keep))
            self.assertEqual(self.events, ["recall", "reflect"])
        with patch.dict(policy.PINS, {BLOCK: "0" * 64}):
            self.assertFalse(self.prepare("alignment"))
            self.assertEqual(self.events, ["recall", "reflect"])

    @skipUnless(
        all(find_spec(k) for k in ("torch", "numpy", "scipy", "sklearn")),
        "Requires CPU benchmark dependencies",
    )
    def test_logits_equivariance_and_gradient(self):
        import torch

        from benchmark.autoresearch import engine

        x = torch.randn((3, 16, 8), generator=torch.Generator().manual_seed(42))
        x[..., :4] = x[:, :1, :4].clone()
        query, item = x.chunk(2, -1)
        priors = {
            "distance": -0.5 * (query - item).square().sum(-1),
            "alignment": (query * item).sum(-1),
        }
        for name, expected in priors.items():
            for mode, candidate in self.prepare(name).items():
                net = engine.build(None, candidate)
                logits = net(x)
                target = expected if mode == "dcn.direct" else x[..., 4]
                torch.testing.assert_close(logits, target)
                torch.testing.assert_close(net(x.flip(1)), logits.flip(1))
                centered = logits - logits.mean(1, keepdim=True)
                (grad,) = torch.autograd.grad(
                    centered[:, 0].sum(), net.correction.readout.weight
                )
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.abs().max().item(), 1e-6)
