"""Source, budget and synthetic event checks for the implementation catalogue."""

from hashlib import sha256
from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from core.memory.expanded import ExpandedKnowledge
from core.memory.records import encode
from examples.researchers import expanded_ranked, grounding, planning, reserve
from examples.researchers.evidence_blocks import catalogue, events

ML = all(find_spec(k) for k in ("numpy", "torch", "scipy", "sklearn"))
if ML:
    import torch

    from benchmark.autoresearch import challenge, engine, study


def draft(i):
    return {
        "source": f"def build(task): return private_builder_{i}()",
        "idea": f"Plan {i}",
        "hypothesis": f"Try feature {i}.",
    }


def proposal(block):
    return {
        "block": block,
        "target": "fixed_lead",
        "intent": "complement",
        "change": "Shift dwell to the next page.",
        "gap": "Unmodeled transitions.",
        "prediction": "Higher NDCG",
        "failure": "Unrelated clicks.",
        "evidence": "A chronological history of twelve visits.",
    }


class CatalogueTests(TestCase):
    def test_queries_disclose_the_supported_pairs_and_both_plans_only(self):
        root = expanded_ranked.DATA
        kb = ExpandedKnowledge.load(
            root,
            supplement=root / "literature.json",
            mechanisms=root / "mechanisms.json",
        )
        independent = dict(zip(planning.ROLES, [draft(1), draft(2)], strict=True))
        for family, shape in (("dnn", [16, 8]), ("gr", [12, 20])):
            state = {
                "family": family,
                "metric": "ndcg@10",
                "input": shape,
                "problem": "Rank.",
                "leader": dict(draft(0), trial=2, score=0.12345),
                "observations": [],
            }
            query = catalogue.question(state, independent)
            options = catalogue.blocks(state)
            cards = sorted({b.card for b in options})
            lines = []
            for b in options:
                record = kb.record(b.name)
                self.assertEqual(
                    (record["kind"], record["family"]), ("mechanism", family)
                )
                for note, pin in (
                    (record, catalogue.CATALOGUE_PINS[b.name]),
                    (kb.record(b.card), grounding.PAPERS[b.card]),
                ):
                    self.assertEqual(sha256(encode(note).encode()).hexdigest(), pin)
                lines.append(f"{b.card} + {b.name} | {b.description}")
            self.assertEqual(len(set(lines)), len(options))
            self.assertTrue(
                query.endswith(
                    "\n".join([*lines, planning.question(state, independent, cards)])
                )
            )
            for v in independent.values():
                self.assertIn(v["hypothesis"], query)
            for private in ("private_builder", "0.12345", "class Correction"):
                self.assertNotIn(private, query)
        with self.assertRaises(ValueError):
            catalogue.blocks(dict(state, input=[16, 8]))

    def test_require_both_sources_and_one_fully_specified_operator(self):
        state = {
            "family": "dnn",
            "metric": "ndcg@10",
            "input": [16, 8],
            "problem": "Rank.",
            "leader": dict(draft(0), trial=2, score=0.5),
            "observations": [],
            "through": 2,
            "stalls": 0,
            "tried": [],
            "minimum_gain": 0.005,
        }
        ids = ["dcn", "dx-cross-matrix", "deepsets", "ds-deepset-center"]

        def reader(packet):
            if "questions" in packet:
                return {"q": ids}
            return {
                "q": {
                    "use": keep,
                    "answer": "Compare geometry.",
                    "check": "Change one axis.",
                }
            }

        def decide(packet):
            self.assertEqual(packet["stage"], "adapt")
            calls.append("adapt")
            return reply

        kwargs = {"memory": expanded_ranked.memory(reader), "decide": decide}
        for keep, reply, expected in [
            (ids[:1], {}, []),
            (ids[1:2], {}, []),
            (ids, {"dcn": proposal(ids[1]), "deepsets": proposal(ids[3])}, ["adapt"]),
            (ids, {"dcn": dict(proposal(ids[1]), source="untrusted")}, ["adapt"]),
        ]:
            calls = []
            with patch.object(catalogue, "probe") as probe:
                bank = catalogue.prepare(
                    SimpleNamespace(family="dnn"), state, [draft(1), draft(2)], **kwargs
                )
                self.assertFalse(bank.candidates)
                probe.assert_not_called()
                self.assertEqual(calls, expected)


@skipUnless(ML, "Requires CPU architecture dependencies")
class EventTests(TestCase):
    def setUp(self):
        self.task = SimpleNamespace(id="fixture", family="gr")
        self.blocks = {b.name: b for b in events.BLOCKS}
        self.x = torch.zeros(1, 12, 20)
        for i in range(12):
            self.x[0, i, i % 8] = 1
            self.x[0, i, 8 + i // 8] = 1

    def model(self, name):
        src = reserve.compose({"family": "gr"}, self.blocks[name], "direct")
        return engine.build(self.task, {"source": src}).eval()

    def test_history_masks_and_destination_alignment(self):
        x = self.x
        x[0, 2, 16] = 4
        lag = self.model("gh-left-padding")
        self.assertEqual(lag(x).argmax().item(), 3 * 8)
        x[0, -1, 16] = 10
        self.assertEqual(lag(x).argmax().item(), 3 * 8)
        earlier = self.model("gh-attention-event-bias")
        self.assertEqual(earlier.correction(x)[0, 3 * 8 + 1].item(), 0)
        recent = self.model("gh-right-aligned")
        torch.testing.assert_close(recent(x)[:, 3 * 8 + 1], recent(x).amax(-1))

    def test_separate_heads_can_select_an_unobserved_pair(self):
        self.x[0, 4, 17] = 4
        self.x[0, 10, 16] = 4
        actual = self.model("gh-multi-query-pool")(self.x)
        self.assertEqual(actual.argmax().item(), 4 * 8 + 1)

    def test_every_head_is_equivariant_to_independent_id_renaming(self):
        x = self.x.repeat(3, 1, 1)
        x[..., 16:] = torch.randn(
            (3, 12, 4), generator=torch.Generator().manual_seed(8)
        )
        a, b = torch.arange(8).flip(0), torch.arange(8).roll(3)
        renamed = torch.cat((x[..., a], x[..., 8 + b], x[..., 16:]), -1)
        for name in self.blocks:
            with self.subTest(block=name):
                model = self.model(name)
                result = model(x)
                torch.testing.assert_close(result.exp().sum(-1), torch.ones(3))
                torch.testing.assert_close(
                    model(renamed), result.view(3, 8, 8)[:, a][:, :, b].flatten(1)
                )

    def test_both_arms_protect_five_edits_and_rank_before_the_last_pair(self):
        task = engine.TASKS["discovery.gr.follow-through"]
        fixture = challenge.start(task)["trials"][1]["validation"]
        key = "gh-left-padding"

        def reader(packet):
            ids = ["pointer", key]
            if "questions" in packet:
                return {"q": ids}
            return {
                "q": {
                    "use": ids,
                    "answer": "Align visits.",
                    "check": "Compare no shift.",
                }
            }

        def author(state, plans):
            return {
                "target": "fixed_lead",
                "hypothesis": "Compare a causal shift.",
                "source": self.blocks[key].source,
                "evidence": "Twelve visits.",
            }

        def decide(p):
            if p["stage"] == "adapt":
                return {"pointer": proposal(key)}
            if p["stage"] == "screen":
                return {k: [True, "Aligned visits."] for k in p["options"]}
            if p["stage"] == "filter":
                return {
                    k: {
                        "task_fit": True,
                        "plan_fit": True,
                        "mechanism_fit": True,
                        "reason": "Aligned visits.",
                    }
                    for k in p["candidates"]
                }
            self.assertEqual(p["stage"], "review")
            self.assertEqual(fit.call_count, 4)
            options = p["candidates"]
            self.assertEqual(len(options), 3)
            self.assertEqual(p["fixed_lead"], draft(5)["source"])
            direct = reserve.compose({"family": "gr"}, self.blocks[key], "direct")
            return {
                "order": sorted(options, key=lambda k: options[k] != direct),
                "clear": True,
                "reasons": {k: "Synthetic comparison." for k in options},
            }

        def plans(task_id, history):
            return [draft(len(history)), draft(len(history) + 1)]

        for kwargs in (
            {"memory": expanded_ranked.memory(reader)},
            {"independent": author},
        ):
            with (
                self.subTest(source=next(iter(kwargs))),
                patch.object(study, "evaluate", return_value=fixture) as fit,
            ):
                result = catalogue.run(task.id, draft=plans, decide=decide, **kwargs)
                rows = result["run"]["trials"][2:]
                self.assertEqual(fit.call_count, 6)
                self.assertEqual(
                    [row["candidate"]["source"] for row in rows[:5]],
                    [draft(i)["source"] for i in range(1, 6)],
                )
                self.assertEqual(
                    rows[-1]["candidate"]["source"],
                    reserve.compose({"family": "gr"}, self.blocks[key], "direct"),
                )
                study.check_lock(result["run"])
