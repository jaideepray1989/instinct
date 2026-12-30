"""Exercise the early mechanism grammar and validation-only decisions."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless

from examples.researchers import early_blocks as early
from examples.researchers import reserve, signal_blocks


def row(trial, left, right):
    return {
        "trial": trial,
        "eligible": True,
        "validation": {
            "parameters": 3,
            "buffers": 0,
            "fits": [{"seed": 1, "score": left}, {"seed": 2, "score": right}],
        },
    }


class EarlyTests(TestCase):
    def test_each_task_has_two_by_three_choices(self):
        for t in signal_blocks.BLOCKS:
            bank = early.variants(t)
            blocks = [b for options in bank.values() for b in options.values()]
            self.assertEqual(len({b.source for b in blocks}), 6)
            self.assertEqual(len({b.name for b in blocks}), 6)
            self.assertEqual(
                {b.card for b in blocks}, {signal_blocks.BLOCKS[t][0].card}
            )

    def test_agreement_changes_next_pair(self):
        a = (None, [0, 0])
        b = (("core", "balanced"), [0.02, 0.01])
        c = (("core", "balanced"), [0.02, -0.01])
        self.assertEqual(
            early.schedule("core", [a, b], 0.005)[:2],
            [("context", "balanced"), ("core", "tight")],
        )
        self.assertEqual(
            early.schedule("core", [a, c], 0.005)[:2],
            [("context", "balanced"), ("core", "flexible")],
        )
        with self.assertRaises(ValueError):
            early.schedule("core", [a], 0.005)

    def test_simple_shortlist_and_fallback(self):
        rows = [row(i, 0.5, 0.5) for i in range(1, 9)]
        keys = [None, ("core", "tight"), ("core", "balanced"), None, None, None]
        self.assertEqual(early.shortlist(rows, keys, 0.005)["selected"], 2)
        rows[2] = row(3, 0.7, 0.498)
        rows[3] = row(4, 0.51, 0.51)
        rows[4] = row(5, 0.513, 0.514)
        self.assertEqual(early.shortlist(rows, keys, 0.005)["selected"], 4)
        rows[4] = row(5, 0.53, 0.53)
        self.assertEqual(early.shortlist(rows, keys, 0.005)["selected"], 5)

    @skipUnless(
        all(find_spec(k) for k in ("numpy", "scipy", "torch", "sklearn")),
        "Requires the CPU benchmark environment",
    )
    def test_every_unfitted_implementation(self):
        from benchmark.autoresearch import challenge, engine
        from examples.researchers import agent_run

        for t in signal_blocks.BLOCKS:
            task = engine.TASKS[t]
            state = agent_run._state(challenge.start(task), ["incumbent"], [])[0]
            for menu in early.variants(t).values():
                for b in menu.values():
                    with self.subTest(t=t, b=b.name):
                        agent_run.probe(task, reserve.compose(state, b, "direct"))
