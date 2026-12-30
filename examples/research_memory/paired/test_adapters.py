"""No private packs required. Use the existing public task starts."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

from benchmark.autoresearch import research
from core.memory.knowledge import Knowledge

import base
from adapters import Interactions, Plateau, get, menu, valid
from base import IDS, code, engine, initial, plateau
from execute import configuration


class Adapters(TestCase):
    def test_receipt_is_write_once(self):
        with TemporaryDirectory() as temp, patch.object(base, "ROOT", Path(temp)):
            base.write("seal.json", {"arm": "A"})
            base.write("seal.json", {"arm": "A"})
            with self.assertRaises(ValueError):
                base.write("seal.json", {"arm": "D"})
            self.assertEqual(base.read("seal.json"), {"arm": "A"})

    def test_plan(self):
        tasks = get("public/tasks.json")
        self.assertEqual(set(tasks), set(IDS))
        self.assertEqual(sum(k.startswith("P") for k in IDS), 21)
        self.assertEqual(len(IDS), 49)
        self.assertEqual(
            {t["family"] for t in tasks.values()},
            {"slm", "sets", "gr", "dnn", "tabular"},
        )
        for k, name in IDS.items():
            t = engine.TASKS[name]
            r = initial(k)
            if k.startswith("P"):
                plateau.check_prefix(r)
            else:
                self.assertEqual(len(r["trials"]), 1)
            for cfg in t.grid():
                self.assertEqual(configuration(t, code(t, cfg)), cfg)

    def test_reserves(self):
        t = get("public/tasks.json")["P01"]
        draft = get("decisions/draft1.json")["P01"]
        self.assertEqual([p for s, p in menu(t, draft, [])], draft[1:])
        for alternatives in [
            [["00000", "invalid"], draft[2]],
            [draft[0], draft[1]],
            [draft[2], draft[2]],
            [[t["history"][0][0], "tried"]],
        ]:
            slate = menu(t, draft, alternatives)
            self.assertEqual(slate[0], ("backup", draft[1]))
            self.assertEqual(len({p[0] for s, p in slate} | {draft[0][0]}), 4)
            self.assertTrue(all(valid(t, p[0]) for _, p in slate))
        with self.assertRaises(AssertionError):
            Plateau.last(None, t, [draft[0], draft[0]])

    def test_predictions(self):
        for k in [k for k in IDS if k.startswith("I")]:
            task = engine.TASKS[IDS[k]]
            r = initial(k)
            research.predict(
                r, "additive", "The direct paths may contribute independently."
            )
            with self.assertRaises(ValueError):
                research.predict(r, "synergy", "Post hoc switch.")
            for c, h in Interactions.schedule(task):
                r["trials"].append(
                    {"candidate": {"config": configuration(task, c)}, "hypothesis": h}
                )
            self.assertEqual(list(research.arms(task, r)), ["base", "B", "A", "AB"])
            r["trials"].pop()
            with self.assertRaises(ValueError):
                research.arms(task, r)

    def test_donors(self):
        p = get("kb/papers/cards.json")
        self.assertEqual(p, get("kb/combined/cards.json"))
        self.assertEqual(len(p), 49)
        self.assertEqual(get("kb/papers/comparisons.json"), [])
        kb = Knowledge.load("kb/combined")
        history = [kb.record(f"H{i:03d}") for i in range(1, 60)]
        self.assertTrue(all(x["donor"].startswith("search.") for x in history))
        self.assertEqual(len({x["donor"] for x in history}), 10)
        self.assertEqual(sum(len(x["pairs"]) for x in history), 92)


if __name__ == "__main__":
    main()
