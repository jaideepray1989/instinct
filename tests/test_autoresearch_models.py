"""Fast architecture and data checks using public inputs and disposable test seeds."""

import math
import unittest
from collections import Counter
from importlib.util import find_spec
from itertools import combinations

HAS_ML = all(
    find_spec(name) is not None for name in ("torch", "numpy", "scipy", "sklearn")
)
if HAS_ML:
    import torch

    from benchmark.autoresearch import (
        engine,
        language,
        plateau_sequence,
        search,
        structured,
        vision,
    )


@unittest.skipUnless(
    HAS_ML, "Install benchmark/autoresearch/requirements.txt for model tests"
)
class ArchitectureModels(unittest.TestCase):
    def test_task_catalog(self):
        # Check source lists as well as the index so a duplicate ID cannot disappear silently.
        tasks = [t for module in engine.MODULES for t in module.TASKS]
        first = {t.id: t for t in tasks if t.suite == "search"}
        self.assertEqual(first, {k: t for k, (t, _) in engine.RETIRED.items()})
        tasks = [t for t in tasks if t.suite != "search"] + search.TASKS
        self.assertEqual(len(tasks), 240)
        self.assertEqual(len(engine.TASKS), len(tasks))
        self.assertEqual(set(engine.TASKS), set(engine.OWNERS))
        expected = {
            "diagnosis": {
                "slm": 8,
                "gr": 7,
                "dnn": 7,
                "tabular": 7,
                "temporal": 7,
                "sets": 7,
                "vision": 7,
            },
            "discovery": {
                "slm": 7,
                "gr": 7,
                "dnn": 7,
                "tabular": 7,
                "temporal": 7,
                "sets": 7,
                "vision": 8,
            },
            "interactions": {
                "slm": 8,
                "gr": 6,
                "dnn": 6,
                "tabular": 4,
                "temporal": 4,
                "sets": 4,
                "vision": 8,
            },
            "search": {
                "slm": 6,
                "gr": 3,
                "dnn": 3,
                "tabular": 2,
                "temporal": 1,
                "sets": 1,
                "vision": 4,
            },
            "transfer": {
                "slm": 14,
                "gr": 7,
                "dnn": 7,
                "tabular": 3,
                "temporal": 4,
                "sets": 4,
                "vision": 11,
            },
            "plateau": {
                "slm": 5,
                "gr": 5,
                "dnn": 5,
                "tabular": 3,
                "temporal": 4,
                "sets": 3,
                "vision": 5,
            },
        }
        for suite, counts in expected.items():
            self.assertEqual(
                Counter(t.family for t in tasks if t.suite == suite), counts
            )
        for t in tasks:
            with self.subTest(task=t.id):
                self.assertEqual(t.id, f"{t.suite}.{t.family}.{t.slug}")
                self.assertIs(engine.TASKS[t.id], t)
                self.assertIn(t.track, ("quality", "perf"))
                self.assertIn(t.metric, ("accuracy", "ndcg@10", "nll", "rmse"))
                self.assertTrue(
                    all(s.strip() for s in (t.problem, t.title, t.source, t.shift))
                )
                grid = list(t.grid())
                if t.suite == "discovery":
                    self.assertEqual(grid, [{}])
                elif t.suite == "interactions":
                    self.assertEqual([len(v) for v in t.choices.values()], [2, 2])
                    self.assertEqual(len(grid), 4)
                else:
                    self.assertGreaterEqual(len(grid), engine.BUDGET)
                self.assertEqual(
                    len(grid), len({tuple(sorted(c.items())) for c in grid})
                )
                self.assertEqual(grid[0], t.baseline)
                if t.policy.plateau:
                    self.assertGreaterEqual(len(grid), 108)
                    self.assertIn(t.metric, ("rmse", "ndcg@10", "nll"))

    def test_seeded_splits(self):
        for t in engine.TASKS.values():
            for split in ("train", "val", "test"):
                with self.subTest(task=t.id, split=split):
                    if t.policy.private and split == "test":
                        # Exercise the generator directly. No pack or evaluator seed is used.
                        with self.assertRaises(ValueError):
                            engine.public_data(t.id, split)
                        seed = 12345
                        x, y = engine.draw(t, split, seed)
                        other_x, _ = engine.draw(t, split, seed + 1)
                        self.assertFalse(torch.equal(x, other_x))
                    else:
                        seed = engine.public_seed(t, split)
                        x, y = engine.public_data(t.id, split)
                    # Bypass the public_data cache so this is an independent redraw.
                    again_x, again_y = engine.draw(t, split, seed)
                    self.assertTrue(torch.equal(x, again_x))
                    self.assertTrue(torch.equal(y, again_y))
                    self.assertEqual(x.device.type, "cpu")
                    self.assertEqual(y.device.type, "cpu")
                    self.assertEqual(len(x), len(y))
                    self.assertGreater(len(x), 0)
                    self.assertTrue(torch.isfinite(x).all())
                    self.assertTrue(torch.isfinite(y).all())
                    if t.metric != "rmse":
                        self.assertGreater(y.unique().numel(), 1)

    def test_real_data_partitions(self):
        for slug in ("cultivar", "progression", "panel-outage"):
            with self.subTest(task=slug):
                x, _, partitions = structured._real(slug)
                self.assertEqual(set(partitions), {"train", "val", "test"})
                self.assertEqual(
                    sorted(i for rows in partitions.values() for i in rows),
                    list(range(len(x))),
                )

        # Compare scans before any task-specific transformations, and source files
        # rather than individual byte contexts that could occur in multiple files.
        scans = vision._digit_splits()
        self.assertEqual(sum(len(x) for x, _ in scans.values()), 1797)
        sources = (
            {s: {image.tobytes() for image in x} for s, (x, _) in scans.items()},
            {
                s: set(language.FILES[s]) | set(modules)
                for s, modules in plateau_sequence.MODULES.items()
            },
        )
        for partitions in sources:
            self.assertEqual(set(partitions), {"train", "val", "test"})
            for a, b in combinations(partitions, 2):
                self.assertTrue(
                    partitions[a].isdisjoint(partitions[b]),
                    f"Overlap between {a} and {b}",
                )

    def test_simulated_search_calibration_and_private_draws(self):
        search = engine.TASKS["search.dnn.support-search"]
        paired = engine.TASKS["interactions.dnn.playbook-scale"]
        # Hold the random source fixed to isolate the shift in measurement scale.
        val, targets = engine.draw(search, "val", 217)
        test, labels = engine.draw(paired, "test", 217)
        self.assertTrue(torch.equal(targets, labels))
        self.assertEqual(labels.unique().tolist(), list(range(14)))
        self.assertEqual(tuple(test.shape), (512, 14, 5))
        self.assertTrue(torch.allclose(test[..., :3], 0.4 * val[..., :3]))
        self.assertTrue(torch.allclose(0.6 * test[..., 3:], val[..., 3:]))
        repeat, repeated_labels = engine.draw(paired, "test", 217)
        self.assertTrue(torch.equal(test, repeat))
        self.assertTrue(torch.equal(labels, repeated_labels))
        fresh, fresh_labels = engine.draw(paired, "test", 218)
        self.assertFalse(torch.equal(test, fresh))
        self.assertFalse(torch.equal(labels, fresh_labels))

    def test_new_search_labels_follow_the_stream(self):
        x, y = engine.public_data("search.slm.nesting", "train")
        decoys = 0
        for row, label in zip(x.tolist(), y.tolist(), strict=True):
            stack, last = [], None
            for token in row:
                if token < 3:
                    stack.append(token)
                    last = token
                elif token < 6:
                    self.assertEqual(stack.pop(), token - 3)
            self.assertEqual(stack[-1], label)
            decoys += last != label
        # Copying the most recent opening bracket is not enough.
        self.assertGreater(decoys / len(y), 0.4)

        x, y = engine.public_data("search.slm.alerts", "train")
        noisy = 0
        for row, label in zip(x.tolist(), y.tolist(), strict=True):
            state = {token % 6: token < 6 for token in row if token < 12}
            failing = [service for service, active in state.items() if active]
            self.assertEqual((len(state), len(failing)), (6, 1))
            noisy += failing != [label]
        self.assertAlmostEqual(noisy / len(y), 0.1, delta=0.02)

    def test_every_architecture(self):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(904)
            for t in engine.TASKS.values():
                features, labels = engine.public_data(t.id, "val")
                x, y = features[:5], labels[:5]
                expected_shape = None
                for config in t.grid():
                    with self.subTest(task=t.id, config=config):
                        net = engine.build(t, {"config": config}).eval()
                        size = engine.size(net)
                        self.assertLessEqual(sum(size), engine.MAX_PARAMETERS)
                        inputs = x.clone()
                        out = net(inputs)
                        self.assertTrue(torch.equal(inputs, x))
                        self.assertEqual(engine.size(net), size)
                        self.assertTrue(torch.isfinite(out).all())
                        self.assertTrue(math.isfinite(engine.metric(t, out, y)))
                        if expected_shape is None:
                            expected_shape = out.shape
                        self.assertEqual(out.shape, expected_shape)
                        if t.metric == "rmse":
                            self.assertEqual(out.shape, y.shape)
                        else:
                            self.assertGreater(out.shape[1], labels.max().item())
                        if t.family == "gr":
                            self.assertEqual(out.shape, (len(x), 64))
                            torch.testing.assert_close(
                                out.exp().sum(1), torch.ones(len(x))
                            )
                        if t.family == "sets":
                            torch.testing.assert_close(
                                net(x.flip(1)), out, rtol=1e-5, atol=1e-5
                            )

    def test_linear_code_search_settings_make_different_predictions(self):
        # Softmax ignores a constant shift, so centering would equal the raw scores.
        task = engine.TASKS["search.dnn.support-search"]
        x, _ = engine.public_data(task.id, "val")
        outputs = {}
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            for features in task.choices["features"]:
                torch.manual_seed(904)
                config = {"features": features, "width": "linear"}
                net = engine.build(task, {"config": config})
                outputs[features] = net(x).log_softmax(1)
        for a, b in combinations(outputs, 2):
            with self.subTest(pair=(a, b)):
                self.assertGreater((outputs[a] - outputs[b]).abs().mean().item(), 0.01)

    def test_reproducible_trainable_starters(self):
        with torch.random.fork_rng(devices=[]):
            for t in engine.TASKS.values():
                with self.subTest(task=t.id):
                    features, labels = engine.public_data(t.id, "train")
                    x, y = features[:8], labels[:8]
                    candidate = {"config": t.baseline}
                    torch.manual_seed(83)
                    net = engine.build(t, candidate).train()
                    prediction = net(x)
                    torch.manual_seed(83)
                    with torch.no_grad():
                        replay = engine.build(t, candidate).train()(x)
                    self.assertTrue(torch.equal(prediction, replay))
                    loss_fn = (
                        torch.nn.functional.mse_loss
                        if t.metric == "rmse"
                        else torch.nn.functional.cross_entropy
                    )
                    loss_fn(prediction, y).backward()
                    gradients = [p.grad for p in net.parameters() if p.grad is not None]
                    self.assertTrue(any(g.count_nonzero().item() for g in gradients))
                    self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
