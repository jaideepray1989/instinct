"""Check the boundary between public CPU fits and archived Discovery scores."""

import io
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from unittest import mock

HAS_ML = all(find_spec(name) for name in ("torch", "numpy", "sklearn", "scipy"))
if HAS_ML:
    from examples import architecture_example as example


@unittest.skipUnless(HAS_ML, "Requires the CPU architecture environment")
class ArchitectureExample(unittest.TestCase):
    def output(self, *args):
        stream = io.StringIO()
        with redirect_stdout(stream):
            example.main(args)
        return stream.getvalue()

    def test_replay_and_inspection_do_not_execute_models(self):
        with mock.patch.object(example.engine, "build", side_effect=AssertionError):
            report = self.output()
            sources = self.output("--source")
        self.assertIn("Independent proposal B", report)
        self.assertIn("points=-8.77  confirmed=False  supported=False", report)
        self.assertIn("Expanded proposal F", report)
        self.assertIn("points=+28.71  confirmed=True  supported=True", report)
        self.assertEqual(report.count("3/3"), 2)
        self.assertEqual(sources.count("def build(task)"), 4)
        self.assertIn("self.demand(stats[:, 0]) * self.capacity(inv)", sources)

    def test_training_uses_only_public_data_and_both_validation_seeds(self):
        engine = example.engine
        with (
            mock.patch.object(
                example.discovery_report, "verified", side_effect=AssertionError
            ),
            mock.patch.object(engine, "evaluate", wraps=engine.evaluate) as evaluate,
        ):
            report = self.output("--train")
        self.assertNotIn("Pack", report)
        self.assertEqual(evaluate.call_count, 4)
        for call in evaluate.call_args_list:
            task, _, seeds, split = call.args
            self.assertEqual(task.id, example.TASK)
            self.assertEqual(seeds, engine.VALIDATION)
            self.assertIs(split, engine.public_data(example.TASK, "val"))
        rows = [line.split() for line in report.splitlines()[2:]]
        self.assertEqual([row[0] for row in rows], ["Incumbent", "A", "B", "F"])
        self.assertEqual([int(row[1]) for row in rows], [1197, 1561, 5857, 1637])
        self.assertLess(float(rows[-1][-1]), 0.97 * float(rows[0][-1]))

    def test_training_rejects_changed_sources_before_fitting(self):
        with (
            mock.patch.object(example, "REVIEWED", "changed"),
            mock.patch.object(example.engine, "evaluate", side_effect=AssertionError),
            self.assertRaisesRegex(ValueError, "reviewed example"),
        ):
            self.output("--train")


if __name__ == "__main__":
    unittest.main()
