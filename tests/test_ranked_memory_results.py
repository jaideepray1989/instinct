"""Guard the public ranked memory table without running or importing models."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.researchers.results.ranked_memory import summarize


class RankedMemoryResults(unittest.TestCase):
    def test_published_totals_and_task_weighting(self):
        groups = summarize.read_tasks()
        self.assertEqual(len(groups), 35)
        self.assertEqual({len(g) for g in groups.values()}, {2, 3, 5})
        report = " ".join(summarize.summarize(groups).split())
        for result in (
            "53/73 memory, 29/34 ranked memory picks",
            "34/73 memory, 3/35 plain",
            "26/37/10",
            "Plain Max 35 10.266",
            "Uniform memory 35 15.717 20/10/5",
            "Ranked memory 35 16.371 18/13/4",
            "89.3%",
        ):
            self.assertIn(result, report)

    def test_normalized_load_example(self):
        group = summarize.read_tasks()["discovery.tabular.normalized-load"]
        self.assertEqual(
            [
                (
                    r["option"],
                    round(float(r["validation"]), 5),
                    int(r["selected_edit"]),
                    round(float(r["points"]), 2),
                )
                for r in group
            ],
            [
                ("film.direct", 0.03554, 6, 54.24),
                ("film.residual", 0.05012, 6, 27.72),
                ("backup", 0.08557, 0, 0.0),
            ],
        )

    def test_bad_archive_is_rejected(self):
        with summarize.ARCHIVE.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        backup = next(r for r in rows if r["option"] == "backup")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "options.csv"
            for key, value in (("points", "nan"), ("option", "missing"), ("rank", "0")):
                with self.subTest(field=key):
                    with path.open("w", encoding="utf-8", newline="") as file:
                        writer = csv.DictWriter(file, list(backup))
                        writer.writeheader()
                        writer.writerows(
                            {**r, key: value} if r is backup else r for r in rows
                        )
                    with self.assertRaises(ValueError):
                        summarize.read_tasks(path)
