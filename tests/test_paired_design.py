"""Check design arithmetic against full sign enumeration and measured menu bounds."""

from fractions import Fraction
from itertools import product
from statistics import mean
from unittest import TestCase

from examples.researchers import paired_design as design
from examples.researchers.results.rank_layers import opportunity, verify


def brute_positive(n, q):
    """Compute tails from the signed sum, independently of the convolution."""
    outcomes = []
    for signs in product((-1, 1), repeat=n):
        rank = sum(r * s for r, s in enumerate(signs, 1))
        wins = signs.count(1)
        outcomes.append((rank, q**wins * (1 - q) ** (n - wins)))
    return sum(
        weight
        for rank, weight in outcomes
        if rank > 0 and 20 * sum(abs(r) >= rank for r, _ in outcomes) < len(outcomes)
    )


class PlanningTest(TestCase):
    def test_exact_weights(self):
        for q in (Fraction(1, 2), Fraction(3, 4), Fraction(4, 5)):
            curve = design.conditional(10, q)
            for n in range(11):
                self.assertEqual(curve[n], brute_positive(n, q))

    def test_boundaries(self):
        self.assertEqual(design.conditional(6, 1), [0] * 6 + [1])
        self.assertEqual(design.conditional(8, 0), [0] * 9)
        curve = design.conditional(14, "0.75")
        self.assertEqual(design.sensitivity(curve, 14, 1), 0)
        self.assertEqual(design.sensitivity(curve, 14, 0), curve[14])
        self.assertEqual(design.sensitivity(curve, 6, "0.5"), Fraction(3, 8) ** 6)
        self.assertAlmostEqual(
            float(design.sensitivity(curve, 14, "0.5")), 0.17289789568462766
        )

    def test_invalid_design(self):
        for n in (-1, 1.5, True, 201):
            with self.assertRaises(ValueError):
                design.conditional(n, "0.6")
        for q in (-0.1, 2, "nan"):
            with self.assertRaises(ValueError):
                design.conditional(4, q)
        with self.assertRaises(ValueError):
            design.sensitivity([0], 1, 0.5)

    def test_directional_null(self):
        # The two-sided threshold splits evenly under the symmetric null.
        self.assertTrue(all(x < Fraction(1, 40) for x in design.conditional(60, "1/2")))


class OpportunityTests(TestCase):
    def test_extrema_over_all_three_draws(self):
        options = verify.load("options")
        results = opportunity.calculate()
        self.assertEqual(len(results["draw_bounds"]), 84)
        self.assertEqual(len(results["task_bounds"]), 28)
        self.assertEqual(len(results["menu_bounds"]), 18)
        for item in results["task_bounds"]:
            group = [
                [
                    float(row["retained"])
                    for row in options
                    if row["task"] == item["task"]
                    and row["arm"] == item["arm"]
                    and row["draw"] == draw
                ]
                for draw in "123"
            ]
            means = [mean(group) for group in product(*group)]
            self.assertEqual(item["best"], max(means))
            self.assertEqual(item["floor"], min(means))
            self.assertAlmostEqual(
                item["actual_gap"], item["menu_gap"] + item["voter_gap"]
            )
            self.assertGreaterEqual(item["best"], item["vote"])

    def test_original_results_reproduced(self):
        table = opportunity.calculate()["menu_bounds"]
        original = verify.load("summary")
        for row in table:
            selected = {s["arm"]: s for s in original if s["group"] == row["family"]}
            field = "vote" if row["comparison"] == "actual_gap" else "ceiling"
            control = "ceiling" if row["comparison"] == "menu_gap" else "vote"
            gap = float(selected[row["arm"]][field]) - float(selected["N"][control])
            self.assertAlmostEqual(row["delta"], gap)
        x = next(
            row
            for row in table
            if row["arm"] == "X"
            and row["family"] == "all"
            and row["comparison"] == "menu_gap"
        )
        self.assertEqual(
            [x[k] for k in ("task_wins", "task_ties", "task_losses")], [5, 4, 5]
        )
        self.assertEqual(opportunity.counts([-1e-16, 1e-16, 0, 1, -1]), (1, 3, 1))

    def test_incomplete_panel(self):
        rows = opportunity.calculate()["draw_bounds"]
        with self.assertRaisesRegex(ValueError, "Incomplete draws"):
            opportunity.aggregate(rows[1:])
