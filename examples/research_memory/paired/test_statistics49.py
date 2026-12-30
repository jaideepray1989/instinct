from itertools import product
from unittest import TestCase, main

from scipy.stats import binomtest

from statistics49 import bootstrap, holm, mcnemar, sign_flip, summarize


class Inference(TestCase):
    def test_exact(self):
        for n in range(1, 24):
            for k in range(n + 1):
                self.assertAlmostEqual(mcnemar(k, n - k), binomtest(k, n).pvalue)
        self.assertEqual(mcnemar(0, 0), 1)
        self.assertEqual(mcnemar(7, 0), 0.015625)
        self.assertEqual(sign_flip([0, -1, 1, 0]), 1)
        values = [-2, 0, 3, 1, 3, -1, 2]
        p = sum(
            abs(sum(x * y for x, y in zip(s, values))) >= abs(sum(values))
            for s in product((-1, 1), repeat=len(values))
        ) / 2 ** len(values)
        self.assertEqual(sign_flip(values), p)

    def test_holm(self):
        rows = [{"p": p} for p in [0.05, 0.01, 0.011, 0.9]]
        holm(rows)
        self.assertEqual([r["p_holm"] for r in rows], [0.1, 0.04, 0.04, 0.9])

    def test_repeated_tasks(self):
        records = [
            {
                "task": str(i),
                "source": "Wine",
                "family": "tabular",
                "draw": str(d),
                "B": 0,
                "D": 1,
            }
            for i in range(4)
            for d in range(1, 4)
        ]
        r = summarize(records, "123", "DB")
        self.assertEqual(r["tasks"], 4)
        self.assertEqual(r["p"], 0.125)
        self.assertEqual(r["p_source"], 1)
        self.assertEqual((r["lo"], r["hi"]), (100, 100))
        self.assertEqual(bootstrap([0, 0, 0], 1), (0, 0))


if __name__ == "__main__":
    main()
