"""The one planned contrast is over matched tasks, never edits or test refits."""

import json
from unittest import TestCase

from examples.researchers.results.replication import verify as replication


class PairedTest(TestCase):
    def test_signed_ranks(self):
        # Six concordant signs have probability 2/64, even with ties in magnitude.
        self.assertEqual(replication.signed_ranks([0, 1, 1, 1, 1, 1, 1])["p"], 2 / 64)
        self.assertEqual(replication.signed_ranks([0] * 14)["p"], 1)
        self.assertEqual(replication.signed_ranks([1, -1])["p"], 1)
        tied = replication.signed_ranks([0, -1, 2, 2])
        self.assertEqual(tied, {"positive": 5, "negative": 1, "nonzero": 3, "p": 0.5})
        with self.assertRaises(ValueError):
            replication.signed_ranks([0, float("nan")])

    def test_ndcg_guardrails(self):
        self.assertTrue(replication.compare([0.7] * 3, [0.6, 0.8, 0.9])[1])
        self.assertFalse(replication.compare([0.7] * 3, [0.7, 0.7, 0.9])[2])
        self.assertTrue(replication.compare([0.7] * 3, [0.705] * 3)[2])


class ReplicationTest(TestCase):
    def setUp(self):
        self.data = json.loads((replication.HERE / "measurements.json").read_text())

    def test_published(self):
        result = replication.verify()
        self.assertEqual(result["wins"] + result["ties"] + result["losses"], 14)
        self.assertEqual(result["nonzero"], 14 - result["ties"])

    def test_missing_or_duplicate_draw(self):
        with self.assertRaisesRegex(ValueError, "84 complete"):
            replication.verify_measurements(self.data[:-1])
        with self.assertRaisesRegex(ValueError, "84 complete"):
            replication.verify_measurements(self.data + self.data[:1])

    def test_wrong_fifth(self):
        self.data[1]["trials"][5]["program"] = "changed"
        with self.assertRaisesRegex(ValueError, "First five"):
            replication.verify_measurements(self.data)

    def test_wrong_panel(self):
        self.data[1]["packs"][0]["pack"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            replication.verify_measurements(self.data)

    def test_wrong_winner(self):
        self.data[0]["selected"] = (self.data[0]["selected"] + 1) % 7
        with self.assertRaisesRegex(ValueError, "winner"):
            replication.verify_measurements(self.data)

    def test_tampered_score(self):
        self.data[0]["points"] += 0.001
        with self.assertRaisesRegex(ValueError, "Score"):
            replication.verify_measurements(self.data)
