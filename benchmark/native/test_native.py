import csv
import gzip
import json
from pathlib import Path
import unittest

import numpy as np

from analyze import OUT, decode, sign_flip, lines, inputs, heldout


class NativeStudy(unittest.TestCase):
    def test_count_and_discount(self):
        # One first-place hit, one second-place hit among two positives, one miss.
        masks = np.asarray([1, 2, 0], dtype="<u2")
        ndcg, recall, hit = decode(masks, np.array([1, 2, 15]))
        np.testing.assert_allclose(ndcg, [1, 1/(1+np.log2(3)), 0])
        np.testing.assert_allclose(recall, [1, .5, 0])
        np.testing.assert_array_equal(hit, [1, 1, 0])

    def test_exact_support(self):
        self.assertEqual(sign_flip(np.ones(5)), 2/32)
        self.assertEqual(sign_flip(np.zeros(5)), 1)
        self.assertEqual(sign_flip(np.array([1,-1,1,-1,0])), 1)

    def test_outcome_graph(self):
        import sys
        sys.path.insert(0, str(Path.cwd().parents[1]))
        from modelgrove.graph import validate, digest
        graph = json.loads((OUT/"outcome_graph.json").read_text())
        validate(graph)
        self.assertEqual(len(graph["evidence"]), 48)
        rows = (OUT/"pilot.csv").read_text().splitlines()
        self.assertEqual(len(rows), 163)
        for item in graph["evidence"].values():
            self.assertEqual(len(item["spans"]), 6)
            for span in item["spans"]:
                self.assertEqual(digest(rows[span["first"]-1].encode()), span["span_sha256"])

    @unittest.skipUnless((OUT/"selection.json").exists(), "Before lock")
    def test_frozen_selection(self):
        lock, arms, val, cpu = inputs()
        self.assertEqual(val.shape, (4, 5, 9, 20))
        self.assertEqual(len(lock["choices"]), 180)
        self.assertEqual(len(lines("validation.jsonl.gz")), 3600)
        self.assertTrue((cpu[val>=0] <= 4.).all())
        self.assertTrue((cpu > 0).all())
        self.assertTrue((val[..., 0] >= 0).all())

    @unittest.skipUnless((OUT/"refits.jsonl.gz").exists(), "Before refit")
    def test_heldout_ranks(self):
        lock, arms, _, _ = inputs()
        test, users = heldout(lock, arms)
        self.assertEqual(len(lines("refits.jsonl.gz")), 945)
        self.assertEqual(test.shape, (5,5,9,5,3))
        self.assertEqual(sum(v.shape[-1] for v in users.values()), 6542)
        self.assertFalse({r["seed"] for r in lines("validation.jsonl.gz")} &
                         {r["seed"] for r in lines("refits.jsonl.gz")})

    @unittest.skipUnless((OUT/"cases.json.gz").exists(), "Before case export")
    def test_cases(self):
        import sys
        sys.path.insert(0, str(Path.cwd().parents[1]))
        from modelgrove.graph import validate, verify
        graph = json.loads(gzip.decompress((OUT/"cases.json.gz").read_bytes()))
        validate(graph)
        verify(graph, ".")
        self.assertEqual([len(graph[k]) for k in ("l1","l2","evidence")], [9,36,180])
        self.assertNotIn("test", next(csv.reader((OUT/"cases.csv").read_text().splitlines())))

    @unittest.skipUnless((OUT/"cpu_selection.json").exists(), "Before common budget lock")
    def test_cpu_choices(self):
        from cpu_select import cutoffs
        picks = cutoffs()
        self.assertEqual(picks, json.loads((OUT/"cpu_selection.json").read_text()))
        self.assertTrue(all(r["used"] <= r["seconds"]+1e-6 for r in picks.values()))

    @unittest.skipUnless((OUT/"replay.csv").exists(), "Before validation replay")
    def test_submitted_programs(self):
        with (OUT/"replay.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 180)
        self.assertTrue(all(abs(float(x["delta"])) < 1e-8 and int(x["losses_match"]) for x in rows))


if __name__ == "__main__":
    unittest.main()
