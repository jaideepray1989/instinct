"""Recompute the trial choices, sample sizes and primary comparison offline."""
import csv
import unittest

import numpy as np

import analyze
from design import ARMS, DOMAINS, FAMILIES, OUT, REFIT, SCREEN, TASKS, allocation, read, sha
from lock import LOCK, validate
from provision import brief


class PairedStudy(unittest.TestCase):
    def test_packets(self):
        for arm in ARMS:
            text = (OUT/f"{arm}.md").read_text()
            self.assertEqual(brief(arm), text)
            advice, outcomes = text.split("# Auxiliary validation NDCG@10")
            self.assertEqual(len(advice.strip().split("\n\n")[2:]), 8)
            self.assertEqual(outcomes.count(" vs "), 12)
            self.assertEqual(advice.count("\npatio/"), 8 if arm=="expanded" else 0)

    def test_assignment_and_selection(self):
        self.assertTrue(set(SCREEN).isdisjoint(REFIT))
        selected = validate()
        rows = analyze.validation()
        self.assertEqual(rows.size, 756)
        np.testing.assert_array_equal(rows[0,...,0], rows[1,...,0])
        self.assertTrue((rows >= 0).all())
        for pair,seed in enumerate(SCREEN, start=1):
            labs = {v["arm"]: n for n,v in allocation().items()
                    if v["seed"]==seed and v["pair"]==pair}
            self.assertEqual(set(labs), set(ARMS))
            for arm,name in labs.items():
                for i,task in enumerate(TASKS):
                    scores = rows[ARMS.index(arm),pair-1].reshape(len(TASKS),7)[i]
                    self.assertEqual(selected[name][task],
                                     [int(scores[:4].argmax()),int(scores.argmax())])
        report = read(OUT/"audit.json")["validation"]
        self.assertEqual(report, dict(records=rows.size, max_abs_error=0., lock_sha256=sha(LOCK)))

    def test_metric_and_sign_flip(self):
        values, metrics = analyze.metrics(np.array([0, 1, 2, 5]), np.array([1, 1, 1, 2]))
        np.testing.assert_allclose(values, [0, 1, 1/np.log2(3), 1.5/(1+1/np.log2(3))])
        np.testing.assert_allclose(metrics[1:], [.75,.75])
        self.assertEqual(analyze.sign_flip(np.ones(9)), 2/512)
        self.assertEqual(analyze.sign_flip(np.zeros(9)), 1)

    def test_published_estimates(self):
        # Independently decode each rank by bit mask and reduce over users, then tasks.
        totals = {n:[] for n in allocation()}
        inputs = read(OUT/"input_hashes.json")
        for d in DOMAINS:
            previous = None
            for seed in REFIT:
                path = OUT/f"hits-{d}-{seed}.npz"
                with np.load(path) as archive:
                    counts = archive["counts"]
                    self.assertEqual(len(counts), inputs[d]["users"])
                    self.assertTrue((counts>0).all())
                    if previous is not None:
                        np.testing.assert_array_equal(previous,counts)
                    previous = counts
                    ideal = sum((counts>=k)/np.log2(1+k) for k in range(1,11))
                    for name in totals:
                        for f in FAMILIES:
                            bits = archive[f"{f}/{name}/6"]
                            self.assertTrue((bits < 1024).all())
                            dcg = sum(((bits & (1<<k)) != 0)/np.log2(2+k) for k in range(10))
                            self.assertTrue((dcg<=ideal+1e-12).all())
                            totals[name].append((dcg/ideal).mean())
        expected = read(OUT/"summary.json")
        by_pair = np.zeros((2, len(SCREEN)))
        for lab, info in allocation().items():
            by_pair[ARMS.index(info["arm"]),info["pair"]-1] = np.mean(totals[lab])
        with (OUT/"pairs.csv").open() as fp:
            records = [r for r in csv.DictReader(fp) if r["metric"]=="test6"]
        self.assertEqual(len(records), len(SCREEN))
        for i, arm in enumerate(ARMS):
            np.testing.assert_allclose(by_pair[i],[float(r[arm]) for r in records],atol=1e-13,rtol=0)
            self.assertAlmostEqual(by_pair[i].mean(),expected["test6"][arm])
        self.assertAlmostEqual((by_pair[1]-by_pair[0]).mean(),expected["test6"]["delta"])
        recomputed,_ = analyze.summarize()
        for k, v in expected.items():
            if k in ("domain", "family", "by_task"):
                for task in v:
                    for metric in v[task]:
                        np.testing.assert_allclose(recomputed[k][task][metric],v[task][metric],atol=1e-12)
            elif isinstance(v,dict):
                for metric in v:
                    np.testing.assert_allclose(recomputed[k][metric],v[metric],atol=1e-12)
            else:
                np.testing.assert_allclose(recomputed[k],v,atol=1e-12)

    def test_behavior_counts(self):
        with (OUT/"behavior.csv").open() as fp:
            rows = list(csv.DictReader(fp))
        self.assertEqual(len(rows), 2*len(TASKS)*len(allocation()))
        for arm, stages in read(OUT/"behavior.json").items():
            labs = [n for n,v in allocation().items() if v["arm"]==arm]
            for stage, fields in stages.items():
                by_lab = [[r for r in rows if r["session"]==lab and r["stage"]==stage] for lab in labs]
                for entries in by_lab:
                    self.assertEqual({r["task"] for r in entries},set(TASKS))
                for name, count in fields.items():
                    self.assertEqual(count,sum(all(int(r[name]) for r in group) for group in by_lab))


if __name__=="__main__":
    unittest.main()
