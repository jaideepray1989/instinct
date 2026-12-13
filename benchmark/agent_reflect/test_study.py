"""Reproduce the packet integrations and independently reduce held-out hit masks."""
import csv
import gzip
import json
import unittest

import numpy as np

from design import ARMS, DOMAINS, FAMILIES, OUT, REFIT, SCREEN, TASKS, allocation, read, sha
from lock import ARCHIVE, LOCK, PROGRAMS, validate
from review import resolve
import analyze


def reviews():
    with gzip.open(OUT/"decisions.json.gz", "rt") as fp:
        return json.load(fp)


class Study(unittest.TestCase):
    def test_matching_and_budget(self):
        chosen = validate()
        val = analyze.validation()
        self.assertEqual(val.size,756)
        np.testing.assert_array_equal(val[0,...,0],val[1,...,0])
        self.assertTrue(set(SCREEN).isdisjoint(REFIT))
        self.assertEqual(ARMS, ("no_kb", "reflect"))
        self.assertEqual(set(analyze.assignments().values()),
                         {(a,i) for i in range(9) for a in range(2)})
        for n,(a,i) in analyze.assignments().items():
            for q,cell in enumerate(TASKS):
                scores = val[a,i].reshape(6,7)[q]
                self.assertEqual(chosen[n][cell],[scores[:4].argmax(),scores.argmax()])
        report = read(OUT/"audit.json")["validation"]
        self.assertEqual(report,dict(records=val.size,max_abs_error=0.,lock_sha256=sha(LOCK)))

    def test_agent_choices(self):
        history = reviews()
        with gzip.open(ARCHIVE,"rt") as fp:
            rows = list(map(json.loads,fp))
        for n,info in allocation().items():
            first = record = None
            for wave,entry in enumerate(history[n],1):
                plan = read(PROGRAMS/n/f"plan{wave}.json")
                brief, selections = resolve(n,wave,plan,first,record)
                self.assertEqual(entry,dict(brief=brief,decisions=selections))
                self.assertEqual(set(selections),set(TASKS))
                if info["arm"]=="no_kb":
                    self.assertTrue(brief.startswith("Plan independently"))
                    self.assertTrue(all("packet_id" not in d for d in selections.values()))
                else:
                    self.assertTrue(all(d["source"]=="submitted" for d in selections.values()))
                first = selections
                record = dict(scores={cell:[r for r in rows if r["lab"]==n and r["cell"]==cell
                                            and r["trial"] <= 3] for cell in TASKS})

    def test_published_aggregates(self):
        import aggregate
        aggregate.verify()

    @unittest.skipUnless((OUT/f"hits-{DOMAINS[0]}-{REFIT[0]}.npz").exists(),
                         "Run the full CPU replay to check the individual masks")
    def test_independent_scoring(self):
        # Reconstruct NDCG without calling the scorer or the analysis metric function.
        points = {n:[] for n in allocation()}
        for d in DOMAINS:
            for seed in REFIT:
                path = OUT/f"hits-{d}-{seed}.npz"
                self.assertEqual(sha(path), read(OUT/"audit.json")["test"][path.name])
                with np.load(path) as masks:
                    labels = masks["counts"]
                    self.assertEqual(len(labels),read(OUT/"input_hashes.json")[d]["users"])
                    self.assertTrue((labels>0).all())
                    ideal = sum((labels>=k)/np.log2(1+k) for k in range(1,11))
                    for n in points:
                        for f in FAMILIES:
                            bits = masks[f"{f}/{n}/6"]
                            self.assertTrue((bits<1024).all())
                            actual = sum(((bits & (1<<k))!=0)/np.log2(2+k) for k in range(10))
                            self.assertTrue((actual<=ideal+1e-12).all())
                            points[n].append(np.mean(actual/ideal))
        pairs = np.zeros((2,9))
        for n, (arm,i) in analyze.assignments().items():
            pairs[arm,i] = np.mean(points[n])
        with (OUT/"pairs.csv").open() as fp:
            records = [r for r in csv.DictReader(fp) if r["metric"]=="test6"]
        result = read(OUT/"summary.json")["test6"]
        for i,k in enumerate(ARMS):
            np.testing.assert_allclose(pairs[i], [float(r[k]) for r in records],atol=1e-12,rtol=0)
            self.assertAlmostEqual(result[k],pairs[i].mean())
        delta = pairs[1]-pairs[0]
        self.assertAlmostEqual(result["delta"],delta.mean())
        self.assertAlmostEqual(result["relative"],delta.mean()/pairs[0].mean())
        self.assertEqual(result["p"],analyze.sign_flip(delta))
        self.assertEqual(analyze.sign_flip(np.ones(9)),2/512)
        self.assertEqual(analyze.sign_flip(np.zeros(9)),1)


if __name__=="__main__":
    unittest.main()
