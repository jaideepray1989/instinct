"""Offline paired replay. The shared tests also decode local masks after a full CPU run."""
import gzip
import json
import sys
import unittest

import numpy as np

from design import OUT, PREVIOUS, TASKS, allocation, read, sha
from lock import ARCHIVE, PROGRAMS
from review import resolve, start_id
import analyze

sys.path.append(str(PREVIOUS))
from benchmark.agent_reflect import test_study as shared


class Study(shared.Study):
    def test_agent_choices(self):
        with gzip.open(OUT/"decisions.json.gz","rt") as fp:
            reviews = json.load(fp)
        with gzip.open(ARCHIVE,"rt") as fp:
            rows = list(map(json.loads,fp))
        val = analyze.validation()
        np.testing.assert_array_equal(val[0,...,:4],val[1,...,:4])
        effects = read(OUT/"signals.json")
        frozen = {}
        for n,info in allocation().items():
            folder = PROGRAMS/n
            origin = start_id(n)
            hashes = [sha(folder/p) for p in ("plan1.json","wave1.py")]
            self.assertEqual(frozen.setdefault(origin,hashes),hashes)
            scores = {c:[r for r in rows if r["lab"]==n and r["cell"]==c and r["trial"]<=3]
                      for c in TASKS}
            brief, choices = resolve(n,read(folder/"plan1.json"),scores,effects[origin],read(folder/"plan2.json"))
            self.assertEqual(reviews[n],dict(brief=brief,decisions=choices))
            self.assertEqual(set(choices),set(TASKS))
            if info["arm"]=="no_kb":
                self.assertNotIn("patio/",brief)
                self.assertTrue(all("decision" not in v and v["choice"] is None for v in choices.values()))
            else:
                self.assertTrue(all(v["decision"]["source"]=="submitted" for v in choices.values()))
                for v in choices.values():
                    if v["kind"]!="candidates":
                        self.assertIsNone(v["decision"]["choice"])
        self.assertEqual(len(frozen),9)
        first = read(OUT/"summary.json")["test3"]
        self.assertEqual(first["ties"],9)
        self.assertEqual(first["delta"],0.)


if __name__=="__main__":
    unittest.main()
