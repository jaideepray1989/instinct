"""Boundaries between autonomous exploration, optional evidence and validation."""
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

from modelgrove import ExperimentMemory, Trial, reflect

BASE = Trial("base","run",1,"music","v1","dnn",7,"starter",score=.10,
             config={"edit":"mixed","signals":["title","pop"]},conditions={"epochs":5})
SCOPE = dict(available=["desc","pop","graph","title"],actions={
    "patio/description":{"add":"desc","requires":["title"]},
    "patio/no_pop":{"drop":"pop"},
    "patio/graph":{"add":"graph"},
    "patio/brand":{"add":"brand"},
})
QUERY = "ranking title description brand popularity shared reviewer graph"


def proposals(base):
    for i,score in enumerate((.13,.12,.14),1):
        yield replace(base,id=str(i),step=i+1,baseline=base.id,score=score,
                      hypothesis="proposal "+str(i),patterns=["independent"],
                      config={"edit":str(i),"signals":["title","pop","graph"]})


def answer(packet,key):
    return dict(packet_id=packet["packet_id"],choice=key,
                why="Screens an untested feature.",check="Compare to the winner on the same split.")


class Critique(unittest.TestCase):
    def setUp(self):
        self.db = ExperimentMemory()
        self.addCleanup(self.db.close)
        self.db.seed("patio")
        self.db.ingest([BASE,*proposals(BASE)])

    def review(self,**kw):
        args = dict(dataset="music",model="dnn",mode="critique",scope=SCOPE,memory=self.db,
                    run="run",baseline={"edit":"mixed"},conditions={"epochs":5})
        return reflect(QUERY,**{**args,**kw})

    def test_no_early_retrieval(self):
        with patch("modelgrove.critique.retrieve") as retrieve:
            for kw in (dict(memory=None),dict(run=None),dict(as_of=111),dict(baseline={}),
                       dict(baseline={"edit":"wrong"}),dict(scope=None)):
                with self.subTest(kw=kw),self.assertRaises(ValueError):
                    self.review(**kw)
            retrieve.assert_not_called()

    def test_distinct_completed_blind_ideas_only(self):
        for opts in (dict(status="failed",score=None,reason="OOM"),dict(patterns=[]),
                     dict(hypothesis="proposal 1"),dict(patterns=["independent","reflect:x"]),
                     dict(playbooks=["patio/graph"]),dict(config={})):
            with self.subTest(opts=opts),ExperimentMemory() as db:
                a,b,c = proposals(BASE)
                db.ingest([BASE,a,b,replace(c,**opts)])
                with self.assertRaises(ValueError):
                    self.review(memory=db)

    def test_no_default_and_no_exposure_of_excluded_content(self):
        packet = self.review()
        self.assertIsNone(packet["decision"])
        self.assertEqual(packet["progress"]["incumbent"],"3")
        self.assertAlmostEqual(packet["progress"]["independent"][1]["gap_to_best"],.02)
        self.assertEqual({r["id"] for r in packet["candidates"]},{"patio/description","patio/no_pop"})
        self.assertEqual([r["id"] for r in packet["counterevidence"]],["patio/graph"])
        self.assertNotIn("patio/brand",json.dumps(packet))
        self.assertNotIn("blocked",packet)
        for key in ("patio/graph","patio/brand"):
            with self.assertRaisesRegex(ValueError,"eligible"):
                self.review(decision=answer(packet,key))
        self.assertEqual(self.review(decision=answer(packet,None))["decision"]["status"],"abstain")
        with self.assertRaisesRegex(ValueError,"Stale"):
            self.review(k=1,decision=answer(packet,"patio/description"))

    def test_explored_loser_cannot_return_as_new(self):
        variant = replace(BASE,id="other",step=5,baseline=BASE.id,score=.11,
                          hypothesis="replace pop with descriptions",patterns=["independent"],
                          config={"signals":["desc","title"]})
        self.db.add(variant)
        packet = self.review()
        self.assertEqual(packet["candidates"],[])
        self.assertEqual(packet["rejected"]["already_explored"],2)
        self.assertNotIn("patio/description",json.dumps(packet))

    def test_scope_and_exposure(self):
        for available in ([],["desc"]):
            packet = self.review(scope=dict(SCOPE,available=available))
            self.assertEqual(packet["candidates"]+packet["counterevidence"],[])
        with ExperimentMemory() as db:
            base = replace(BASE,dataset="patio")
            db.ingest([base,*proposals(base)])
            self.assertEqual(self.review(memory=db,dataset="patio")["candidates"],[])
        with self.assertRaises(ValueError):
            self.review(scope=dict(SCOPE,actions={"x":{"add":"x","drop":"y"}}))

    def test_cli_packet_matches_python(self):
        from modelgrove.cli import parser, run
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            file = str(Path(folder)/"memory.db")
            with ExperimentMemory(file) as db:
                db.ingest(self.db.records())
            args = parser().parse_args(["reflect","all",QUERY,"--mode","critique",
                                       "--scope",json.dumps(SCOPE),"--dataset","music",
                                       "--model","dnn","--memory",file,"--run","run",
                                       "--baseline",'{"edit":"mixed"}',"--conditions",'{"epochs":5}'])
            self.assertEqual(run(args),self.review())

    def test_callback_and_minimize(self):
        def choose(packet):
            self.assertNotIn("decision",packet)
            packet["candidates"].clear()
            return answer(packet,"patio/description")
        result = self.review(agent=choose)
        self.assertEqual(result["decision"]["source"],"agent")
        self.assertEqual(len(result["candidates"]),2)
        with ExperimentMemory() as db:
            base = replace(BASE,direction="min",metric="loss")
            db.ingest([base,*proposals(base)])
            result = self.review(memory=db,direction="min",metric="loss")
            self.assertEqual(result["progress"]["incumbent"],"base")
            self.assertAlmostEqual(result["progress"]["independent"][2]["gap_to_best"],.04)
            self.assertEqual(result["candidates"],[])


class Search(unittest.TestCase):
    def run_search(self,assisted):
        from modelgrove.autoresearch import search
        db = ExperimentMemory()
        self.addCleanup(db.close)
        db.seed("patio")
        db.add(BASE)
        calls = []

        def propose(question,history,evidence):
            calls.append((len(history),evidence is not None))
            self.assertEqual(question,QUERY)
            first = len(history)==1
            if first:
                self.assertIsNone(evidence)
            else:
                self.assertEqual([r.score for r in history],[.10,.13,.12,.14])
            # Mutating caller data must never affect selection or the evaluation log.
            history[0].score = .91
            ideas = [dict(hypothesis="variant "+str(i),
                          config={"edit":str(i),"signals":["title","pop","graph"]})
                     for i in range(len(history),len(history)+3)]
            if evidence:
                self.assertIsNone(evidence["decision"])
                self.assertEqual(evidence["progress"]["incumbent"],"base/3")
                ideas[0]["config"]["signals"].append("desc")
                ideas[0]["decision"] = answer(evidence,"patio/description")
            return ideas

        scores = iter([.13,.12,.14,.11,.14,.09])
        result = search(QUERY,memory=db,starter="base",scope=SCOPE if assisted else None,
                        baseline={"edit":"mixed"},propose=propose,evaluate=lambda _:next(scores))
        self.assertEqual(calls,[(1,False),(4,assisted)])
        self.assertEqual(result["winner"],result["independent_winner"])
        self.assertEqual(result["winner"],"base/3")
        self.assertEqual(db.get("base/4").baseline,"base/3")
        self.assertEqual(db.get("base/4").patterns,["reflect:patio/description"] if assisted else [])
        self.assertEqual(db.get("base/5").patterns,[])
        self.assertEqual(len(result["trials"]),7)

    def test_no_kb_never_reads_evidence(self):
        with patch("modelgrove.autoresearch.reflect") as review:
            self.run_search(False)
            review.assert_not_called()

    def test_agent_can_reject_all_new_proposals(self):
        self.run_search(True)

    def test_failure_is_logged_and_cannot_trigger_retrieval(self):
        from modelgrove.autoresearch import search
        def invalid(_):
            raise RuntimeError("invalid fit")
        def propose(*args):
            return [dict(hypothesis=t.hypothesis,config=t.config) for t in proposals(BASE)]
        with ExperimentMemory() as db, patch("modelgrove.autoresearch.reflect") as review:
            db.add(BASE)
            with self.assertRaisesRegex(RuntimeError,"invalid fit"):
                search(QUERY,memory=db,starter="base",propose=propose,evaluate=invalid,
                       scope=SCOPE,baseline={"edit":"mixed"})
            review.assert_not_called()
            self.assertEqual(db.get("base/1").status,"failed")

    def test_blind_round_cannot_claim_evidence(self):
        from modelgrove.autoresearch import search
        with ExperimentMemory() as db:
            db.add(BASE)
            def invalid(*args):
                return [dict(hypothesis=t.hypothesis,config=t.config,decision={}) for t in proposals(BASE)]
            with self.assertRaisesRegex(ValueError,"No evidence"):
                search(QUERY,memory=db,starter="base",propose=invalid,evaluate=float)
            self.assertEqual(db.snapshot(),1)


if __name__=="__main__":
    unittest.main()
