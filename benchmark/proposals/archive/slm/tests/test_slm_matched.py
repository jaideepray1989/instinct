import json
import unittest

from winidea import core, slm_compare, slm_matched as matched


class MatchedModelsTest(unittest.TestCase):
    def test_jobs_partition_fixed_manifest_per_model(self):
        ids = matched.cohort()
        cases = core.load_cases()
        self.assertEqual(sum(cases[c]["track"] == "quality" for c in ids), 3)
        self.assertEqual(sum(cases[c]["track"] == "performance" for c in ids), 9)
        for key in matched.NEW:
            assigned = [c for k, batch in matched.jobs().values() if k == key for c in batch]
            self.assertCountEqual(assigned, ids)

    def test_proposal_validation(self):
        ideas = [dict(rank=i, title="test", change="test", why="test") for i in range(1, 6)]
        matched.validate(json.dumps(dict(ideas=ideas)))
        ideas[0]["rank"] = 2
        with self.assertRaises(ValueError):
            matched.validate(json.dumps(dict(ideas=ideas)))

    def test_replay_preserves_original_scores_on_fixed_cohort(self):
        if not (matched.DEST / "summary.json").is_file():
            self.skipTest("New evaluation outputs have not been collected")
        result = matched.replay()
        original = matched.read_json(matched.ORIGINAL / "summary.json")["all_three_common"]
        for source, formatted in matched.NAMES.items():
            baseline = original[source]
            new = result["groups"]["Overall"][formatted]
            self.assertEqual(new["scored"], baseline["cases"])
            self.assertEqual(new["win1"], baseline["win1"])
            self.assertEqual(new["win5"], baseline["win5"])
            self.assertAlmostEqual(new["gain5"], baseline["gain5"])
        self.assertEqual(result, matched.read_json(matched.DEST / "summary.json"))
        self.assertEqual(matched.report(result), (matched.DEST / "report.md").read_text(encoding="utf-8"))

    def test_existing_pair_test_is_two_sided(self):
        self.assertEqual(slm_compare.paired_exact([1] * 6, [0] * 6), (6, 0, .03125))
