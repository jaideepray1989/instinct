"""Public, dependency-free result replay and evaluator-side numerical validation."""

import copy
import hashlib
import json
import subprocess
import sys
import unittest
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark.autoresearch import catalog
from benchmark.autoresearch import results_card as cards

CPU = all(find_spec(n) for n in ("numpy", "torch", "sklearn", "scipy"))
SEARCH = "search.dnn.ad-fields"
TRANSFER = "transfer.gr.cross-store"
DISCOVERY = "discovery.tabular.phase-lock"
INTERACTION = "interactions.dnn.playbook-scale"


def seal(card):
    card["sha256"] = catalog.digest({k: v for k, v in card.items() if k != "sha256"})
    return card


def command(*args):
    return subprocess.run(
        [sys.executable, "-S", "-m", "benchmark", *args],
        capture_output=True,
        text=True,
        check=False,
    )


class Benchmark(unittest.TestCase):
    def setUp(self):
        self.card = cards.read()

    def test_checked_catalog_and_fixed_sample(self):
        index = catalog.read()
        tasks = index["tasks"]
        self.assertEqual(len(tasks), 240)
        self.assertEqual(sum(t["edits"] for t in tasks.values()), 1380)
        self.assertEqual(sum(t["track"] == "perf" for t in tasks.values()), 23)
        sample = catalog.select(index, sample=True)
        self.assertEqual(sample, self.card["plan"]["tasks"])
        self.assertEqual(
            Counter(k.split(".")[0] for k in sample), dict.fromkeys(catalog.SUITES, 2)
        )
        self.assertEqual(len({k.split(".")[1] for k in sample}), 7)
        self.assertEqual(
            self.card["sha256"],
            "420028e0d809a881eb61b71189e759602573e1ac791dffe036b3e860119c78de",
        )
        for invalid in [[], ["retired.task.name"], [SEARCH, SEARCH]]:
            with self.assertRaises(ValueError):
                catalog.select(index, tasks=invalid)

    def test_agent_guide_example(self):
        card = cards.read(cards.EXAMPLE.with_name("paired-example-agent.json"))
        self.assertEqual(card["plan"]["tasks"], self.card["plan"]["tasks"])
        guide = Path("docs/agent-evaluation.md").read_text(encoding="utf-8")
        self.assertIn(f"--sha256 {card['sha256']}", guide)
        total = cards.summary(card)["overall"]
        self.assertEqual(total["resolved"], 12)
        self.assertEqual(total["agents"]["Ada"]["success"], 8)
        self.assertEqual(total["agents"]["Candidate"]["success"], 6)
        pair = total["comparisons"]["Candidate vs Ada"]
        self.assertEqual((pair["wins"], pair["ties"], pair["losses"]), (0, 10, 2))
        self.assertEqual(pair["sign_p"], 0.5)

    def test_default_replay_covers_every_assigned_task(self):
        digest = "c1ebb8b57bcea2f2413d3c48647fe11e7d4304f6e38409210b01afbf31a29110"
        result = command("replay", "--require-all", "--sha256", digest, "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        groups = json.loads(result.stdout)
        total = groups["overall"]
        self.assertEqual((total["assigned"], total["resolved"]), (240, 239))
        self.assertEqual(groups["suite"]["interactions"]["resolved"], 39)
        self.assertEqual(groups["family"]["vision"]["resolved"], 42)
        self.assertEqual(
            [total["agents"][n]["success"] for n in ("Ada", "Bo", "Hybrid")],
            [136, 124, 138],
        )
        self.assertEqual(total["comparisons"]["Hybrid vs Ada"]["sign_p"], 0.7265625)
        self.assertNotEqual(
            cards.read(cards.FULL)["packs"]["private"], self.card["packs"]["private"]
        )

    def test_every_task_has_an_offline_public_brief(self):
        index = catalog.read()
        for key in index["tasks"]:
            brief = catalog.describe(index, key)
            self.assertTrue(brief["title"])
            self.assertTrue(brief["problem"])
            self.assertTrue(Path(brief["page"]).is_file())
        one = command("show", DISCOVERY, "--json")
        self.assertEqual(one.returncode, 0, one.stderr)
        self.assertEqual(json.loads(one.stdout)["edits"], 6)
        self.assertIn("Periodic actuator", json.loads(one.stdout)["title"])
        brief = command("show", TRANSFER)
        self.assertIn(
            "1 supplied trial + 7 edits · 1 workload × 3 refits", brief.stdout
        )
        self.assertIn("1 architecture task ·", command("list", "--task", SEARCH).stdout)
        self.assertNotEqual(command("show", "../README.md").returncode, 0)

    def test_replay_and_selection_with_no_dependencies(self):
        result = command("list", "--suite", "interactions", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        tasks = json.loads(result.stdout)
        self.assertEqual(len(tasks), 40)
        self.assertTrue(
            all(t["refits"] == 24 and t["workloads"] == 2 for t in tasks.values())
        )
        table = command("replay", str(cards.EXAMPLE), "--json")
        self.assertEqual(table.returncode, 0, table.stderr)
        groups = json.loads(table.stdout)
        self.assertEqual(groups, cards.summary(self.card))
        self.assertEqual(
            [
                groups["overall"]["agents"][n]["success"]
                for n in ("Ada", "Bo", "Hybrid")
            ],
            [7, 7, 8],
        )
        self.assertEqual(groups["suite"]["diagnosis"]["agents"]["Ada"]["confirmed"], 2)
        self.assertEqual(groups["suite"]["diagnosis"]["agents"]["Ada"]["success"], 1)
        self.assertEqual(groups["overall"]["comparisons"]["Hybrid vs Ada"]["sign_p"], 1)
        self.assertIn(
            "subset", command("replay", str(cards.EXAMPLE), "--require-all").stderr
        )
        self.assertIn(
            "digest", command("replay", str(cards.EXAMPLE), "--sha256", "f" * 64).stderr
        )

    def test_viewer_is_offline_and_requires_a_new_file(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "report.html"
            args = ["replay", "--sample", "--html", str(output)]
            result = command(*args, "--json")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), cards.summary(self.card))
            html = output.read_text(encoding="utf-8")
            self.assertIn(self.card["sha256"], html)
            self.assertIn("default-src 'none'", html)
            self.assertNotIn("<!--MEASUREMENTS-->", html)
            self.assertNotIn("<script src=", html)
            self.assertNotEqual(command(*args).returncode, 0)
            self.assertEqual(output.read_text(encoding="utf-8"), html)
            self.assertNotEqual(
                command("replay", str(cards.EXAMPLE), "--sample").returncode, 0
            )

    def test_coverage_counts_unresolved_and_keeps_architecture_gains(self):
        for row in self.card["results"][INTERACTION].values():
            row["success"] = None
        cards.check(seal(self.card))
        groups = cards.summary(self.card)
        self.assertEqual(groups["overall"]["assigned"], 12)
        self.assertEqual(groups["overall"]["resolved"], 11)
        self.assertEqual(
            groups["suite"]["interactions"]["agents"]["Ada"]["confirmed"], 1
        )
        paired = groups["overall"]["comparisons"]["Hybrid vs Bo"]
        self.assertEqual((paired["wins"], paired["ties"], paired["losses"]), (0, 11, 0))
        self.assertIsNone(paired["sign_p"])

    def test_digest_shape_budgets_and_pairing(self):
        def reject(change):
            card = copy.deepcopy(self.card)
            change(card)
            with self.assertRaises(ValueError):
                cards.check(seal(card))

        reject(lambda c: c["results"].pop(SEARCH))
        reject(lambda c: c["plan"]["tasks"].append(SEARCH))
        reject(lambda c: c["results"][TRANSFER].pop("Ada"))
        reject(lambda c: c["results"][SEARCH]["Bo"]["validation"].pop())
        reject(lambda c: c["results"][SEARCH]["Bo"].update(invalid=1))
        reject(lambda c: c["results"][SEARCH]["Ada"].update(secret="private"))
        reject(
            lambda c: c["results"][SEARCH]["Ada"]["validation"][1].update(
                design=c["results"][SEARCH]["Ada"]["validation"][0]["design"]
            )
        )
        reject(
            lambda c: c["results"][TRANSFER]["Bo"]["workloads"][0]["starter"].reverse()
        )
        reject(lambda c: c["results"][INTERACTION]["Bo"]["workloads"][0]["AB"].pop())
        reject(lambda c: c["packs"].update(replica=c["packs"]["private"]))
        reject(lambda c: c["results"][DISCOVERY]["Hybrid"].update(selected=1))
        reject(lambda c: c["results"][INTERACTION]["Ada"].update(success=None))
        self.card["plan"]["revision"] = "a" * 40
        with self.assertRaisesRegex(ValueError, "checksum"):
            cards.check(self.card)

    def test_duplicate_keys_and_unreviewed_code_are_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = root / "bad.json"
            bad.write_text('{"plan":{},"plan":{}}')
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                cards.read(bad)
            result = command(
                "run",
                "--task",
                SEARCH,
                "--agent",
                "examples/researcher.py",
                "--out",
                str(root / "out"),
            )
            self.assertIn("--allow-reviewed-code", result.stderr)
            self.assertFalse((root / "out").exists())


@unittest.skipUnless(CPU, "Requires the pinned CPU dependencies")
class Audit(unittest.TestCase):
    def test_paired_packet_uses_the_actual_trial_budget(self):
        from benchmark.autoresearch import engine, participant

        with TemporaryDirectory() as directory:
            for key in [INTERACTION, TRANSFER]:
                packet = Path(directory) / key
                participant.export(engine.TASKS[key], packet, paired=True)
                brief = (packet / "TASK.md").read_text()
                given = json.loads((packet / "task.json").read_text())
                spec = catalog.read()["tasks"][key]
                self.assertEqual(given["trial_limit"], spec["prefix"] + spec["edits"])
                self.assertIn("locks the best eligible", brief)
                self.assertNotIn("undisclosed design", brief)
                if key == INTERACTION:
                    self.assertIn("4 trials", brief)
                    self.assertNotIn("8 trials", brief)

    def test_recompute_without_agent_code_and_reject_changed_measurements(self):
        card = cards.read(verify=True)
        row = card["results"][DISCOVERY]["Bo"]
        row["points"] += 1.0
        with self.assertRaisesRegex(ValueError, "Discovery points"):
            cards.check(seal(card), verify=True)
        card = cards.read()
        row = card["results"][TRANSFER]["Ada"]
        row["workloads"][0]["selected"] = [0.0] * 3
        with self.assertRaisesRegex(ValueError, "Outcomes"):
            cards.check(seal(card), verify=True)

    def test_trial_settings_and_tie_break_are_checked(self):
        from benchmark.autoresearch import rounds

        data = cards.read()["results"]
        trial = data[SEARCH]["Ada"]
        v = trial["validation"]
        v[1]["scores"] = v[trial["selected"] - 1]["scores"]
        with self.assertRaisesRegex(ValueError, "leader"):
            rounds.verify_measurement(SEARCH, trial)
        v[1]["design"]["features"] = "unknown"
        with self.assertRaisesRegex(ValueError, "setting"):
            rounds.verify_measurement(SEARCH, trial)
        factorial = data[INTERACTION]["Ada"]
        factorial["arm"] = "A"
        with self.assertRaisesRegex(ValueError, "arm"):
            rounds.verify_measurement(INTERACTION, factorial)

    def test_reviewed_callback_and_receipt_binding(self):
        from benchmark.autoresearch import rounds

        path = Path("examples/researcher.py")
        with self.assertRaisesRegex(ValueError, "changed"):
            rounds._reviewed_agent(path, "f" * 64)
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "round"
            with self.assertRaisesRegex(ValueError, "Review"):
                rounds.execute([TRANSFER], out, 1, agent=path)
            card = rounds.execute([TRANSFER], out, 1, agent=path, reviewed=True)
            self.assertEqual(card, cards.read(out / "result.json", verify=True))
            self.assertEqual(card["plan"]["agents"], ["Ada", "Candidate"])
            self.assertIn("1 task (subset)", cards.render(card))
            self.assertEqual(
                card["plan"]["candidate_sha256"],
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            raw = (out / "result.json").read_text()
            for field in (
                '"source"',
                '"hypothesis"',
                '"seeds"',
                '"candidate"',
                '"config"',
                str(out),
            ):
                self.assertNotIn(field, raw)
            receipts = out / "receipts.json"
            altered = json.loads(receipts.read_text())
            altered[TRANSFER]["Candidate"] = "a" * 64
            receipts.write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError, "Lock"):
                rounds.collect(out, card["plan"])
