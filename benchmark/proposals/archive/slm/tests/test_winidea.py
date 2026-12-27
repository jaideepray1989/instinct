"""python -m unittest discover -s tests   (no network, no keys)"""
from collections import Counter
import io
import json
import os
import random
import stat
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from winidea import __main__ as cli, core, providers, scoring, slm_expansion_eval, slm_pilot  # noqa: E402

ANSWER = {"id": "x", "winners": ["B"], "interventions": [
    {"id": "A", "effect": 5.0, "direction": "positive"}, {"id": "B", "effect": 10.0, "direction": "positive"},
    {"id": "C", "effect": -2.0, "direction": "negative"}, {"id": "D", "effect": None, "direction": "positive"},
    {"id": "E", "effect": 0.0, "direction": "none"}]}


class Data(unittest.TestCase):
    def test_dataset_is_consistent(self):
        self.assertEqual(core.validate(), [])
        cases = core.load_cases()
        self.assertEqual(set(Counter(c["track"] for c in cases.values())), {"quality", "performance"})
        self.assertEqual(set(Counter(c["group"] for c in cases.values())), set(core.GROUPS))
        self.assertGreaterEqual(len(cases), 3)

    def test_source_dates_support_a_separate_recent_cohort(self):
        for a in core.load_answers().values():
            self.assertEqual(date.fromisoformat(a["source"]["published"]).isoformat(), a["source"]["published"])
            if a["id"] in slm_pilot.PILOT_IDS:
                self.assertGreater(a["source"]["published"], "2026-10-31")

    def test_generator_never_sees_the_key(self):
        answers = core.load_answers()
        for cid, case in core.load_cases().items():
            prompt = core.generate_prompt(case)
            for x in answers[cid]["interventions"]:
                self.assertNotIn(x["match"], prompt)
            self.assertNotIn(answers[cid]["source"]["title"], prompt)

    def test_judge_never_sees_effects_or_winners(self):
        for cid, case in core.load_cases().items():
            answer = json.loads(json.dumps(core.load_answers()[cid]))
            before = core.judge_prompt(case, answer, ["idea"])
            for x in answer["interventions"]:
                x["effect"], x["direction"], x["note"] = 123456, "SECRET", "SECRET"
            answer.update(winners=["SECRET"], notes="SECRET", evidence=["SECRET"], metric="SECRET", effect_unit="SECRET")
            self.assertEqual(before, core.judge_prompt(case, answer, ["idea"]))


class Parsing(unittest.TestCase):
    def test_ideas(self):
        body = {"ideas": [{"rank": 2, "title": "b", "change": "do b"}, {"rank": 1, "title": "a", "change": "do a"}]}
        for text in (json.dumps(body), "Sure:\n```json\n" + json.dumps(body, indent=1) + "\n```\nDone {not json}"):
            self.assertEqual([i["title"] for i in core.parse_ideas(text)], ["a", "b"])
        self.assertEqual(len(core.parse_ideas(json.dumps({"ideas": [{"change": str(i)} for i in range(9)]}))), 5)
        for bad in ("", "no json", "{}", '{"ideas": "x"}', '{"ideas": [{"title": "t"}]}', None):
            self.assertEqual(core.parse_ideas(bad), [])

    def test_matches(self):
        reply = lambda *m: json.dumps({"matches": [{"rank": i, "match": x} for i, x in enumerate(m, 1)]})
        self.assertEqual(core.parse_matches(reply("a", "None"), 2, {"A"}), ["A", "NONE"])
        self.assertIsNone(core.parse_matches(reply("Z", "A"), 2, {"A"}))  # unknown letter
        self.assertIsNone(core.parse_matches(reply("A"), 2, {"A"}))  # one proposal skipped

    def test_majority(self):
        self.assertEqual(core.majority([["A", "A"], ["A", "B"], ["B", "C"]]), ["A", "NONE"])
        self.assertEqual(core.majority([["A"], ["B"]]), ["NONE"])


class Scoring(unittest.TestCase):
    def test_score(self):
        s = scoring.score(ANSWER, ["A", "C", "B", "NONE", "E"])
        self.assertEqual((s["win@5"], s["win@1"], s["gain@1"], s["gain@5"]), (1, 0, 0.5, 1))
        self.assertAlmostEqual(s["mrr"], 1 / 3)
        self.assertAlmostEqual(s["duds"], 0.4)
        self.assertAlmostEqual(s["untested"], 0.2)

    def test_edges(self):
        self.assertEqual(scoring.score(ANSWER, ["C", "D"])["gain@5"], 0)  # negative, and positive without a size
        self.assertEqual(scoring.score(ANSWER, ["NONE"] * 5 + ["B"])["win@5"], 0)  # sixth idea is ignored
        self.assertEqual(scoring.score(ANSWER, [])["invalid"], 1)

    def test_report_finds_a_real_difference_and_not_a_fake_one(self):
        answers, cases = core.load_answers(), core.load_cases()
        rows = []
        for cid, a in answers.items():
            for model, labels in (("good", [a["winners"][0]]), ("twin", [a["winners"][0]]), ("bad", ["NONE"])):
                rows.append({"model": model, "case_id": cid, "sample": 1, "labels": labels})
        text = scoring.report(rows, answers, cases)
        self.assertIn(f"| bad minus good | {len(cases)} | -100 (-100 to -100), p", text)
        self.assertIn(f"| good minus twin | {len(cases)} | +0 (+0 to +0), p=1.00", text)
        mixed = [dict(r, labels=r["labels"] if i % 3 else ["NONE"]) for i, r in enumerate(r for r in rows if r["model"] == "good")]
        orders = [random.Random(n).sample(mixed, len(mixed)) for n in range(4)]
        self.assertEqual({scoring.report(o, answers, cases) for o in orders}, {scoring.report(mixed, answers, cases)})  # row order does not matter
        sections = {s.split("\n", 1)[0]: s for s in text.split("### ")[1:]}
        tracks = Counter(c["track"] for c in cases.values())
        for name, n in (("All cases", len(cases)), ("Quality", tracks["quality"]), ("Performance", tracks["performance"])):
            self.assertIn(f"| good | {n} | 100 (100-100)", sections[name])
        late = sum(a["source"]["published"] > "2026-10-31" for a in answers.values())
        self.assertIn(f"| good | {late} |", scoring.report(rows, answers, cases, after="2026-10-31"))

    @mock.patch.object(scoring, "BOOT", 500)
    def test_versus_averages_the_efforts_both_models_have(self):
        answers, cases = core.load_answers(), core.load_cases()
        wins = {"X high": True, "X max": False, "Y high": False, "Y max": False, "Y low": True}  # Y low has no X partner
        rows = [{"model": m, "case_id": c, "sample": 1, "labels": [a["winners"][0] if w else "NONE"]} for c, a in answers.items() for m, w in wins.items()]
        last = lambda rows: scoring.report(rows, answers, cases, versus=("X", "Y")).split("### ")[-1]
        self.assertIn("averaged per case over high, max", last(rows))
        self.assertIn(f"| X minus Y | {len(cases)} | +50 (+50 to +50), p", last(rows))
        blocked = {next(iter(cases))}  # one case counts X high only
        mean = 100 * (1 + 0.5 * (len(cases) - 1)) / len(cases)
        self.assertIn(f"| X minus Y | {len(cases)} | {mean:+.0f} ", last([r for r in rows if r["model"] != "X max" or r["case_id"] not in blocked]))
        self.assertIn("nothing: no names end alike", scoring.report(rows, answers, cases, versus=("X", "Z")))


class PilotReplay(unittest.TestCase):
    def test_recorded_labels_and_report_replay(self):
        results = slm_pilot.ROOT / "results"
        material = list(slm_pilot.load_material())
        raw = (results / "judge-sol-xhigh.json").read_text(encoding="utf-8")
        rows, hits, total = slm_pilot.replay(material, raw)
        self.assertEqual(rows, core.read_jsonl(results / "judged.jsonl"))
        self.assertEqual(total, sum(x["case_id"] in slm_pilot.PILOT_IDS for x in core.load_gold()))
        out = io.StringIO()
        with redirect_stdout(out):
            slm_pilot.report(rows, hits, total)
        self.assertEqual(out.getvalue(), (results / "pilot.md").read_text(encoding="utf-8"))

    def test_matching_sheet_hides_sources_and_outcome_fields(self):
        material = list(slm_pilot.load_material())
        original = slm_pilot.blind_sheet(material)
        changed = []
        for case, answer, gold, ideas, entries, aliases, blind in material:
            self.assertNotIn(answer["source"]["title"], original)
            self.assertNotIn(answer["source"]["url"], original)
            changed.append((case, dict(answer, winners=["SECRET"]), gold, ideas, entries, aliases,
                            {"interventions": [dict(row, effect=1e20, measured_value=1e20, direction="SECRET")
                                               for row in blind["interventions"]]}))
        self.assertEqual(original, slm_pilot.blind_sheet(changed))
        self.assertNotIn(slm_pilot.MODEL, original)


class Expansion(unittest.TestCase):
    def test_release_manifest_and_recorded_scores_separate_pilot_from_additions(self):
        manifest = json.loads((core.DATA / "release.json").read_text(encoding="utf-8"))
        cases = core.load_cases()
        added = set(manifest["added_cases"])
        self.assertEqual(len(added), manifest["new_count"])
        self.assertEqual(added, cases.keys() - slm_pilot.PILOT_IDS)
        self.assertEqual(set(manifest["recorded_pilot_cases"]), slm_pilot.PILOT_IDS)
        self.assertEqual(set(manifest["scored_expansion_cases"]), added)
        self.assertEqual(len(manifest["scored_expansion_cases"]), len(added))
        self.assertEqual(manifest["expansion_evaluation"]["reasoning_effort"], "xhigh")
        self.assertEqual(manifest["expansion_evaluation"]["matching_effort"], "xhigh")
        self.assertEqual(manifest["tracks"], dict(Counter(x["track"] for x in cases.values())))
        self.assertEqual(manifest["added_tracks"], dict(Counter(cases[cid]["track"] for cid in added)))
        self.assertEqual(manifest["case_count"], len(cases))

    def test_recorded_expansion_labels_and_report_replay(self):
        out = slm_expansion_eval.ROOT / "results" / "expansion"
        rows, cal = slm_expansion_eval.replay(out)
        self.assertEqual([r["case_id"] for r in rows], list(slm_expansion_eval.EXPANSION))
        self.assertEqual({r["model"] for r in rows}, {slm_pilot.MODEL})
        self.assertTrue(all(len(r["labels"]) == scoring.K for r in rows))
        self.assertEqual(len(cal), 3 * len(rows))
        self.assertTrue(all(item["correct"] for item in cal))
        actual = slm_expansion_eval.report(rows, cal)
        self.assertEqual(actual, (out / "report.md").read_text(encoding="utf-8"))
        self.assertIn("| Overall | 24 | 0/24 | 3/24 | 0.050 | 18.2% | 72/72 |", actual)

    def test_explicit_track_and_publication_selection_applies_to_replay(self):
        cases, answers = core.load_cases(), core.load_answers()
        with tempfile.TemporaryDirectory() as d:
            inp, out = Path(d) / "all.jsonl", Path(d) / "filtered.jsonl"
            for cid in cases:
                core.append_jsonl(inp, {"case_id": cid, "sample": 1, "text": '{"ideas":[{"change":"test"}]}'})
            chosen = ["slm-q01", "slm-p01"]
            argv = ["winidea", "run", "--model", f"replay:{inp}", "--out", str(out), "--track", "quality",
                    "--after", "2026-10-31"]
            for cid in chosen:
                argv.extend(("--case", cid))
            with mock.patch.object(sys, "argv", argv), self.assertRaises(SystemExit) as exc, redirect_stderr(io.StringIO()):
                cli.main()
            self.assertEqual(exc.exception.code, 0)
            self.assertEqual([x["case_id"] for x in core.read_jsonl(out)], [
                c for c in chosen if cases[c]["track"] == "quality" and answers[c]["source"]["published"] > "2026-10-31"
            ])


class Server(BaseHTTPRequestHandler):
    """Speaks just enough of the three HTTP APIs; `seen` records what the client sent."""
    seen, fail_first, reply = [], 0, "{}"

    def log_message(self, *a):
        pass

    def do_POST(self):
        cls = type(self)
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        cls.seen.append((self.path, dict(self.headers), body))
        if cls.fail_first > 0:
            cls.fail_first -= 1
            self.send_response(429)
            self.end_headers()
            return self.wfile.write(b"slow down")
        if body["model"] == "bad":
            self.send_response(400)
            self.end_headers()
            return self.wfile.write(b"no such model")
        text = cls.reply(body) if callable(cls.reply) else cls.reply
        a, b = text[:len(text) // 2], text[len(text) // 2:]
        if self.path.endswith("/responses"):
            events = [{"type": "response.output_text.delta", "delta": a}, {"type": "response.output_text.delta", "delta": b},
                      {"type": "response.completed", "response": {"usage": {"output_tokens": 7}}}]
        elif self.path.endswith("/messages"):
            events = [{"type": "message_start", "message": {"usage": {"input_tokens": 3}}},
                      {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "hidden"}},
                      {"type": "content_block_delta", "delta": {"type": "text_delta", "text": a}},
                      {"type": "content_block_delta", "delta": {"type": "text_delta", "text": b}},
                      {"type": "message_delta", "usage": {"output_tokens": 7}}]
        else:
            events = None
        self.send_response(200)
        self.end_headers()
        if events is None:
            return self.wfile.write(json.dumps({"choices": [{"message": {"content": text}}], "usage": {"completion_tokens": 7}}).encode())
        for e in events:
            self.wfile.write(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode())


class Providers(unittest.TestCase):
    def setUp(self):
        Server.seen, Server.fail_first, Server.reply = [], 0, "héllo"
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{self.http.server_port}"
        env = {"OPENAI_API_KEY": "k-openai", "OPENAI_BASE_URL": base + "/v1", "ANTHROPIC_API_KEY": "k-anthropic", "ANTHROPIC_BASE_URL": base}
        for p in (mock.patch.dict(os.environ, env), mock.patch("time.sleep")):
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.http.server_close)
        self.addCleanup(self.http.shutdown)

    def test_http_backends(self):
        for spec, path, effort in (("openai:m", "/v1/responses", lambda b: b["reasoning"]["effort"]),
                                   ("chat:m", "/v1/chat/completions", lambda b: b["reasoning_effort"]),
                                   ("anthropic:m", "/v1/messages", lambda b: b["output_config"]["effort"])):
            text, usage, _ = providers.call(spec, "hi", "high")
            self.assertEqual(text, "héllo")
            self.assertTrue(usage)
            self.assertEqual((Server.seen[-1][0], effort(Server.seen[-1][2])), (path, "high"))

    def test_retry_and_errors(self):
        Server.fail_first = 2
        self.assertEqual(providers.call("chat:m", "hi")[0], "héllo")
        self.assertEqual(len(Server.seen), 3)
        with self.assertRaises(RuntimeError) as e:
            providers.call("anthropic:bad", "hi")
        self.assertIn("no such model", str(e.exception))
        self.assertNotIn("k-anthropic", str(e.exception))
        Server.reply = ""
        with self.assertRaises(RuntimeError):  # an empty reply is an outage, not a wrong answer
            providers.call("chat:m", "hi")

    def test_copilot_runs_closed_book_in_an_empty_directory(self):
        with tempfile.TemporaryDirectory() as d:
            fake = Path(d) / "copilot"
            fake.write_text(f"#!{sys.executable}\nimport json, os, sys\nprint(json.dumps({{'args': sys.argv[1:], 'files': os.listdir('.')}}))\n")
            fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
            with mock.patch.dict(os.environ, {"PATH": d + os.pathsep + os.environ["PATH"]}):
                got = json.loads(providers.call("copilot:m", "hi", "high")[0])
        self.assertEqual(got["files"], [])
        self.assertEqual(got["args"][:4], ["-p", "hi", "--model", "m"])
        for flag in ("--deny-tool=shell", "--deny-tool=read", "--deny-tool=url", "--no-custom-instructions"):
            self.assertIn(flag, got["args"])
        self.assertTrue(any("web_search" in a for a in got["args"]))

    def test_end_to_end_and_resume(self):
        answers, cases = core.load_answers(), core.load_cases()

        def reply(body):
            prompt = body["messages"][0]["content"]
            cid = next(c for c, v in cases.items() if v["situation"] in prompt)
            if "Tested changes" in prompt:
                return json.dumps({"matches": [{"rank": 1, "match": answers[cid]["winners"][0]}, {"rank": 2, "match": "NONE"}]})
            return json.dumps({"ideas": [{"rank": 1, "title": "t", "change": "c"}, {"rank": 2, "title": "u", "change": "d"}]})
        Server.reply = reply
        with tempfile.TemporaryDirectory() as d:
            run, judged = f"{d}/run.jsonl", f"{d}/judged.jsonl"

            def main(*argv):
                out = io.StringIO()
                with mock.patch.object(sys, "argv", ["winidea", *argv]), redirect_stdout(out), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as e:
                    cli.main()
                self.assertEqual(e.exception.code, 0)
                return out.getvalue()
            for _ in range(2):
                main("run", "--model", "chat:m", "--out", run, "--name", "M")
                main("judge", run, "--judge", "chat:j", "--out", judged)
            self.assertEqual(len(Server.seen), 2 * len(core.load_cases()))  # the second pass made no calls
            self.assertIn(f"| M | {len(core.load_cases())} | 100 (100-100) | 100 (100-100) |", main("report", judged))

    def test_one_blocked_judge_reply_does_not_lose_the_run(self):
        cases = core.load_cases()
        blocked = next(iter(cases.values()))["situation"]

        def reply(body):
            prompt = body["messages"][0]["content"]
            if "Tested changes" in prompt:
                return "blocked by a content filter" if blocked in prompt else '{"matches": [{"rank": 1, "match": "NONE"}]}'
            return '{"ideas": [{"rank": 1, "title": "t", "change": "c"}]}'
        Server.reply = reply
        with tempfile.TemporaryDirectory() as d, redirect_stderr(io.StringIO()):
            status = {}
            judge = ["judge", f"{d}/r", "--judge", "chat:j", "--out", f"{d}/j"]
            for name, argv in (("run", ["run", "--model", "chat:m", "--out", f"{d}/r"]), ("judge", judge), ("judge again", judge)):
                with mock.patch.object(sys, "argv", ["winidea", *argv]), self.assertRaises(SystemExit) as e:
                    cli.main()
                status[name] = e.exception.code
            rows = core.read_jsonl(f"{d}/j")
        self.assertEqual((status, len(rows)), ({"run": 0, "judge": 3, "judge again": 3}, len(cases) - 1))
        other = [dict(r, model="other") for r in rows[:-1]]
        self.assertIn("Not every model", scoring.report(rows + other, core.load_answers(), cases))


if __name__ == "__main__":
    unittest.main()
