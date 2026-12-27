"""Exercise the owner command with simulated gh responses only."""

import io
import json
import subprocess
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from scripts import configure_github as settings


class GitHubSettings(unittest.TestCase):
    def setUp(self):
        self.repo = {
            "full_name": "jaideepray1989/Instinct",
            "visibility": "public",
            "private": False,
            "description": None,
        }
        self.enabled = False
        self.rules = []
        self.rulesets = []
        self.writes = []
        self.denied = set()
        self.requests = []

    def gh(self, command, **kwargs):
        self.assertEqual(
            command[:5], ["gh", "api", "--hostname", "github.com", "--method"]
        )
        method, endpoint = command[5:7]
        root = "repos/jaideepray1989/instinct"
        self.assertTrue(endpoint.startswith(root))
        path = endpoint[len(root) :]
        self.requests.append(path)
        if path.split("?")[0] in self.denied:
            return subprocess.CompletedProcess(
                command, 1, "", "private response (HTTP 403)"
            )
        if method != "GET":
            data = json.loads(kwargs["input"]) if kwargs["input"] else None
            self.writes.append((method, path, data))
            if method == "PATCH" and path == "":
                self.repo.update(data)
            elif method == "PUT" and path == "/private-vulnerability-reporting":
                self.enabled = True
            elif method == "POST" and path == "/rulesets":
                self.rulesets.append(data)
                self.rules.extend(data["rules"])
            else:
                self.fail("Unexpected write")
            return subprocess.CompletedProcess(command, 0, "", "")
        routes = {
            "": self.repo,
            "/private-vulnerability-reporting": {"enabled": self.enabled},
            "/rules/branches/main?per_page=100&page=1": self.rules,
            "/rulesets?per_page=100&page=1": self.rulesets[:100],
            "/rulesets?per_page=100&page=2": self.rulesets[100:],
        }
        return subprocess.CompletedProcess(command, 0, json.dumps(routes[path]), "")

    def invoke(self, *args):
        out = io.StringIO()
        with (
            patch.object(settings.subprocess, "run", side_effect=self.gh),
            redirect_stdout(out),
            redirect_stderr(out),
        ):
            status = settings.main(list(args))
        return status, out.getvalue()

    def test_default_read_only_and_exact_apply_flag(self):
        self.assertEqual(self.invoke()[0], 1)
        with self.assertRaises(SystemExit):
            self.invoke("--app")
        self.assertEqual(self.writes, [])

    def test_apply_is_additive_verifiable_and_idempotent(self):
        self.rules.append({"type": "required_signatures"})
        self.assertEqual(self.invoke("--apply")[0], 0)
        self.assertEqual(self.invoke("--apply")[0], 0)
        self.assertEqual(self.invoke()[0], 0)
        self.assertEqual(len(self.writes), 3)
        self.assertEqual(
            self.writes[0], ("PATCH", "", {"description": settings.DESCRIPTION})
        )
        self.assertEqual(
            self.writes[1], ("PUT", "/private-vulnerability-reporting", None)
        )
        self.assertEqual(self.rules[0], {"type": "required_signatures"})
        policy = self.rulesets[0]
        self.assertEqual(policy["target"], "branch")
        self.assertEqual(policy["enforcement"], "active")
        self.assertEqual(
            policy["conditions"],
            {"ref_name": {"include": ["refs/heads/main"], "exclude": []}},
        )
        self.assertNotIn("bypass_actors", policy)
        rules = {rule["type"]: rule for rule in policy["rules"]}
        self.assertEqual(
            set(rules), {"deletion", "non_fast_forward", "required_status_checks"}
        )
        checks = rules["required_status_checks"]["parameters"]["required_status_checks"]
        self.assertEqual(
            {row["context"] for row in checks},
            {"offline (3.12)", "distribution (3.12)", "cpu"},
        )
        self.assertEqual({row["integration_id"] for row in checks}, {15368})

    def test_private_repo_and_unavailable_rules_do_not_block_about(self):
        self.repo.update(visibility="private", private=True)
        self.denied.add("/rules/branches/main")
        status, output = self.invoke("--apply")
        self.assertEqual(status, 1)
        self.assertIn("Only public repositories", output)
        self.assertIn("HTTP 403", output)
        self.assertNotIn("private response", output)
        self.assertNotIn("/private-vulnerability-reporting", self.requests)
        self.assertEqual(
            self.writes, [("PATCH", "", {"description": settings.DESCRIPTION})]
        )

    def test_no_replacement_of_inactive_policy_on_second_page(self):
        self.repo["description"] = settings.DESCRIPTION
        self.enabled = True
        self.rulesets = [{"name": f"Other {n}"} for n in range(100)] + [
            {"name": settings.RULESET}
        ]
        status, output = self.invoke("--apply")
        self.assertEqual(status, 1)
        self.assertIn("Review the existing", output)
        self.assertEqual(self.writes, [])

    def test_unverified_target_cannot_be_written(self):
        self.repo["full_name"] = "somewhere/else"
        self.assertEqual(self.invoke("--apply")[0], 2)
        self.assertEqual(self.requests, [""])
        self.assertEqual(self.writes, [])

    def test_unsupported_reporting_is_never_enabled_blindly(self):
        self.denied.add("/private-vulnerability-reporting")
        status, output = self.invoke("--apply")
        self.assertEqual(status, 1)
        self.assertIn("reporting support", output)
        self.assertEqual([method for method, _, _ in self.writes], ["PATCH", "POST"])

    def test_unverified_creation_is_pending_and_never_duplicated(self):
        self.repo["description"] = settings.DESCRIPTION
        self.enabled = True
        with patch.object(settings, "protected", return_value=False):
            status, output = self.invoke("--apply")
            self.assertEqual(status, 1)
            self.assertIn("Ruleset submitted", output)
            self.assertEqual(self.invoke("--apply")[0], 1)
        self.assertEqual(len(self.writes), 1)
