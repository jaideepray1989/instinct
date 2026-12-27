"""Audit Instinct's GitHub settings. Use --apply to make and verify changes."""

import argparse
import json
import re
import subprocess
import sys

REPO = "jaideepray1989/instinct"
DESCRIPTION = (
    "Benchmark autonomous ML research agents on 240 architecture tasks and 205 research proposals. "
    "Compare experiments, memory policies and held-out results."
)
REPORTING = "/private-vulnerability-reporting"
RULESET = "Instinct main safeguards"
ACTIONS_ID = 15368  # GitHub Actions on github.com
CHECKS = ("offline (3.12)", "distribution (3.12)", "cpu")


class Pending(Exception):
    """An owner action or another verification is needed."""


def api(path="", *, method="GET", body=None):
    command = [
        "gh",
        "api",
        "--hostname",
        "github.com",
        "--method",
        method,
        f"repos/{REPO}{path}",
    ]
    if body is not None:
        command += ["--input", "-"]
    try:
        result = subprocess.run(
            command,
            input=json.dumps(body) if body is not None else "",
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
    except OSError as exc:
        raise Pending(
            "Install GitHub CLI and check gh auth status --hostname github.com."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise Pending(
            "GitHub timed out. Run the read-only audit again to verify state."
        ) from exc
    if result.returncode:
        # Do not echo repository responses, credentials or gh debug output.
        status = re.search(r"HTTP \d{3}", result.stderr)
        code = status.group() if status else "GitHub CLI error"
        hint = "Check gh auth status --hostname github.com and repository access."
        if path.startswith("/rules"):
            hint = "Check ruleset availability on this plan and repository Administration permissions."
        elif path == REPORTING:
            hint = "Check reporting support and repository Administration permissions."
        elif method == "PATCH":
            hint = "Check repository Administration permissions."
        raise Pending(f"{method} {path or REPO} failed ({code}). {hint}")
    try:
        return json.loads(result.stdout) if result.stdout.strip() else None
    except json.JSONDecodeError as exc:
        raise Pending("GitHub returned invalid JSON. Retry the audit.") from exc


def repository():
    repo = api()
    if not isinstance(repo, dict) or str(repo.get("full_name")).casefold() != REPO:
        raise Pending(
            f"Cannot confirm the target is {REPO}. Check for a repository rename or transfer."
        )
    return repo


def about(repo, apply):
    if repo["description"] == DESCRIPTION:
        return
    if not apply:
        raise Pending(f"Use --apply to set the description to “{DESCRIPTION}”")
    api(method="PATCH", body={"description": DESCRIPTION})
    if repository().get("description") != DESCRIPTION:
        raise Pending(
            "Check the description on the repository home page and rerun the audit."
        )


def reporting(repo, apply):
    if repo.get("private") is not False or repo.get("visibility") != "public":
        raise Pending(
            "Only public repositories are eligible. Keep a private reporting channel in SECURITY.md."
        )
    enabled = api(REPORTING).get("enabled")
    if enabled is True:
        return
    if enabled is not False:
        raise Pending(
            "GitHub did not report a supported setting. Check the Security tab."
        )
    if not apply:
        raise Pending("Use --apply to enable private vulnerability reporting.")
    api(REPORTING, method="PUT")
    if api(REPORTING).get("enabled") is not True:
        raise Pending("Check the Security tab and rerun the audit.")


def items(path):
    page = 1
    while True:
        rows = api(f"{path}?per_page=100&page={page}")
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise Pending("Cannot read the rules. Check Settings → Rules → Rulesets.")
        yield from rows
        if len(rows) < 100:
            return
        page += 1


def protected():
    # Includes active inherited rules even if they use a different name.
    types, checks = set(), set()
    for rule in items("/rules/branches/main"):
        types.add(rule["type"])
        if rule["type"] == "required_status_checks":
            for check in rule["parameters"]["required_status_checks"]:
                if check.get("integration_id") == ACTIONS_ID:
                    checks.add(check["context"])
    return {"deletion", "non_fast_forward"} <= types and set(CHECKS) <= checks


def protect_main(apply):
    if protected():
        return
    if any(item["name"] == RULESET for item in items("/rulesets")):
        raise Pending(
            f"Review the existing “{RULESET}” ruleset. Some required rules are inactive or missing."
        )
    if not apply:
        raise Pending(
            f"Use --apply to create “{RULESET}” for main with the three GitHub Actions checks."
        )
    checks = [{"context": name, "integration_id": ACTIONS_ID} for name in CHECKS]
    api(
        "/rulesets",
        method="POST",
        body={
            "name": RULESET,
            "target": "branch",
            "enforcement": "active",
            "conditions": {"ref_name": {"include": ["refs/heads/main"], "exclude": []}},
            "rules": [
                {"type": "deletion"},
                {"type": "non_fast_forward"},
                {
                    "type": "required_status_checks",
                    "parameters": {
                        "required_status_checks": checks,
                        "strict_required_status_checks_policy": False,
                    },
                },
            ],
        },
    )
    if not protected():
        raise Pending(
            "Ruleset submitted. Check Settings → Rules → Rulesets and rerun the audit."
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--apply",
        action="store_true",
        help=f"Apply missing settings to github.com/{REPO}",
    )
    apply = parser.parse_args(argv).apply
    print(
        f"{'Applying settings to' if apply else 'Read-only audit of'} github.com/{REPO}"
    )
    try:
        repo = repository()
    except Pending as exc:
        print(exc, file=sys.stderr)
        return 2
    status = 0
    for label, action in (
        ("About", lambda: about(repo, apply)),
        ("Private vulnerability reporting", lambda: reporting(repo, apply)),
        ("Main rules", lambda: protect_main(apply)),
    ):
        try:
            action()
        except Pending as exc:
            print(f"PENDING  {label} — {exc}")
            status = 1
        except (KeyError, TypeError, AttributeError):
            print(
                f"PENDING  {label} — Unexpected response. Verify this setting in GitHub."
            )
            status = 1
        else:
            print(f"VERIFIED {label}")
    return status


if __name__ == "__main__":
    sys.exit(main())
