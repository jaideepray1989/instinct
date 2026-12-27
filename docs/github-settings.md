# GitHub settings for the repository owner

The [settings helper](../scripts/configure_github.py) targets only
[jaideepray1989/instinct](https://github.com/jaideepray1989/instinct) on GitHub.com.
It uses Python 3.10+ and an authenticated [GitHub CLI](https://cli.github.com/).
Use an account with repository administration rights to apply changes.

From the checkout root, run a read-only audit.

```bash
python -m scripts.configure_github
```

To apply missing settings and verify each one, run

```bash
python -m scripts.configure_github --apply
```

## What the command changes

- **About** sets the description to “Benchmark autonomous ML research agents on 240 architecture tasks and 178 research proposals. Compare experiments, memory policies and held-out results.”
- **Private vulnerability reporting** enables the feature when the repository is public and GitHub confirms support. Private repositories are ineligible. Follow [SECURITY.md](../SECURITY.md) for confidential reports.
- **Main rules** checks the active rulesets that cover `main`. If coverage is incomplete, the helper creates an active branch ruleset named `Instinct main safeguards`. It prevents deletion and force pushes and requires GitHub Actions checks [`offline (3.12)` and `distribution (3.12)`](../.github/workflows/test.yml) plus [`cpu`](../.github/workflows/autoresearch.yml). All three run on pull requests. Use a pull request for changes to `main` so the checks can run before merge.

Existing rulesets and classic branch protections stay in place. If the ruleset name is already taken and coverage is incomplete, inspect [Settings → Rules → Rulesets](https://github.com/jaideepray1989/instinct/settings/rules) manually. The helper leaves visibility, access, billing and the subscription plan unchanged.

## Reading the result

| Exit | Meaning | Next step |
|---|---|---|
| `0` | All three settings verified | No action required. |
| `1` | At least one setting pending, ineligible or inaccessible | Read the individual lines. Applied changes persist. Check repository Administration permissions and [ruleset availability](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/about-rulesets). |
| `2` | Invalid arguments or repository identity could not be verified | Check `gh auth status --hostname github.com` and confirm the repository name. |

Rerun the audit after a timeout or a manual change. A private repository will continue to report the vulnerability setting as pending even when the other two settings are verified.
