# GitHub settings for the repository owner

This page covers two jobs: starting workflows that GitHub is holding, and checking the repository's settings with a script.

## When a check says "Action required"

**The tests haven't failed. They haven't started.** GitHub can hold a workflow until a person approves it, and it does this for code pushed by the Copilot coding agent. The run has no jobs, and the README badges say "failing" until a later run passes.

Read the changes first, because approving a workflow runs the new code. Then start the checks.

- **On a pull request,** choose **Approve and run workflows** in the merge box.
- **On `main`,** open the [Actions tab](https://github.com/jaideepray1989/instinct/actions) and pick **Verify Instinct**. Choose **Run workflow** and select `main`. Do the same for **Verify architecture experiments**.

You can start both from a terminal with the [GitHub CLI](https://cli.github.com/).

```bash
gh workflow run test.yml --ref main
gh workflow run autoresearch.yml --ref main
```

An administrator can turn the approval off with **Require approval for workflow runs** under **Settings → Copilot → Cloud agent**. GitHub warns that unreviewed code could then gain write access to the repository or reach its Actions secrets. [GitHub's guide](https://docs.github.com/en/copilot/how-tos/use-copilot-agents/cloud-agent/configuring-agent-settings)

## Check the repository settings

The [settings script](../scripts/configure_github.py) works only on [jaideepray1989/instinct](https://github.com/jaideepray1989/instinct). It needs Python 3.12 or newer and a signed-in GitHub CLI. Run it from the checkout root. By default it changes nothing.

```bash
python -m scripts.configure_github
```

To apply missing settings, use an account with administrator rights.

```bash
python -m scripts.configure_github --apply
```

| Setting | What the script does |
|---|---|
| **About** | Sets the description to “Benchmark autonomous ML research agents on 240 architecture tasks and 178 research proposals. Compare experiments, memory policies and held-out results.” |
| **Private vulnerability reporting** | Turns it on if the repository is public and GitHub supports it. Private repositories aren't eligible. [SECURITY.md](../SECURITY.md) explains how to report a problem. |
| **Rules for `main`** | Checks the active rules. If they fall short, it adds a ruleset named `Instinct main safeguards`. |

The ruleset blocks deletion and force pushes. It also requires three checks: [`offline (3.12)` and `distribution (3.12)`](../.github/workflows/test.yml), and [`cpu`](../.github/workflows/autoresearch.yml). All three run on pull requests. Once the rules are on, change `main` through a pull request so the checks can run before you merge.

The script leaves existing rules, visibility, access, billing and your plan alone. If a ruleset with that name exists but falls short, review it yourself under [Settings → Rules → Rulesets](https://github.com/jaideepray1989/instinct/settings/rules).

### Read the result

| Exit code | Meaning | What to do |
|---|---|---|
| `0` | All three settings are in place | Nothing |
| `1` | At least one is pending, not eligible or not accessible | Read the line for each setting. Changes already applied stay in place. Check your administrator rights and [which plans support rulesets](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/about-rulesets). |
| `2` | The arguments are wrong or the repository couldn't be identified | Run `gh auth status --hostname github.com` and check the repository name. |

Run the check again after a timeout or a manual change. On a private repository, vulnerability reporting stays pending even when the other two settings are done.
