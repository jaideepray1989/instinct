---
name: Researcher result
about: Share a reproducible paired comparison on the Instinct architecture tasks
title: "[Result] "
---

## Claim and scope

Which researcher behavior changed? List the suites, task IDs, resolved and assigned counts, and all incomplete attempts. Identify full runs and subsets.

## Reproduction

Provide the Instinct commit, agent code revision, exact commands, dependency versions and hardware. Identify scripts, live model calls and reused responses separately. Include the model version, reasoning effort, prompts or safe equivalents, tools, memory policy, inference cost, training cost and edit budgets.

## Evaluation conditions

Describe the control, number of independent draws, shared workloads within a round, pre-edit predictions, locks, selection rule, invalid edits, paired wins, ties, losses and uncertainty. State what the researcher could access and who reviewed its code. Disclose any development on these tasks.

## Evidence

Link each reviewed `result.json` and its separately recorded SHA-256. Give the verification command and results by suite and family. For a full-benchmark claim, include `--require-all --verify`.

Do not upload evaluator directories, private data, refit seeds, credentials, sensitive prompts or unreviewed code. See the [benchmark guide](https://github.com/jaideepray1989/instinct/blob/main/docs/benchmark.md).
