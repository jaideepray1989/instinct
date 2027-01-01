# Test an Instinct improvement on MLE-bench Lite

Use [the Lite runner](../scripts/mlebench_lite.py) to check whether a change to your researcher transfers to [OpenAI's 22 low-complexity competitions](https://github.com/openai/mle-bench#lite-evaluation). Keep these scores separate from [Instinct's 240 architecture tasks](agent-evaluation.md). An MLE-bench agent needs to train models and write predictions. Instinct's `predict` and `propose` callbacks alone cannot do that.

## 1. Preview the study

Start in your Instinct checkout with Python 3.12, Git and Git LFS. Keep the same shell open. Choose a location outside the checkout with enough space for the study.

```bash
work=$(mktemp -d "$HOME/mle-study.XXXXXXXX")
mle="$work/mle-bench"
data="$work/data"
echo "$work"
git clone https://github.com/openai/mle-bench.git "$mle"
git -C "$mle" lfs install --local
git -C "$mle" checkout 3f3a50b15ed3a7362562dd3153bae373dde8f4d5
git -C "$mle" lfs pull
python3.12 scripts/mlebench_lite.py --mlebench "$mle" --agent dummy --dry-run
```

The preview needs no Kaggle data or Docker. By default the runner selects all 22 competitions and one repeat. Supply `--competition ID` once per selected task for a smaller study. Label subset results with the exact IDs.

### Check for development overlap

Instinct's optional Research Proposals include [New York taxi fares](../benchmark/proposals/cases/quality/tabular/q37-taxi-fare.md), [Tabular Playground May 2022](../benchmark/proposals/cases/quality/tabular/q38-tabular-playground.md) and [Spooky Author Identification](../benchmark/proposals/cases/quality/nlp/q39-author-identification.md). If those cases informed the agent or its memory, disclose the overlap. For a separate 19-competition analysis, append these flags to a run or regrade the full run's saved submissions in a fresh output directory.

```text
--exclude new-york-city-taxi-fare-prediction --exclude tabular-playground-series-may-2022 --exclude spooky-author-identification
```

Check other training sources for overlap too. Reserve the MLE-bench Lite headline score for the complete split.

## 2. Prepare one competition

Install the upstream tools in their own environment. Configure [Kaggle credentials](https://github.com/openai/mle-bench#dataset) on the evaluator and accept each selected competition's rules. Keep credentials, private labels and grading reports out of the researcher's inputs.

```bash
python3.12 -m venv "$work/venv"
source "$work/venv/bin/activate"
python -m pip install -e "$mle"
mlebench prepare -c spooky-author-identification --data-dir "$data"
```

If you already have predictions, skip to step 4. For live runs install Docker and Sysbox on Linux. Build the [base image](https://github.com/openai/mle-bench#environment) and [dummy agent](https://github.com/openai/mle-bench/blob/main/agents/README.md) once. Review the [upstream Dockerfile](https://github.com/openai/mle-bench/blob/3f3a50b15ed3a7362562dd3153bae373dde8f4d5/environment/Dockerfile) before building. It copies the checkout into the image and accepts Anaconda channel terms during the build.

```bash
docker build --platform=linux/amd64 -t mlebench-env -f "$mle/environment/Dockerfile" "$mle"
docker build --platform=linux/amd64 -t dummy "$mle/agents/dummy" \
  --build-arg SUBMISSION_DIR=/home/submission --build-arg LOGS_DIR=/home/logs \
  --build-arg CODE_DIR=/home/code --build-arg AGENT_DIR=/home/agent
python scripts/mlebench_lite.py --mlebench "$mle" --agent dummy \
  --competition spooky-author-identification --data-dir "$data" --out "$work/smoke"
```

The dummy agent copies the sample predictions. Check that its submission was graded successfully before spending inference budget on a researcher. Run reviewed images and configurations on an isolated host. Keep credentials, results and data outside Docker build contexts.

## 3. Compare two frozen agents

Register your own agent IDs in the [upstream agent registry](https://github.com/openai/mle-bench/blob/main/agents/registry.py) using `agents/<name>/config.yaml` and build each image following the [agent guide](https://github.com/openai/mle-bench/blob/main/agents/README.md). Replace `before` and `after` below with your IDs. The agent reads `/home/data` and writes `/home/submission/submission.csv`. Verify that it runs as `nonroot` and cannot access `/private`, where the upstream validation server reads held-out labels.

The full Lite data is about 158 GB. Allow extra space for preparation, images and logs. The following study schedules **132 attempts** across two agents, 22 competitions and three repeats.

```bash
mlebench prepare --lite --data-dir "$data"
python scripts/mlebench_lite.py --mlebench "$mle" --data-dir "$data" \
  --agent after --baseline before --repeats 3 --workers 1 --out "$work/results"
```

Omit `--baseline before` for one agent. Use a fresh output directory for each study. The script invokes upstream `run_agent.py` once per agent and repeat. Each invocation requests one run per task. The upstream seed index labels a run. Configure independent randomness in the agents and record the seeds yourself.

Match time limits, hardware, model calls, tool access and initial memory across agents. Use `--container-config PATH` for a shared upstream Docker configuration. Enforce time and inference limits in the agent or scheduler. The [reference protocol](https://github.com/openai/mle-bench#benchmarking) recommends 24 hours, 36 vCPUs, 440 GB RAM and one 24 GB A10 GPU per task. Report actual resources and any departures from these settings.

## 4. Grade existing predictions instead

For a researcher with its own execution environment, save predictions as `<root>/<agent-id>/<repeat>/<competition-id>/submission.csv`. Repeat numbers start at 1. For the example below, place the file at `$work/predictions/after/1/spooky-author-identification/submission.csv`.

```bash
python scripts/mlebench_lite.py --mlebench "$mle" --data-dir "$data" \
  --agent after --submissions "$work/predictions" \
  --competition spooky-author-identification --out "$work/graded"
```

This uses the same official local grader and skips agent execution. Add `--baseline before` to compare a second set of predictions under the same root. Prepare the selected data first.

The script copies predictions to `<out>/submissions` before starting any grading. If the grading process crashes, inspect `<out>/runs/<id>/<repeat>/grade.log`. After fixing the environment, use `--submissions <out>/submissions` with a fresh output directory to regrade the same files. A CSV parsing error can interrupt the grader before it returns a verdict.

## 5. Interpret the results

- **`plan.json`** records the study design. Check the competition list and repeat count.
- **`summary.json`** reports Any Medal %. Each repeat counts competitions earning at least bronze, divided by all assigned competitions. Missing and invalid submissions earn zero. Report the mean and standard error across independent repeats. One repeat gives no estimate of run-to-run variation.
- **`results.csv`** lets you inspect individual competitions. Compare raw scores within each competition because metrics and directions vary.

If the upstream runner reports a failed container, the script counts that attempt as zero, saves the reports and exits with an error. Investigate failures in `<out>/runs/<id>/<repeat>/metadata.json` and the corresponding upstream run logs before publishing a result.

A paired win means only the candidate earned a medal for that competition and repeat. A loss means only the baseline did. Both medalling or neither medalling is a tie. For example, three wins and one loss over 22 matched attempts give a gain of **9.09 percentage points**. Check submission failures before attributing the change to better modeling. Disclose any competitions used to tune the agent.
