# Security and evaluation integrity

## Reporting an issue

When available, use [Report a vulnerability](https://github.com/jaideepray1989/instinct/security/advisories/new). GitHub offers this route on public repositories with private vulnerability reporting enabled. If the form is unavailable, ask a maintainer for a confidential channel through a [generic issue](https://github.com/jaideepray1989/instinct/issues/new). Include only a request for contact. Keep exploit details, keys, private datasets and test workloads out of public issues. In private, include the affected revision, environment, impact and a minimal example with synthetic inputs.

For a scoring defect that does not reveal hidden data or create a security risk, use a reproducible bug report. Distinguish the original session, selection receipt and evaluation result.

## Running submissions

* The [local researcher adapter](docs/benchmark.md#bring-your-own-researcher) loads Python with the evaluator's permissions. `--allow-reviewed-code` acknowledges that trust boundary. Review the implementation, imports and every model it can produce. Use data-only packets for external participants. Never run submitted agents in a privileged CI job.
* The result reader recomputes aggregates from numerical measurements. A matching checksum does not prove honest execution or isolation. Generate HTML locally from the reviewed reader instead of opening a third party's HTML.
* Prefer the built-in configuration interface for untrusted participants. A Python file passed to `--reviewed-model` executes in the local process. Loading a reviewed model for scoring also executes code. The CLI, budget limits and commitment hashes provide **no sandbox**.
* Inspect code and dependencies before execution. Separate the proposer from the evaluator. Use disposable, unprivileged workers without ambient credentials, network access or access to other participants' work. Apply resource limits outside the Python process.
* Export participant packets into clean directories. Keep evaluator data, source archives, memory ledgers, cases with answers and previous results out of the participant environment. Never distribute an entire checkout as a blind packet.
* Preserve pack and selection receipts independently. If a test pack leaks, retire it and rerun every affected policy on a common fresh pack. [Evaluation protocol](benchmark/autoresearch/PROTOCOL.md#trust-boundary)

## Data handling

The basic assistant and CPU demo run locally after installation. Online encoders, external model providers and dataset download scripts can access the network when invoked. Review what they send before enabling them. The SQLite ledger, exceptions, source citations and exported reports may contain proprietary information. Review artifacts before sharing. Store credentials outside the repository.
