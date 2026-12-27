# Build and verify a distribution

A research checkout includes benchmark implementations, tasks, answers, results and source documents. The Python distribution contains the `modelgrove` assistant and its bundled evidence. Install the wheel for retrieval and memory. Use the source bundle for training or scoring.

## Build the benchmark kit

The [v0.5.0 release](https://github.com/jaideepray1989/instinct/releases/tag/v0.5.0) includes a curated ZIP and a [technical report](technical-report.md). The kit contains all 240 AutoResearch tasks, 106 OSS cases and the recorded scorecards. It omits the imported archives, retrieval assets and assistant distributions. This leaves 238 tasks runnable with the kit. Two tasks, `search.dnn.support-search` and `interactions.dnn.playbook-scale`, need the full search index. The OSS check verifies the saved measurements without rebuilding the experiments. Review the [source inventory](../THIRD_PARTY.md) before sharing any other artifact.

Build the kit from the desired commit using Python 3.10+ and Git. Run these commands in a clean checkout, with a new output directory.

```bash
python -m scripts.leaderboard --check
python -m scripts.release_kit --output dist/kit
unzip -q dist/kit/Instinct-*-benchmark.zip -d dist/kit
cd dist/kit/Instinct-*/
sha256sum --quiet -c SHA256SUMS
python -m scripts.leaderboard --check
python -m scripts.validate_oss
```

After installing the [training dependencies](quickstart.md#train-and-score-a-model), also run `python -m benchmark.autoresearch demo` and follow the [architecture example](architecture-example.md). Verify the release assets against the separately published checksums.

**GitHub automatically attaches source snapshots to tags.** Those snapshots include the full checkout. A kit allowlist cannot change the contents of Git history. Keep full snapshots and CI artifacts within the authorized audience pending the [outstanding permissions](../THIRD_PARTY.md#research-proposals). See the [repository settings guide](github-settings.md) for maintainer checks.

## Build from a clean checkout

Use Linux and Python 3.12. Start with a clean working tree and a new output directory. Check the version in [the package](../modelgrove/__init__.py), [citation](../CITATION.cff) and [changelog](../CHANGELOG.md) before building.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install build 'twine>=6.2' -r docs/requirements.txt
python -m build
python -m twine check --strict dist/*
python scripts/check_distribution.py dist
python -m scripts.build_manual
python -m unittest discover -s tests -p 'test_render_docs.py' -v
```

The build produces an sdist and builds a wheel from that sdist. The distribution check verifies metadata and licenses, installs the wheel in a temporary environment without an index, runs the bundled tests outside the checkout and exercises both entry points. CI builds and tests the full distributions internally and retains only the curated benchmark ZIP for download. Building does not publish to a registry.

## Build the full internal evaluator bundle

Run the [full CPU and proposal checks](../CONTRIBUTING.md#set-up-a-development-checkout) first. Then run the following in the same build environment. The bundle uses only files in the chosen Git commit, the tested Python distributions and a freshly rendered manual.

```bash
python -m scripts.bundle
```

Extract the ZIP before opening `START.html`. Search works locally without a server. For a dependency-free replay from the extracted root, run `python -m scripts.scorecard`. The `REVISION` file identifies the source commit. The manifest lists SHA-256 hashes. On Linux use `sha256sum -c --quiet SHA256SUMS` from the extracted root to check file integrity. Distribute the outer archive digest separately.

## Before changing visibility

Review the full tree, all reachable history and earlier [Actions artifacts](https://github.com/jaideepray1989/instinct/actions) together. Releases stored inside the proposal archive include five SLM ZIPs and one original ZIP. Copies also exist in the authoring, evaluation and case directories. A new commit that omits restricted files leaves previous versions accessible. The kit intentionally excludes every file under `benchmark/proposals/archive`, the derived case pages and all of `modelgrove/assets`.

Earlier CI runs named `modelgrove-distributions` retained wheels and full evaluator bundles. Keep access restricted until they expire or their distribution terms are resolved. Review commit author and committer addresses with the contributors before making history public. Confirm the [GitHub settings](github-settings.md) and a confidential reporting route.

## Before sharing

* Confirm a clean extraction reproduces the [quickstart](quickstart.md), scorecard and package installation. Compare [CI](https://github.com/jaideepray1989/Instinct/actions) with the intended revision.
* Review source provenance, third-party notices, dataset permissions, security reports and the scope of any downstream redistribution. The bundle contains operator answers. Send blind agents [only the exported packets](evaluation.md).
* Record the revision, exact environment and checksums. Publish a tag, registry package or public repository only as a separate release decision.

## Attach verified files to a GitHub draft

Create an empty draft for the desired `vX.Y.Z` tag with its target set to a full commit SHA on `main`. Wait for both CI workflows to succeed. Build a second kit locally at the same revision. Record the digest of its **internal** checksum manifest.

```bash
unzip -p dist/kit/Instinct-*-benchmark.zip 'Instinct-*/SHA256SUMS' | sha256sum
```

Run [Attach verified kit to release draft](../.github/workflows/release.yml) from `main`. Enter the draft tag, the numeric run ID of the corresponding `Verify Instinct` push and that digest. The job verifies the two workflows, compares each file with the independent build and attaches the kit, PDF and download checksums. It downloads the attachments again to check them. The release stays in draft for final review. This job neither replaces existing assets nor changes repository visibility.
