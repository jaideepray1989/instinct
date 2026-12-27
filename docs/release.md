# Build and verify a distribution

A research checkout includes benchmark implementations, tasks, answers, results and source documents. The Python distribution contains the `modelgrove` assistant and its bundled evidence. Install the wheel for retrieval and memory. Use the source bundle for training or scoring.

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

The build produces an sdist and builds a wheel from that sdist. The distribution check verifies metadata and licenses, installs the wheel in a temporary environment without an index, runs the bundled tests outside the checkout and exercises both entry points. CI retains verified artifacts for review. Building does not publish to a registry.

## Build a customer bundle

Run the [full CPU and proposal checks](../CONTRIBUTING.md#set-up-a-development-checkout) first. Then run the following in the same build environment. The bundle uses only files in the chosen Git commit, the tested Python distributions and a freshly rendered manual.

```bash
python -m scripts.bundle
```

Extract the ZIP before opening `START.html`. Search works locally without a server. For a dependency-free replay from the extracted root, run `python -m scripts.scorecard`. The `REVISION` file identifies the source commit. The manifest lists SHA-256 hashes. On Linux use `sha256sum -c --quiet SHA256SUMS` from the extracted root to check file integrity. Distribute the outer archive digest separately.

## Before sharing

* Confirm a clean extraction reproduces the [quickstart](quickstart.md), scorecard and package installation. Compare [CI](https://github.com/jaideepray1989/Instinct/actions) with the intended revision.
* Review source provenance, third-party notices, dataset permissions, security reports and the scope of any downstream redistribution. The bundle contains operator answers. Send blind agents [only the exported packets](evaluation.md).
* Record the revision, exact environment and checksums. Publish a tag, registry package or public repository only as a separate release decision.
