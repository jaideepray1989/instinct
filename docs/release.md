# Build and verify a distribution

Start from a clean checkout of the exact commit to distribute. The [benchmark kit](kit.md) works from source. The `instinct-core` distribution installs `core/` as `instinct_core` and provides the `instinct` command. The larger evaluator bundle includes the rendered manual and local Python distributions. All three use the same source and data policy.

## Verify the source tree

Use Python 3.12 on Linux and a new output directory. Follow the [contributor checks](../CONTRIBUTING.md#set-up-a-development-checkout) and verify the [license inventory](../THIRD_PARTY.md). Check the version in [the package](../core/__init__.py), [citation](../CITATION.cff) and [changelog](../CHANGELOG.md).

```bash
python -m scripts.check_docs
python -m scripts.leaderboard --check
python -m scripts.verify_architectures
python benchmark/proposals/pages.py --check
python benchmark/proposals/archive/verify.py
python benchmark/proposals/oss/bench.py validate
```

## Build the benchmark kit

The [kit builder](../scripts/release_kit.py) reads committed paths and checks its file list before packaging. It fails on missing required files and includes only reviewed data paths. Never copy an entire working directory into a release.

```bash
python -m scripts.release_kit --output dist/kit
unzip -q dist/kit/Instinct-*-benchmark.zip -d dist/kit
cd dist/kit/Instinct-*/
sha256sum --quiet -c SHA256SUMS
python -m scripts.leaderboard --check
python -m scripts.validate_oss
python -m scripts.verify_architectures
```

## Build the Python package and offline manual

From the checkout root, use a fresh virtual environment and empty `dist/` directory.

```bash
python -m pip install build 'twine>=6.2' -r docs/requirements.txt
python -m build
python -m twine check --strict dist/*.whl dist/*.tar.gz
python scripts/check_distribution.py dist
python -m scripts.bundle
```

The distribution check installs the wheel outside the checkout, verifies the licenses and exercises the assistant. The bundle builds an offline guide with `START.html` as the entry point. CI keeps the curated benchmark kit as its download. Publishing to a registry is separate.

## Before changing visibility

Review **all** branches, tags, releases, Actions logs, retained artifacts, commit addresses and any issues or PR attachments. Changing a file on the default branch leaves prior copies accessible. GitHub generates a full source download for each tag. The file list for the curated ZIP has no effect on Git history.

Use a new repository with a reviewed root commit when earlier history includes excluded material. Keep private backups, historical packages and old run artifacts outside that repository. Run `python -m scripts.check_public --history` in a complete clone with all refs fetched. The check detects known excluded paths and unreviewed data files. It cannot check hosting settings, external artifacts, licenses or remote caches. Review [GitHub settings](github-settings.md) and provide a confidential security reporting route.

## Attach verified files to a GitHub draft

Create an empty draft for the desired `vX.Y.Z` tag with its target set to a full commit SHA on `main`. Wait for both CI workflows to succeed. Build a second kit locally at the same revision. Record the digest of its **internal** checksum manifest.

```bash
unzip -p dist/kit/Instinct-*-benchmark.zip 'Instinct-*/SHA256SUMS' | sha256sum
```

Run [Attach verified kit to release draft](../.github/workflows/release.yml) from `main`. Enter the draft tag, the numeric run ID of the corresponding `Verify Instinct` push and that digest. The job verifies the two workflows, compares each file with the independent build and attaches the kit, PDF and download checksums. It downloads the attachments again to check them. The release stays in draft for final review. This job neither replaces existing assets nor changes repository visibility.
