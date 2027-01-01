# Build and verify a distribution

This page is for maintainers. Start from a clean checkout of the exact commit you want to ship. There are three things you can build, and all of them follow the same source and data policy.

| Build | What it is |
|---|---|
| [Benchmark kit](kit.md) | The source, tasks, saved results and report in one ZIP |
| `instinct-core` package | `core/` installed as `instinct_core`, with the `instinct` command |
| Evaluator bundle | The source with a rendered offline manual and the prebuilt package |

## Verify the source tree

Use Python 3.12 on Linux. Follow the [contributor checks](../CONTRIBUTING.md#set-up-a-development-checkout) and review the [license inventory](../THIRD_PARTY.md). Make sure the version matches in [the package](../core/__init__.py), [citation](../CITATION.cff) and [changelog](../CHANGELOG.md).

```bash
python -m scripts.check_docs
python -m benchmark.autoresearch.catalog
python -m benchmark replay --require-all --verify
python -m benchmark replay --sample --verify
python -m scripts.leaderboard --check
python -m scripts.verify_architectures
python benchmark/proposals/pages.py --check
python benchmark/proposals/archive/verify.py
python benchmark/proposals/oss/bench.py validate
```

## Build the benchmark kit

The [kit builder](../scripts/release_kit.py) reads the last commit and checks every path against a reviewed list. It stops if a required file is missing. Never copy a whole working folder into a release.

```bash
python -m scripts.release_kit --output dist/kit
unzip -q dist/kit/Instinct-*-benchmark.zip -d dist/kit
cd dist/kit/Instinct-*/
sha256sum --quiet -c SHA256SUMS
python -S -m benchmark replay --require-all --html instinct.html
python -m scripts.leaderboard --check
python -m scripts.validate_oss
python -m scripts.verify_architectures
```

## Build the Python package and offline manual

Go back to the checkout root. Use a fresh virtual environment and make sure `dist/` holds no older package.

```bash
python -m pip install build 'twine>=6.2' -r docs/requirements.txt
python -m build
python -m twine check --strict dist/*.whl dist/*.tar.gz
python scripts/check_distribution.py dist
python -m scripts.bundle
```

`check_distribution.py` installs the wheel outside the checkout, checks the licenses and tries the assistant. `scripts.bundle` builds the evaluator bundle, which opens at `START.html`. CI uploads only the benchmark kit. Publishing to a package registry is a separate step.

## Attach verified files to a GitHub draft

1. Create an empty draft release for the tag `vX.Y.Z`. Set its target to a full commit SHA on `main`.
2. Wait for **Verify Instinct** and **Verify architecture experiments** to pass on that commit. Both must be `push` runs on `main`. Runs you start with **Run workflow** don't count. The second one runs only when [certain files](../.github/workflows/autoresearch.yml) change, so the push has to include one of them.
3. Build a second kit locally at the same revision, and record the digest of its internal checksum list.

   ```bash
   unzip -p dist/kit/Instinct-*-benchmark.zip 'Instinct-*/SHA256SUMS' | sha256sum
   ```

4. Run [Attach verified kit to release draft](../.github/workflows/release.yml) from `main`. Enter the tag, the numeric ID of the **Verify Instinct** run and the digest.

The job confirms both workflows and compares every file with your build. It attaches the kit, the PDF and their checksums, then downloads them again to check them. The release stays a draft for your final review. The job never replaces existing files or changes who can see the repository.

## History and distribution scope

The current distribution check and the historical review have different scopes. Run `python -m scripts.check_public` on the shipping commit and verify the extracted kit. The kit contains no Git objects.

A separate audit of history reachable from `09f7e28` found 576 distinct paths excluded by the current distribution policy. They include retired proposal material, previous evaluation records and legacy assets. The same paths were already reachable from the earlier `v0.5.0` tag. A path match flags material for review. A filename alone cannot establish licensing rights or credential exposure. Use a verified kit for redistribution. A shallow clone limits what a reader downloads. It cannot remove files from earlier commits.

## Before changing visibility

Making a repository public also publishes its past. Review **all** branches, tags, releases, Actions logs, saved artifacts, commit email addresses, issues and pull request attachments. Editing a file on `main` leaves older copies reachable, and GitHub offers a full source download for every tag. The kit's file list has no effect on Git history.

If the history contains material you can't share, publish from a new repository with a reviewed first commit. Keep private backups, old packages and old run artifacts elsewhere.

Run this in a complete clone with every branch and tag.

```bash
python -m scripts.check_public --history
```

It finds known excluded paths and unreviewed data files. It can't check hosting settings, outside artifacts, licenses or cached copies. Then review the [GitHub settings](github-settings.md) and set up a private way to report security problems.
