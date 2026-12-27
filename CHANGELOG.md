# Changelog

## Unreleased

* Added [unified selection](results/unified/README.md) with direct scoring, an uncertainty margin and seeded exploration. The scorecard compares six policies over five orders and reports both fixed and additive plan budgets.
* Added [optional utility ranking](benchmark/combined/UTILITY.md) for architecture experiments and additive research plans. Existing selection defaults are unchanged.
* Added the [six-policy comparison](results/utility/README.md), a learning curve over five task orders, per-decision evidence and an offline verifier. Run `python -m scripts.utility_scorecard` from the checkout.

## 0.4.0

* Added complementary generation for architecture experiments and additive research plans. The [comparison](results/complementary/README.md) includes per-seed measurements, plan matches, paired confidence intervals and offline score verification.
* Added `python -m benchmark.autoresearch demo` and help that works before training dependencies are installed. The [guide](docs/quickstart.md) covers a real CPU run from hypothesis through scoring.
* Added an [evaluator walkthrough](docs/evaluation.md), searchable offline documentation and distribution checks in isolated environments.
* Added `modelgrove --version` and Apache-2.0 metadata. The Python package, CLI and existing ledger format remain compatible. Training suites and their data remain in the source checkout.
* The original detailed assistant walkthrough now lives in the [assistant guide](docs/assistant.md).
