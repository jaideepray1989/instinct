# Original proposal cases

This directory contains the [WinningIdeaBench edition](original/README.md) used by Instinct. The public dataset consists of 72 prompts and keys and 216 judge calibration items. The code includes the standard library evaluator and its offline tests. Historical provider outputs, drafts and nested distribution archives are excluded.

The [checksums](SHA256SUMS) cover the three data files. Run `python benchmark/proposals/archive/verify.py` from the repository root to check integrity, validate each case and test the CLI. Use `--checksums-only` for a fast check of data integrity and identifier coverage.

See the [data license and adaptation notes](original/README.md#licence) before reusing the cases.
