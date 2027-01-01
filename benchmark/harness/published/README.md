# Frozen architecture-harness inputs

Source revision: `0669fbf0fc9d83e8b56590858b132bfc348c2b16` (immediately before the AutoResearch recalibration). The seven family JSONL files are a serialization of that revision's `data.load_tasks()` results (one dataclass record per task, in ID order). They include reviewed candidates, descriptions, element counts and two validation scores; they contain no private examples or held-out measurements. The original optimization plan already commits to their canonical SHA-256:
`d0c994d4c1118312bd0e35ea9bcf4fe0a2e14f092ed046c861533f0c5c2a9fe2`.

- `problems.json`: the source task registry's exact `problem` strings. Re-exporting the 80 original blind packets yields the previously recorded digest `0c7fd2cb5ef9dce9e65efdf353c6707a1914d345ee42e7f642175c8101d56eee`.
- `protocols.json`: original `benchmark.autoresearch.study.fingerprint` for each task; prevents fresh refits using an incompatible evaluator.
- `sources.json`: original interaction-to-source workload mapping used by the shared harness partition.

The existing [Luna response permutations](../rankings.json), [architecture-choice plan](../results/plan.json), [harness-optimization plan](../../harnesses/results/plan.json) and their held-out measurements are **not** modified. Offline replay never reads current AutoResearch validation results. To reproduce the snapshot from the named source revision, import `benchmark.harness.data.load_tasks`, serialize each task with `dataclasses.asdict`, and use the source registry for problem texts, protocol fingerprints and interaction origins. Validate the original plan and original ranking packet commitments before accepting any archive.

A new task protocol requires a new study with fresh inputs, rankings, optimization and held-out measurements. Do not "refresh" this historical snapshot to repair a cache mismatch.
