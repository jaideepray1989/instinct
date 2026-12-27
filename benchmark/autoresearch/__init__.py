"""Instinct AutoResearch. Executable ML architecture tasks and evaluation tools."""

from pathlib import Path


def needs_search_assets(task_id):
    if task_id not in {"search.dnn.support-search", "interactions.dnn.playbook-scale"}:
        return False
    root = Path(__file__).resolve().parents[2] / "modelgrove" / "assets"
    return not all(
        (root / name).is_file() for name in ("minilm.json.gz", "source-index.json.gz")
    )


def require_task_assets(parser, task_ids):
    """Check the whole selection before starting a run or writing any outputs."""
    for task_id in task_ids:
        if needs_search_assets(task_id):
            parser.error(
                f"{task_id} requires the full checkout with modelgrove/assets. "
                "The benchmark kit excludes retrieval data. See THIRD_PARTY.md."
            )
