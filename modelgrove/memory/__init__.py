"""First-class experimental memory for Instinct."""
import gzip
import json
from pathlib import Path

from ..graph import ASSETS
from .analysis import compare, search, stats, trajectory
from .experience import experience
from .projection import project
from .records import Sources, Trial, encode, permalink
from .store import Ledger, outcome

__all__ = ["ExperimentMemory", "Sources", "Trial"]
ARCHIVE = ("pilot", "grid", "native")
STUDIES = ARCHIVE + ("patio",)


def read_trials(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fp:
        for i, line in enumerate(fp, 1):
            try:
                yield json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path} line {i}: {exc}") from exc


class ExperimentMemory(Ledger):
    """Use a path for a durable ledger or omit it for a temporary in-memory database."""

    compare = compare
    experience = experience
    search = search
    stats = stats
    graph = project

    def seed(self, study=None, *, source=None):
        if study is not None and study not in STUDIES:
            raise ValueError(f"Expected one of {STUDIES}")
        names = [study] if study else ARCHIVE
        return self.ingest((row for name in names for row in
                            read_trials(ASSETS / f"memory-{name}.jsonl.gz")), source=source)

    def import_file(self, path, *, source=None):
        return self.ingest(read_trials(path), source=source)

    def export(self, path, **filters):
        """Include the complete reference chain of each selected trial, in insertion order."""
        if filters.get("as_of") is None:
            filters["as_of"] = self.snapshot()
        rows = list(self.records(**filters))
        selected = len(rows)
        keep = self.dependencies(rows)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        opener = gzip.open if target.suffix == ".gz" else open
        with opener(target, "xt", encoding="utf-8") as fp:
            for t in self.records(as_of=filters["as_of"]):
                if t.id in keep:
                    fp.write(encode(t.record()) + "\n")
        return dict(path=str(target), selected=selected, exported=len(keep), snapshot=filters["as_of"])

    def trace(self, run, target=None, *, as_of=None):
        return trajectory(list(self.records(run=run, as_of=as_of)), target)

    def show(self, trial_id):
        t = self.get(trial_id)
        b = self.get(t.baseline) if t.baseline else None
        return dict(t.record(), sources=[permalink(s) for s in t.sources], outcome=outcome(t, b),
                    reference_score=b.score if b else None)
