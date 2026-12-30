"""Opt-in architecture records alongside the original literature and trial ledger."""

from pathlib import Path

from .knowledge import Knowledge, _digest
from .mechanisms import read_records
from .research import ResearchMemory


class ExpandedKnowledge(Knowledge):
    """One directory and one citation budget across all evidence types."""

    @classmethod
    def load(cls, folder, *, supplement=None, mechanisms=None):
        if mechanisms is None:
            raise ValueError("Expected a mechanism file")
        kb = super().load(folder, supplement=supplement)
        records = read_records(mechanisms)
        if any(
            key in kb._cards
            or key in kb._history
            or key.startswith("-")
            or any(c in key for c in "|\n\r")
            for key in records
        ):
            raise ValueError("A mechanism cannot shadow another record")
        kb._operators = records
        kb.snapshot = _digest(["architecture records", kb.snapshot, records])
        return kb

    def catalog(self):
        rows = [
            super().catalog(),
            "Architecture records · ID | family | basis | mechanism | when | computation",
            (
                "Use the exact ID for a supporting component. Adaptations are hypotheses. "
                "Never infer an empirical gain or attribute an adaptation to the paper."
            ),
        ]
        for key, r in self._operators.items():
            rows.append(
                " | ".join(
                    [key, r["family"], r["basis"], r["name"], r["when"], r["operator"]]
                )
            )
        return "\n".join(rows)

    def record(self, key):
        if isinstance(key, str) and key in self._operators:
            return {"kind": "mechanism", "source": key, **self._operators[key]}
        return super().record(key)


class ExpandedMemory(ResearchMemory):
    """Original notes, supplemental literature, DNN/GR mechanisms and signed history.

    Use recall and reflect as for ResearchMemory. The architecture records are
    supporting evidence. They do not register programs or replace paper anchors.
    """

    __slots__ = ()

    def __init__(self, folder, reader):
        root = Path(folder)
        self._kb = ExpandedKnowledge.load(
            root,
            supplement=root / "literature.json",
            mechanisms=root / "mechanisms.json",
        )
        self._reader = reader
