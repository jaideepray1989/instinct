"""Read-only recall and reflection for architecture researchers."""

import json
from dataclasses import dataclass, field

from .knowledge import Knowledge
from .records import encode


@dataclass(frozen=True, slots=True)
class _Recall:
    question: str
    snapshot: str
    _ids: tuple[str, ...]
    _request: str = field(repr=False)
    _records: str = field(repr=False)

    @property
    def evidence(self):
        """Return a fresh copy, preserving reader order and trial provenance."""
        records = json.loads(self._records)
        return {key: records[key] for key in self._ids}


class ResearchMemory:
    """Use a separate reader call for each stage on one fixed knowledge snapshot."""

    __slots__ = ("_kb", "_reader")

    def __init__(self, folder, reader, *, supplement=None):
        self._kb = Knowledge.load(folder, supplement=supplement)
        self._reader = reader

    def _prepare(self, request, selected):
        review = self._kb.review(request, selected)
        keys = tuple(selected["q"])
        token = _Recall(
            request["questions"]["q"],
            request["snapshot"],
            keys,
            review["request"],
            encode({key: self._kb.record(key) for key in keys}),
        )
        return token, review

    def recall(self, question: str) -> _Recall:
        """Retrieve literature and measured contrasts for one question."""
        request = self._kb.request({"q": question})
        selected = self._reader(json.loads(encode(request)))
        token, _ = self._prepare(request, selected)
        return token

    def reflect(self, recalled: _Recall) -> dict:
        """Reconstruct and validate the recall before exposing its scoped evidence."""
        if not isinstance(recalled, _Recall) or recalled.snapshot != self._kb.snapshot:
            raise ValueError("Expected a recall from this knowledge snapshot")
        request = self._kb.request({"q": recalled.question})
        selected = {"q": list(recalled._ids)}
        expected, review = self._prepare(request, selected)
        if recalled != expected:
            raise ValueError("Recall no longer matches its question or evidence")
        response = self._reader(json.loads(encode(review)))
        return self._kb.resolve(request, selected, review, response)["q"]
