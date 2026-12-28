"""Validation-only trial records, immutable IDs and content-addressed source spans."""
import gzip
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from urllib.parse import quote

from ..graph import digest

COSTS = ("cpu_seconds", "gpu_seconds", "wall_seconds", "usd")
STATUSES = ("completed", "failed", "timeout", "late", "invalid")
HASH = re.compile(r"[0-9a-f]{64}")


def encode(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def relative(path):
    if not text(path):
        raise ValueError("Expected a source path")
    p = PurePosixPath(path)
    if not p.parts or p.is_absolute() or ".." in p.parts or "\\" in path or ":" in path or str(p) != path:
        raise ValueError(f"Expected a relative source path: {path!r}")
    return p


def read_source(root, path):
    root = Path(root).resolve()
    source = (root / relative(path)).resolve()
    if not source.is_relative_to(root):
        raise ValueError("Source escapes checkout")
    raw = source.read_bytes()
    data = gzip.decompress(raw) if path.endswith(".gz") else raw
    return digest(raw), data.decode("utf-8").splitlines()


def fingerprint(lines, first, last):
    if not 1 <= first <= last <= len(lines):
        raise ValueError(f"Invalid line range {first}..{last}")
    return digest("\n".join(lines[first-1:last]).encode())


class Sources:
    """Read each file once per build or verification pass. Never import target code."""

    def __init__(self, root, repo=None, revision=None):
        self.root, self.repo, self.revision = root, repo, revision
        self.files = {}

    def cite(self, path, first=1, last=None, *, kind="implementation"):
        if path not in self.files:
            self.files[path] = read_source(self.root, path)
        file_hash, lines = self.files[path]
        last = len(lines) if last is None else last
        span = dict(path=path, first=first, last=last, kind=kind, sha256=file_hash,
                    span_sha256=fingerprint(lines, first, last))
        if self.repo or self.revision:
            span.update(repo=self.repo, revision=self.revision)
        validate_span(span)
        return span

    def verify(self, span):
        validate_span(span)
        actual = self.cite(span["path"], span["first"], span["last"], kind=span["kind"])
        if any(actual[k] != span[k] for k in ("sha256", "span_sha256")):
            raise ValueError(f"Stale experiment citation: {span['path']}")


def validate_span(ref):
    required = {"kind", "path", "first", "last", "sha256", "span_sha256"}
    if not isinstance(ref, dict) or set(ref) not in (required, required | {"repo", "revision"}):
        raise ValueError("Invalid source fields")
    relative(ref["path"])
    if ref["kind"] not in ("implementation", "measurement"):
        raise ValueError("Unknown source kind")
    if any(type(ref[k]) is not int for k in ("first", "last")) or not 1 <= ref["first"] <= ref["last"]:
        raise ValueError("Invalid citation bounds")
    if not all(text(ref[k]) and HASH.fullmatch(ref[k]) for k in ("sha256", "span_sha256")):
        raise ValueError("Expected SHA-256 fingerprints")
    if "repo" in ref and (not text(ref["repo"]) or not text(ref["revision"])
                          or not re.fullmatch(r"[\w.-]+/[\w.-]+", ref["repo"])
                          or not re.fullmatch(r"[0-9a-f]{40}", ref["revision"])):
        raise ValueError("Use OWNER/REPO and the full git commit ID")


def permalink(span):
    if "repo" not in span:
        return span
    # Keep stored trial identities stable across the repository rename.
    repo = span["repo"]
    if repo == "jaideepray1989/modelgrove":
        repo = "jaideepray1989/instinct"
    url = f"https://github.com/{repo}/blob/{span['revision']}/{quote(span['path'])}"
    if not span["path"].endswith(".gz"):
        url += f"#L{span['first']}-L{span['last']}"
    return dict(span, url=url)


def field_names(obj):
    if isinstance(obj, dict):
        for name, value in obj.items():
            if not text(name):
                raise ValueError("Expected named fields")
            yield name
            yield from field_names(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from field_names(value)


@dataclass
class Trial:
    id: str
    run: str
    step: int
    dataset: str
    split_id: str
    model: str
    seed: int
    hypothesis: str
    score: float | None = None
    baseline: str | None = None
    metric: str = "ndcg@10"
    direction: str = "max"
    status: str = "completed"
    reason: str | None = None
    study: str = "local"
    split: str = "validation"
    ordered: bool = True
    config: dict = field(default_factory=dict)
    conditions: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    cost: dict = field(default_factory=dict)
    curves: dict = field(default_factory=dict)
    sources: list = field(default_factory=list)
    patterns: list = field(default_factory=list)
    playbooks: list = field(default_factory=list)
    exposure: list = field(default_factory=list)
    version: int = 1

    def validate(self):
        if self.split != "validation" or self.version != 1 or type(self.version) is not int:
            raise ValueError("Expected a version 1 validation record")
        if not all(text(v) for v in (self.id, self.run, self.dataset, self.split_id, self.study,
                                     self.model, self.hypothesis, self.metric)):
            raise ValueError("Missing trial identity, hypothesis or metric")
        if type(self.step) is not int or self.step < 1 or type(self.seed) is not int or type(self.ordered) is not bool:
            raise ValueError("Expected a positive step, integer seed and Boolean ordered flag")
        if self.direction not in ("max", "min") or self.status not in STATUSES:
            raise ValueError("Invalid direction or status")
        if self.baseline is not None and (not text(self.baseline) or self.baseline == self.id):
            raise ValueError("Invalid baseline ID")
        if self.status == "completed":
            if not number(self.score) or self.reason is not None:
                raise ValueError("Completed trials need a finite validation score and no failure reason")
        elif self.score is not None or not text(self.reason):
            raise ValueError("Failed trials need a reason and a null score")
        for obj in (self.config, self.conditions, self.metrics, self.cost, self.curves):
            if not isinstance(obj, dict) or not all(text(k) for k in obj):
                raise ValueError("Expected named fields")
        if set(self.cost) - set(COSTS) or not all(number(v) and v >= 0 for v in self.cost.values()):
            raise ValueError(f"Use nonnegative costs in {COSTS}")
        if not all(number(v) for v in self.metrics.values()):
            raise ValueError("Secondary metrics must be finite")
        if self.status != "completed" and self.metrics:
            raise ValueError("Invalid trials cannot report eligible secondary scores")
        for name in [self.metric, *self.metrics, *self.curves, *field_names(self.config),
                     *field_names(self.conditions)]:
            if re.search(r"(^|[^a-z])(test|holdout|held.?out)([^a-z]|$)", name, re.I):
                raise ValueError("Held-out metrics cannot enter experimental memory")
        for curve in self.curves.values():
            if not isinstance(curve, list) or not curve or not all(number(v) for v in curve):
                raise ValueError("Curves are nonempty arrays of finite measurements")
        for values in (self.patterns, self.playbooks, self.exposure):
            if not isinstance(values, list) or not all(text(v) for v in values) or len(set(values)) != len(values):
                raise ValueError("Tags, playbooks and exposure must be lists of distinct names")
        if not isinstance(self.sources, list):
            raise ValueError("Expected a list of source spans")
        for span in self.sources:
            validate_span(span)
        return self

    @property
    def context(self):
        return (self.study, self.dataset, self.split_id, self.model, self.seed, self.metric,
                self.direction, self.ordered, self.conditions, sorted(self.exposure))

    def record(self):
        return asdict(self.validate())

    @classmethod
    def parse(cls, value):
        if isinstance(value, cls):
            return value.validate()
        try:
            return cls(**value).validate()
        except TypeError as exc:
            raise ValueError(f"Malformed trial: {exc}") from exc
