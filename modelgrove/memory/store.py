"""Append-only SQLite ledger. A batch, its references and sequence numbers commit together."""
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter, process_time

from .records import Sources, Trial, encode, number

SCHEMA = """
CREATE TABLE IF NOT EXISTS trial (
    seq INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    run TEXT NOT NULL,
    step INTEGER NOT NULL,
    dataset TEXT NOT NULL,
    model TEXT NOT NULL,
    study TEXT NOT NULL,
    metric TEXT NOT NULL,
    status TEXT NOT NULL,
    outcome TEXT NOT NULL,
    payload TEXT NOT NULL,
    UNIQUE(run,step)
);
CREATE INDEX IF NOT EXISTS scope ON trial(dataset,model,metric);
"""


def outcome(trial, baseline):
    if trial.status != "completed":
        return "failure"
    if baseline is None:
        return "unpaired"
    delta = (trial.score - baseline.score) * (1 if trial.direction == "max" else -1)
    return "improved" if delta > 0 else "regressed" if delta < 0 else "tied"


class Recorder:
    def __init__(self):
        self.curves = {}
        self.score = None
        self.metrics = {}
        self.cost = {}
        self.rejection = None

    def log(self, **measurements):
        for key, value in measurements.items():
            if not number(value):
                raise ValueError(f"Nonfinite measurement: {key}")
            self.curves.setdefault(key, []).append(value)

    def finish(self, score, **metrics):
        if self.rejection or self.score is not None:
            raise ValueError("Trial already finalized")
        self.score, self.metrics = score, metrics

    def reject(self, reason, status="invalid"):
        if status == "completed" or self.score is not None or self.rejection:
            raise ValueError("Expected an unfinished trial and a failure status")
        self.rejection = dict(status=status, reason=reason)


class Ledger:
    def __init__(self, path=":memory:", *, create=True):
        if str(path) != ":memory:":
            if not create and not Path(path).is_file():
                raise ValueError(f"Missing memory {path}. Initialize or import records first.")
            if create:
                Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), timeout=30)
        try:
            version = self.db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0 and create and not self.db.execute("SELECT 1 FROM sqlite_master").fetchone():
                self.db.executescript(SCHEMA + "PRAGMA user_version = 1;")
            elif version != 1 or not self.db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='trial'").fetchone():
                raise ValueError("Unsupported memory database")
        except BaseException:
            self.close()
            raise

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def snapshot(self):
        return self.db.execute("SELECT coalesce(max(seq),0) FROM trial").fetchone()[0]

    def get(self, trial_id):
        row = self.db.execute("SELECT payload FROM trial WHERE id=?", (trial_id,)).fetchone()
        if not row:
            raise ValueError(f"Unknown trial: {trial_id}")
        return Trial(**json.loads(row[0]))

    def add(self, trial):
        return bool(self.ingest([trial])["inserted"])

    def ingest(self, records, *, source=None):
        inserted = skipped = 0
        verifier = Sources(source) if source is not None else None
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            for index, record in enumerate(records, 1):
                try:
                    t = Trial.parse(record)
                    raw = encode(t.record())
                    if verifier:
                        for span in t.sources:
                            verifier.verify(span)
                    existing = self.db.execute("SELECT payload FROM trial WHERE id=?", (t.id,)).fetchone()
                    if existing:
                        if existing[0] != raw:
                            raise ValueError(f"Conflicting immutable trial {t.id}")
                        skipped += 1
                        continue
                    prior = self.db.execute("SELECT step,payload FROM trial WHERE run=? ORDER BY step DESC LIMIT 1",
                                            (t.run,)).fetchone()
                    if prior and (prior[0] >= t.step or Trial(**json.loads(prior[1])).context != t.context):
                        raise ValueError(f"Run {t.run} changed context or step did not increase")
                    base = self.get(t.baseline) if t.baseline else None
                    if base and (base.run != t.run or base.status != "completed"):
                        raise ValueError("Reference must be an earlier successful trial in the same run")
                    self.db.execute("INSERT INTO trial VALUES(NULL,?,?,?,?,?,?,?,?,?,?)",
                                    (t.id, t.run, t.step, t.dataset, t.model, t.study, t.metric, t.status,
                                     outcome(t, base), raw))
                    inserted += 1
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"Record {index}: {exc}") from exc
        return dict(inserted=inserted, skipped=skipped, snapshot=self.snapshot())

    def records(self, *, dataset=None, model=None, metric=None, study=None, status=None, run=None,
                outcome=None, as_of=None, exclude_dataset=None, pattern=None, max_cpu=None,
                split_id=None, playbook=None, config=None):
        filters = dict(dataset=dataset, model=model, metric=metric, study=study, status=status,
                       run=run, outcome=outcome)
        active = [(k, v) for k, v in filters.items() if v is not None]
        if as_of is None:
            as_of = self.snapshot()
        if type(as_of) is not int or not 0 <= as_of <= self.snapshot():
            raise ValueError("Snapshot must be an existing nonnegative sequence number")
        if max_cpu is not None and (not number(max_cpu) or max_cpu < 0):
            raise ValueError("Invalid CPU budget")
        if config is not None and not isinstance(config, dict):
            raise ValueError("Config must be a JSON object")
        where = "".join(f" AND {k}=?" for k, _ in active)
        query = "SELECT payload FROM trial WHERE seq<=?" + where + " ORDER BY seq"
        for raw, in self.db.execute(query, [as_of, *(v for _, v in active)]):
            r = Trial(**json.loads(raw))
            if exclude_dataset and (exclude_dataset == r.dataset or exclude_dataset in r.exposure):
                continue
            if split_id is not None and split_id != r.split_id:
                continue
            if config and any(k not in r.config or r.config[k] != v for k, v in config.items()):
                continue
            if playbook and playbook not in r.playbooks:
                continue
            if pattern and pattern not in r.patterns:
                continue
            if max_cpu is not None and r.cost.get("cpu_seconds", float("inf")) > max_cpu:
                continue
            yield r

    def dependencies(self, rows):
        """Collect matched records and their baseline chains for a portable slice."""
        keep = set()
        for trial in rows:
            while trial.id not in keep:
                keep.add(trial.id)
                if not trial.baseline:
                    break
                trial = self.get(trial.baseline)
        return keep

    def verify(self, root):
        verifier = Sources(root)
        n = cited = 0
        for t in self.records():
            t.validate()
            for span in t.sources:
                verifier.verify(span)
            n += 1
            cited += bool(t.sources)
        return dict(trials=n, cited=cited, uncited=n-cited, verified_files=len(verifier.files))

    @contextmanager
    def track(self, **identity):
        """Persist one trial on exit. A failed fit is recorded and the original error propagates."""
        rec = Recorder()
        start, clock = process_time(), perf_counter()

        def persist(**result):
            costs = dict(cpu_seconds=process_time()-start, wall_seconds=perf_counter()-clock)
            costs.update(rec.cost)
            self.add(Trial(**identity, curves=rec.curves, cost=costs, **result))
        try:
            yield rec
        except Exception as exc:
            try:
                persist(status="timeout" if isinstance(exc, TimeoutError) else "failed",
                        reason=f"{type(exc).__name__}: {exc}")
            except Exception as write_error:
                raise exc from write_error
            raise
        if rec.rejection:
            persist(**rec.rejection)
            return
        if rec.score is None:
            persist(status="invalid", reason="Missing validation score")
            raise ValueError("Call finish(score) before ending a trial")
        if not all(number(value) for value in [rec.score, *rec.metrics.values()]):
            persist(status="invalid", reason="Nonfinite validation result")
            raise ValueError("Nonfinite validation result")
        persist(score=rec.score, metrics=rec.metrics)
