"""CLI for recording, inspecting and retrieving validation evidence."""

import json
import sys
from pathlib import Path

from . import STUDIES, ExperimentMemory
from .records import STATUSES

DEFAULT = ".grove/memory.sqlite3"
FIELDS = (
    "dataset",
    "model",
    "study",
    "metric",
    "run",
    "pattern",
    "exclude_dataset",
    "as_of",
    "max_cpu",
    "status",
    "outcome",
    "split_id",
    "playbook",
    "config",
)


def add_filters(cmd):
    for name in FIELDS[:6]:
        cmd.add_argument("--" + name)
    cmd.add_argument("--split-id")
    cmd.add_argument("--playbook", help="related L2 ID, e.g. sequence/lr")
    cmd.add_argument(
        "--config", type=json.loads, help="match the supplied JSON configuration fields"
    )
    cmd.add_argument(
        "--exclude-dataset", help="exclude trials on or exposed to this dataset"
    )
    cmd.add_argument("--as-of", type=int, help="last visible ledger sequence number")
    cmd.add_argument(
        "--max-cpu", type=float, help="maximum measured CPU seconds per trial"
    )
    cmd.add_argument("--status", choices=STATUSES)
    cmd.add_argument(
        "--outcome", choices=["improved", "regressed", "tied", "failure", "unpaired"]
    )


def filters(args):
    return {
        key: getattr(args, key)
        for key in FIELDS
        if getattr(args, key, None) is not None
    }


def add_commands(commands):
    root = commands.add_parser(
        "memory", help="record and retrieve validation experiments"
    )
    root.add_argument("--db", default=DEFAULT, help=f"SQLite file (default {DEFAULT})")
    verbs = root.add_subparsers(dest="verb", required=True)
    verbs.add_parser("init", help="initialize a local ledger")
    seed = verbs.add_parser("seed", help="generate synthetic ranking comparisons")
    seed.add_argument(
        "--study", choices=STUDIES, help="seed only the local tutorial simulation"
    )
    seed.add_argument("--source", type=Path)
    load = verbs.add_parser("import", help="import JSONL or JSONL.gz atomically")
    load.add_argument("path")
    load.add_argument("--source", type=Path)
    record = verbs.add_parser("record", help="read one JSON trial from a file or stdin")
    record.add_argument("path", nargs="?", default="-")
    record.add_argument("--source", type=Path)
    for name in ("graph", "export"):
        cmd = verbs.add_parser(
            name,
            help="write an evidence graph" if name == "graph" else "write JSONL[.gz]",
        )
        add_filters(cmd)
        cmd.add_argument("-o", "--out", required=True)
    add_filters(
        verbs.add_parser("stats", help="count trials, outcomes and known costs")
    )
    add_filters(
        verbs.add_parser(
            "compare", help="summarize each matched intervention by dataset and model"
        )
    )
    find = verbs.add_parser(
        "search", help="retrieve matched experiments and paired gains"
    )
    add_filters(find)
    find.add_argument("query", nargs="?", default="")
    find.add_argument("-k", type=int, default=3)
    verbs.add_parser(
        "show", help="inspect raw trial, costs, epoch curves and sources"
    ).add_argument("id")
    trace = verbs.add_parser(
        "trace", help="report search progress and time to a target"
    )
    trace.add_argument("run")
    trace.add_argument("--target", type=float)
    trace.add_argument("--as-of", type=int)
    verify = verbs.add_parser(
        "verify", help="check spans and file hashes against a checkout"
    )
    verify.add_argument("--source", required=True, type=Path)


def run(args):
    verb = args.verb
    with ExperimentMemory(
        args.db, create=verb in ("init", "seed", "import", "record")
    ) as db:
        if verb == "init":
            return {"path": args.db, "snapshot": db.snapshot()}
        if verb == "seed":
            return db.seed(args.study, source=args.source)
        if verb == "record":
            row = (
                json.load(sys.stdin)
                if args.path == "-"
                else json.loads(Path(args.path).read_text("utf-8"))
            )
            return db.ingest([row], source=args.source)
        if verb == "import":
            return db.import_file(args.path, source=args.source)
        if verb == "search":
            return db.search(args.query, args.k, **filters(args))
        if verb == "compare":
            return db.compare(**filters(args))
        if verb == "stats":
            return db.stats(**filters(args))
        if verb == "export":
            return db.export(args.out, **filters(args))
        if verb == "graph":
            return db.graph(args.out, **filters(args))
        if verb == "show":
            return db.show(args.id)
        if verb == "trace":
            return db.trace(args.run, args.target, as_of=args.as_of)
        if verb == "verify":
            return db.verify(args.source)
        raise ValueError(verb)
