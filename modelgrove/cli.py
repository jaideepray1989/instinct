"""Command-line entry points for the Instinct workflow."""

import argparse
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

from . import __version__
from .critique import reflect
from .graph import (
    CATALOG,
    EXAMPLES,
    examples,
    load,
    read_json,
    save,
    union_graph,
    verify,
)
from .grow import assess, check_queries, compare, discover, extend, measure, propose
from .harvest import harvest
from .memory import ExperimentMemory
from .memory import cli as memory_cli
from .search import MODES, Index, Vectors


def inference():
    return {
        "id": "leakage",
        "question": "How can I prevent lookahead leakage?",
        "children": ["mask", "pad", "window"],
    }


def benchmark():
    """Report per-query macro recall and complete retrieval at three."""
    print("Corpus      Mode        Complete@3    Recall@3")
    totals = {m: [0, 0, 0] for m in MODES}
    for name in EXAMPLES:
        graph, questions = load(name), examples(name)
        for mode in MODES:
            report = measure(graph, questions, mode)
            n, hits, recall = report["n"], report["complete"], report["recall"]
            print(f"{name:11} {mode:9}   {hits:2}/{n:<3}        {recall:6.1%}")
            totals[mode][0] += hits
            totals[mode][1] += n
            totals[mode][2] += n * recall
    for mode, (hits, n, recalls) in totals.items():
        print(f"{'all':11} {mode:9}   {hits:2}/{n:<3}        {recalls / n:6.1%}")


def demo():
    graph, rows = load("sequence"), examples("sequence")
    check_queries(graph, rows, split=True)
    discovery = [q for q in rows if q["split"] == "discovery"]
    drafts = propose(graph, discovery, "lexical", templates=[inference()])
    if not drafts:
        raise ValueError("The sequence tutorial produced no draft")
    draft = drafts[0]
    after = extend(graph, draft)
    print("Instinct  /  sequence attention  /  synthetic tutorial")
    print(
        f"Proposed topic from {len(discovery)} discovery questions: {draft['question']}"
    )
    print("Links        ", ", ".join(draft["children"]))
    print("Complete@3          All questions    Evaluation    Gate")
    for mode in MODES:
        pair = compare(graph, after, rows, mode)
        report = assess(graph, rows, draft, mode)
        test = report["evaluation"]
        print(
            f"{mode:19} {pair['before']['complete']:2} -> {pair['after']['complete']:2}"
            f"          {test['before']['complete']:2} -> {test['after']['complete']:2}"
            f"         {report['decision']}"
        )
    print("The original graph is unchanged. These examples illustrate the gate.")


def parser():
    main = argparse.ArgumentParser(prog="modelgrove", description=__doc__)
    main.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = main.add_subparsers(dest="command", required=True)
    memory_cli.add_commands(commands)
    review = commands.add_parser(
        "reflect", help="review relevant evidence and validate an agent choice"
    )
    review.add_argument(
        "graph", help="all, a corpus name or an implementation graph path"
    )
    review.add_argument("question")
    review.add_argument(
        "--dataset",
        required=True,
        help="target dataset excluded from background evidence",
    )
    review.add_argument("--model", required=True)
    review.add_argument("--metric", default="ndcg@10")
    review.add_argument("--direction", choices=("min", "max"), default="max")
    review.add_argument("--memory", help="existing SQLite experiment ledger")
    review.add_argument(
        "--experience-study", help="study to use with --mode combined and --memory"
    )
    review.add_argument("--run", help="explicit target validation run for feedback")
    review.add_argument("--as-of", type=int, help="inclusive ledger snapshot")
    review.add_argument(
        "--baseline", type=json.loads, help="required reference config fields as JSON"
    )
    review.add_argument(
        "--conditions", type=json.loads, help="required trial conditions as JSON"
    )
    review.add_argument(
        "--mode", choices=("review", "critique", "combined"), default="review"
    )
    review.add_argument(
        "--scope",
        type=json.loads,
        help="JSON scope for critique or combined reflection",
    )
    review.add_argument(
        "--context", default="", help="local code facts and constraints for the agent"
    )
    review.add_argument(
        "--decision", help="file with an agent decision, or - for stdin"
    )
    review.add_argument("-k", type=int, default=5, help="maximum selectable ideas")
    commands.add_parser(
        "demo", help="evaluate a sequence attention topic on artificial questions"
    )
    commands.add_parser(
        "benchmark", help="compare three rankers on the tutorial examples"
    )
    impact = commands.add_parser(
        "impact", help="compare code, flat playbooks and graph search"
    )
    impact.add_argument(
        "--json", action="store_true", help="include per-question rankings and changes"
    )
    scan = commands.add_parser("harvest", help="scan a local source tree or Git HEAD")
    scan.add_argument("root", type=Path)
    scan.add_argument("--repo", help="GitHub OWNER/REPOSITORY for commit permalinks")
    scan.add_argument("-o", "--out", required=True)
    for name, help_text in [
        ("verify", "check graph links and optionally compare local sources"),
        ("ask", "return ranked playbooks and evidence as JSON"),
        ("evaluate", "measure retrieval on labeled queries"),
        ("propose", "mine discovery misses and optionally save an L1 draft"),
        ("assess", "compare a candidate against the original graph"),
    ]:
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument(
            "graph", help=", ".join(CATALOG) + ", a JSON path, or all for ask"
        )
        if name == "verify":
            cmd.add_argument("--source", type=Path)
            continue
        modes = MODES + ("code", "flat", "combined") if name == "ask" else MODES
        cmd.add_argument(
            "--mode",
            choices=modes,
            default="lexical",
            help="lexical is dependency free for any input",
        )
        cmd.add_argument(
            "--encoder", help="online for pinned MiniLM or path to local MiniLM files"
        )
        if name == "ask":
            cmd.add_argument("question")
            cmd.add_argument(
                "--memory",
                help="also retrieve experimental evidence from this SQLite ledger",
            )
            memory_cli.add_filters(cmd)
            cmd.add_argument("-k", type=int, default=3)
            continue
        cmd.add_argument("--queries", help="JSON labels, defaults to the named example")
        if name in ("propose", "assess"):
            cmd.add_argument(
                "-o", "--out", help="new file for draft or accepted graph respectively"
            )
        if name == "assess":
            cmd.add_argument("proposal", help="path to a proposed L1 JSON file")
        if name == "propose":
            cmd.add_argument("--template", help="optional reviewed decision JSON")
    return main


def run(args):
    cmd = args.command
    if cmd == "reflect":
        options = vars(args).copy()
        options.pop("command")
        path = options.pop("memory")
        if args.experience_study is None:
            options.pop("experience_study")
        elif args.mode != "combined":
            raise ValueError("--experience-study requires --mode combined")
        if args.decision is not None:
            value = (
                json.load(sys.stdin)
                if args.decision == "-"
                else json.loads(read_json(args.decision))
            )
            if not isinstance(value, dict):
                raise ValueError(
                    "Supply a decision object with a choice or null choice"
                )
            options["decision"] = value
        if path is None:
            return reflect(**options)
        with ExperimentMemory(path, create=False) as db:
            return reflect(memory=db, **options)
    if cmd == "memory":
        return memory_cli.run(args)
    if cmd == "demo":
        return demo()
    if cmd == "benchmark":
        return benchmark()
    if cmd == "impact":
        from .impact import evaluate, render

        report = evaluate()
        if args.json:
            return report
        return render(report)
    if cmd == "harvest":
        g = harvest(args.root, args.repo)
        save(args.out, g)
        return {k: len(g[k]) for k in ("l1", "l2", "evidence", "skipped")}
    g = (
        union_graph(CATALOG)
        if cmd == "ask" and args.graph == "all"
        else load(args.graph)
    )
    if cmd == "verify":
        result = {k: len(g[k]) for k in ("l1", "l2", "evidence")}
        if args.source:
            result["verified_files"] = verify(g, args.source)
        return result
    vectors = Vectors(args.encoder)
    if cmd == "ask":
        if args.k < 1:
            raise ValueError("k must be positive")
        if args.mode in ("code", "flat", "combined"):
            from .impact import MatchedIndex

            idx = MatchedIndex(args.graph, vectors)
        else:
            idx = Index(g, vectors)
        hits = idx.ask(args.question, args.mode, args.k)
        scope = memory_cli.filters(args)
        if not args.memory:
            if scope:
                raise ValueError("Experiment filters require --memory PATH")
            return hits
        prefix = args.graph + "/" if args.graph in CATALOG else ""
        related = [prefix + hit["playbook"]["id"] for hit in hits]
        with ExperimentMemory(args.memory, create=False) as db:
            scope.setdefault("as_of", db.snapshot())
            return {
                "implementation": hits,
                "snapshot": scope["as_of"],
                "experiments": db.search(
                    args.question, args.k, related=related, **scope
                ),
            }
    if args.queries:
        rows = json.loads(read_json(args.queries))
    elif args.graph in CATALOG:
        rows = examples(args.graph)
    else:
        raise ValueError("Supply --queries for your custom graph")
    if cmd == "evaluate":
        return measure(g, rows, args.mode, vectors)
    if cmd == "propose":
        templates = [inference()] if args.graph == "sequence" else []
        if args.template:
            templates.insert(0, json.loads(read_json(args.template)))
        discovery = [q for q in rows if q.get("split", "discovery") == "discovery"]
        options = propose(g, discovery, args.mode, vectors, templates)
        if args.out and options:
            save(args.out, options[0])
        return {
            "clusters": discover(g, discovery, args.mode, vectors),
            "drafts": options,
        }
    proposal = json.loads(read_json(args.proposal))
    result = assess(g, rows, proposal, args.mode, vectors)
    if args.out and result["decision"] == "promote":
        save(args.out, extend(g, proposal))
    return result


def main():
    args = parser().parse_args()
    try:
        result = run(args)
        if result is not None:
            print(json.dumps(result, indent=2, ensure_ascii=False))
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        EOFError,
        sqlite3.Error,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"modelgrove: {exc}", file=sys.stderr)
        return 2
    return 0
