"""Build an auditable first draft from code and config identifiers. Never import the checkout."""
import ast
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

from .graph import digest, link, validate
from .taxonomy import TOPICS

SUFFIXES = {".py", ".yaml", ".yml", ".gin", ".toml", ".json"}
SKIP = {"node_modules", "__pycache__", "site-packages", "vendor", "venv", "build", "dist"}
SIGNALS = defaultdict(list)
for topic_id, topic in TOPICS.items():
    for signal in topic.signals.split():
        SIGNALS[signal].append(topic_id)


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=True).stdout


def files(root, commit):
    if commit:
        for entry in git(root, "ls-tree", "-r", "-z", commit).split(b"\0"):
            if not entry:
                continue
            header, path = entry.split(b"\t", 1)
            mode, _, sha = header.split()
            if mode in (b"100644", b"100755"):
                yield Path(os.fsdecode(path)), sha.decode()
    else:
        for base, dirs, names in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d not in SKIP and not d.startswith("."))
            for name in sorted(names):
                path = Path(base) / name
                if path.is_file() and not path.is_symlink():
                    yield path.relative_to(root), None


def identifiers(text, path):
    if path.suffix != ".py":
        # This is a key scanner, not a config interpreter. Never export assigned values.
        for i, line in enumerate(text.splitlines(), 1):
            match = re.match(r"""\s*["']?(?:\w+\.)*([A-Za-z_]\w*)["']?\s*[:=]""", line)
            if match:
                yield i, match.group(1)
        return
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield node.lineno, node.name
        elif isinstance(node, ast.Attribute):
            yield node.lineno, node.attr
        elif isinstance(node, ast.Name):
            yield node.lineno, node.id
        elif isinstance(node, ast.arg):
            yield node.lineno, node.arg
        elif isinstance(node, ast.keyword) and node.arg:
            yield node.lineno, node.arg
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            if isinstance(node.slice.value, str):
                yield node.slice.lineno, node.slice.value
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "add_argument":
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        yield arg.lineno, arg.value.lstrip("-").replace("-", "_")


def harvest(root, repo=None):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Expected a checkout directory")
    if repo and not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise ValueError("Expected --repo OWNER/REPOSITORY")
    commit = git(root, "rev-parse", "HEAD").decode().strip() if (root / ".git").exists() else None
    graph = dict(repo=repo or root.name, commit=commit, l1={}, l2={}, evidence={}, edges=[],
                 reverse_edge_indices={}, source_sha256={}, skipped=[], kind="static-draft")
    for relative, sha in files(root, commit):
        path = relative.as_posix()
        if relative.suffix not in SUFFIXES or any(x.startswith(".") or x in SKIP for x in relative.parts):
            continue
        if re.search(r"secret|password|credential|private_key|tokenizer|lock\.json", path, re.I):
            continue
        size = int(git(root, "cat-file", "-s", sha)) if sha else (root / relative).stat().st_size
        if size > 2_000_000:
            graph["skipped"].append(dict(path=path, reason="size"))
            continue
        data = git(root, "cat-file", "blob", sha) if sha else (root / relative).read_bytes()
        matches = defaultdict(set)
        try:
            text = data.decode("utf-8")
            lines = text.splitlines()
            for number, raw in identifiers(text, relative):
                key = raw.lower()
                if key in SIGNALS:
                    matches[key].add(number)
        except (UnicodeError, SyntaxError, RecursionError):
            graph["skipped"].append(dict(path=path, reason="parse"))
            continue
        if matches:
            graph["source_sha256"][path] = digest(data)
        for key, numbers in sorted(matches.items()):
            book = "inspect_" + key
            if book not in graph["l2"]:
                checks = [TOPICS[t].check for t in SIGNALS[key]]
                graph["l2"][book] = dict(
                    id=book, question=f"Where does this repository reference {key}?",
                    answer=f"The linked locations mention {key}. Trace the active path before changing it.",
                    action=f"Resolve {key} in the selected model and its effective configuration.",
                    check=" ".join(checks), status="needs-review")
                for parent in SIGNALS[key]:
                    if parent not in graph["l1"]:
                        graph["l1"][parent] = dict(id=parent, question=TOPICS[parent].question, branches=[])
                    graph["l1"][parent]["branches"].append({"condition": key.replace("_", " ")})
                    link(graph, parent, book, "routes_to", "Identifier matches a decision template")
            card = "src_" + digest(f"{path}\n{key}".encode())[:16]
            spans = []
            for number in sorted(numbers):
                span = dict(path=path, first=number, last=number,
                            span_sha256=digest(lines[number - 1].encode()))
                if repo and commit:
                    span["url"] = f"https://github.com/{repo}/blob/{commit}/{quote(path)}#L{number}"
                spans.append(span)
            graph["evidence"][card] = dict(
                id=card, title=f"{key} in {relative.name}", kind="reference",
                claim=f"Static match for {key} in {path}.", spans=spans,
                limit="Confirm the active model, overrides and runtime behavior.")
            link(graph, book, card, "supported_by", "Static match")
    if not graph["l2"]:
        raise ValueError(
            "No supported modeling signals. Extend core/taxonomy.py first."
        )
    validate(graph)
    return graph
