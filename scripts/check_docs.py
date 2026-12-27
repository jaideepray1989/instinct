"""Check local Markdown links, section names and GitHub line ranges offline.

Run `python scripts/check_docs.py` from the repository root.
Covers the one-line inline links, reference definitions and ATX (#) headings
used in our documentation. Archived inputs can be targets but are not edited
or linted as first-party documentation.
"""

import os
import re
import sys
from functools import cache
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
SKIP = {"archive", "build", "dist", "node_modules", "venv", "__pycache__"}
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
CODE = re.compile(r"(`+)(.+?)\1")
DEST = r"(?P<destination><[^>]+>|(?:[^()\s]|\([^()]*\))+)"
LINK = re.compile(
    r"\[(?P<label>[^\]]*)\]\(\s*" + DEST + r"""(?:\s+["'].*?["'])?\s*\)"""
)
REFERENCE = re.compile(r"^ {0,3}\[[^\]]+\]:\s*" + DEST)
HEADING = re.compile(r"^ {0,3}#{1,6}\s+(.+?)\s*#*\s*$")
LINES = re.compile(r"L(\d+)(?:-L(\d+))?")


def documents(root):
    for folder, dirs, files in os.walk(root):
        if "pyvenv.cfg" in files:
            dirs.clear()
            continue
        dirs[:] = sorted(
            d
            for d in dirs
            if d not in SKIP and (not d.startswith(".") or d == ".github")
        )
        for name in sorted(files):
            path = Path(folder, name)
            if path.suffix.lower() == ".md" and not path.is_symlink():
                yield path


def prose(path):
    fence = ""
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        marker = FENCE.match(line)
        if fence:
            if (
                marker
                and marker[1].startswith(fence)
                and not line[marker.end() :].strip()
            ):
                fence = ""
        elif marker:
            fence = marker[1]
        elif not line.startswith(("    ", "\t")):
            yield number, line


def heading_id(title, names):
    """Assign each heading a unique anchor, shared with the offline renderer."""
    title = LINK.sub(r"\g<label>", title)
    base = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
    slug = base
    suffix = 0
    while slug in names:
        suffix += 1
        slug = f"{base}-{suffix}"
    names.add(slug)
    return slug


def anchors(path):
    names = set()
    for _, line in prose(path):
        heading = HEADING.match(line)
        if heading:
            heading_id(heading[1], names)
    return names


def destinations(line):
    plain = CODE.sub("", line)
    for match in LINK.finditer(plain):
        yield match["destination"].strip("<>")
    ref = REFERENCE.match(plain)
    if ref:
        yield ref["destination"].strip("<>")


def line_count(path):
    with path.open("rb") as source:
        return sum(1 for _ in source)


def check(root=ROOT):
    root = root.resolve()
    # Many case pages link to different lines of the same evidence file.
    sections, lengths = cache(anchors), cache(line_count)

    def problem(page, path, fragment):
        base = root if path.startswith("/") else page.parent
        target = (base / path.lstrip("/")).resolve() if path else page
        if not target.is_relative_to(root):
            return "escapes the repository"
        if not target.exists():
            return "missing path"
        if not fragment or not target.is_file():
            return None
        lines = LINES.fullmatch(fragment)
        if lines:
            if not 1 <= int(lines[1]) <= int(lines[2] or lines[1]) <= lengths(target):
                return "invalid line range"
        elif target.suffix.lower() == ".md" and fragment not in sections(target):
            return "missing section"
        return None

    pages = links = 0
    errors = []
    for page in documents(root):
        pages += 1
        for line_no, line in prose(page):
            for raw in destinations(line):
                try:
                    parts = urlsplit(raw)
                    if parts.scheme or parts.netloc:
                        continue
                    reason = problem(page, unquote(parts.path), unquote(parts.fragment))
                except (OSError, RuntimeError, ValueError) as error:
                    reason = f"invalid link ({error})"
                links += 1
                if reason:
                    errors.append(
                        f"{page.relative_to(root)}:{line_no}: {reason} in {raw}"
                    )
    return pages, links, errors


if __name__ == "__main__":
    pages, links, errors = check()
    for error in errors:
        print(error, file=sys.stderr)
    print(
        f"Checked {links} local links in {pages} Markdown files. Found {len(errors)} errors."
    )
    sys.exit(bool(errors))
