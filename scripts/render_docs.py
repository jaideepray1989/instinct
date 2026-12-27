"""Render one page of the offline manual, retaining links to checkout evidence."""

import os
import re
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit

from markdown_it import MarkdownIt

from scripts.check_docs import documents, heading_id

# Only the exact disclosure markup used by case pages is allowed through.
# In particular no attributes, nested markup, or raw inline HTML are trusted.
DISCLOSURE = re.compile(r"(?:<details>\s*)?(?:<summary>[^<>]*</summary>)?|</details>")
MARKDOWN = MarkdownIt("commonmark", {"html": True}).enable(["table", "strikethrough"])


@lru_cache(maxsize=1)
def manual_pages(root):
    """Index the checkout once per build, using the link checker's exclusions."""
    return frozenset(documents(root))


def rewrite(url, page, root, image=False):
    """Map a source URL to a relative URL from build/manual/<page>.html."""
    parts = urlsplit(url)
    if parts.scheme or parts.netloc:
        if not image and parts.scheme in {"http", "https", "mailto"}:
            return url
        return None
    if not parts.path:
        return None if image else url

    path = unquote(parts.path)
    if "\x00" in path or "\\" in path:
        return None
    base = root if path.startswith("/") else page.parent
    source = (base / path.lstrip("/")).resolve()
    if not source.is_relative_to(root):
        return None

    manual = root / "build" / "manual"
    destination = source
    if not image and source in manual_pages(root):
        destination = manual / source.relative_to(root).with_suffix(".html")
    directory = manual / page.parent.relative_to(root)
    relative = Path(os.path.relpath(destination, directory)).as_posix()
    return urlunsplit(("", "", quote(relative), parts.query, parts.fragment))


def inline_tokens(children, page, root):
    clean = []
    for token in children:
        if token.type == "html_inline":
            continue
        if token.type == "image":
            src = rewrite(token.attrs["src"], page, root, image=True)
            if src is None:
                continue
            token.attrSet("src", src)
        elif token.type == "link_open":
            href = rewrite(token.attrs["href"], page, root)
            if href is None:
                del token.attrs["href"]
            else:
                token.attrSet("href", href)
        elif token.type == "link_close" and clean and clean[-1].type == "link_open":
            clean.pop()  # Remove a badge link whose only image was remote.
            continue
        clean.append(token)
    return clean


def render(page: Path, root: Path) -> tuple[str, str]:
    """Return a plain text title and HTML body, without reading linked files."""
    page, root = page.resolve(), root.resolve()
    tokens = MARKDOWN.parse(page.read_text(encoding="utf-8"))
    names = set()
    title = ""
    for index, token in enumerate(tokens):
        if token.type == "html_block" and not DISCLOSURE.fullmatch(
            token.content.strip()
        ):
            token.content = ""
        elif token.type == "inline":
            token.children = inline_tokens(token.children, page, root)
        elif token.type == "heading_open":
            heading = tokens[index + 1]
            token.attrSet("id", heading_id(heading.content, names))
            if not title:
                title = "".join(
                    child.content
                    for child in heading.children
                    if child.type in ("text", "code_inline")
                ).strip()
        elif token.type in ("th_open", "td_open"):
            token.attrs.pop("style", None)
    body = MARKDOWN.renderer.render(tokens, MARKDOWN.options, {})
    return title or page.stem, re.sub(r"<p>\s*</p>\n?", "", body)
