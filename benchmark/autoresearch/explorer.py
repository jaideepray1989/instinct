"""Write a standalone, offline viewer for a validated result card."""

import json
from pathlib import Path

from . import catalog

TEMPLATE = Path(__file__).with_name("explorer.html")


def write(card, output):
    index = catalog.read()
    metadata = {
        key: {
            **{
                field: index["tasks"][key][field]
                for field in ("track", "metric", "prefix")
            },
            **catalog.describe(index, key),
        }
        for key in card["plan"]["tasks"]
    }
    # Escape markup delimiters even inside a non-executable script tag.
    payload = json.dumps(
        {**card, "tasks": metadata}, allow_nan=False, separators=(",", ":")
    )
    payload = (
        payload.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    )
    html = TEMPLATE.read_text(encoding="utf-8").replace("<!--MEASUREMENTS-->", payload)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(html)
