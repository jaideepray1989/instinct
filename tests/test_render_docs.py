"""The optional Markdown renderer must preserve evidence links and work offline."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

HAS_MARKDOWN = find_spec("markdown_it") is not None
if HAS_MARKDOWN:
    from scripts.render_docs import render


@unittest.skipUnless(HAS_MARKDOWN, "Requires the optional Markdown documentation tools")
class ManualPage(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write(self, name, body=""):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
        return path

    def test_manual_navigation_and_evidence_links(self):
        self.write("README.md", "# Welcome")
        self.write("docs/study notes.md", "# Results")
        self.write("archive/README.md")
        self.write("scores.jsonl")
        self.write("docs/chart.svg")
        page = self.write(
            "docs/index.md",
            """# Train `ML` &amp; **evaluate**
[Home](/README.md#welcome)
[Results](study%20notes.md#results)
[Archive](../archive/README.md)
[Evidence](../scores.jsonl#L2-L4)
![Results](chart.svg)
[Details](#first-run-1)

## First run!
## First run!
""",
        )
        title, body = render(page, self.root)
        self.assertEqual(title, "Train ML & evaluate")
        self.assertIn('href="../README.html#welcome"', body)
        self.assertIn('href="study%20notes.html#results"', body)
        self.assertIn('href="../../../archive/README.md"', body)
        self.assertIn('href="../../../scores.jsonl#L2-L4"', body)
        self.assertIn('src="../../../docs/chart.svg"', body)
        self.assertIn('href="#first-run-1"', body)
        self.assertIn('id="first-run"', body)
        self.assertIn('id="first-run-1"', body)

    def test_disclosures_and_tables_preserve_code_as_text(self):
        page = self.write(
            "notes.md",
            """<details><summary>Model</summary>

| Input | Change |
|:---|---:|
| x | ~~raw~~ |

```python
print('<details>')
```

</details>
""",
        )
        title, body = render(page, self.root)
        self.assertEqual(title, "notes")
        self.assertIn("<details><summary>Model</summary>", body)
        self.assertIn("</details>", body)
        self.assertIn("<table>", body)
        self.assertIn("<s>raw</s>", body)
        self.assertIn("&lt;details&gt;", body)
        self.assertNotIn("style=", body)

    def test_no_external_images_active_html_or_unsafe_urls(self):
        page = self.write(
            "README.md",
            """[![CI](https://cdn.example.com/status.svg)](https://ci.example.com)
![Tracking](//cdn.example.com/pixel)
![Inline](data:image/png;base64,aQ==)
[Outside](../private.txt)
[Code](javascript:alert(1))
[URL](https://example.com/paper)

<details ontoggle="alert(1)"><summary>Unsafe</summary>

<script src="danger.js"></script>

Text <img src="remote" onerror="alert(1)"> here.
""",
        )
        _, body = render(page, self.root)
        self.assertIn('href="https://example.com/paper"', body)
        for unsafe in (
            "<img",
            "<script",
            "ontoggle",
            "onerror",
            "cdn.example",
            "ci.example",
            "private.txt",
            'href="javascript:',
        ):
            self.assertNotIn(unsafe, body)
