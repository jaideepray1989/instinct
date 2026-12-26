"""Keep the reader's edition aligned with the released cases and their evidence."""

import json
import re
import unittest
from functools import cache
from urllib.parse import urlsplit

from benchmark.idea_bench import pages


@cache
def source_ids(path):
    return [
        json.loads(line)["id"] if line.strip() else None
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


class CasePages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = pages.load_cases()
        cls.files = pages.render()

    def test_committed_pages_are_current_and_linked_once(self):
        self.assertEqual(len(self.cases), 205)
        self.assertEqual(set(self.files), {p.name for p in pages.PAGES.glob("*.md")})
        for name, content in self.files.items():
            with self.subTest(file=name):
                self.assertEqual(
                    (pages.PAGES / name).read_text(encoding="utf-8"), content
                )
        links = re.findall(r"\]\(([a-z0-9-]+)\.md\)", self.files["README.md"])
        self.assertEqual(links, [c.id for c in self.cases])

    def test_prompts_interventions_and_sources(self):
        for case in self.cases:
            with self.subTest(case=case.id):
                text = self.files[f"{case.id}.md"]
                for field in (
                    case.prompt["situation"],
                    case.prompt["objective"],
                    *case.prompt["constraints"],
                ):
                    self.assertIn(field, text)
                self.assertIn(case.key["metric"], text)
                self.assertIn("## Measured results", text)
                self.assertIn("## Sources", text)
                for item in case.key["interventions"]:
                    label = item["id"]
                    self.assertIn(f"### {label}. {item['name']}", text)
                    self.assertIn(item["match"], text)
                    row = next(
                        line
                        for line in text.splitlines()
                        if line.startswith(f"| {label} |")
                    )
                    self.assertEqual("· Winner" in row, label in case.key["winners"])
                    if item["effect"] is None:
                        self.assertRegex(row, "size unavailable|Unmeasured")
                    else:
                        places = 3 if case.group == "oss-runtime" else None
                        self.assertIn(
                            pages.number(item["effect"], signed=True, places=places),
                            row.split("|")[-2],
                        )
                for url in case.links.values():
                    self.assertIn(f"]({url})", text)
                for field, url in case.key["source"].items():
                    if field.endswith("url"):
                        self.assertIn(f"]({url}", text)
                if case.samples:
                    self.assertIn(case.samples["protocol"], text)
                    self.assertIn("## Paired observations", text)

    def test_local_links_and_source_line_numbers(self):
        headings = set(re.findall(r"^#+ (.*)$", self.files["README.md"], re.MULTILINE))
        anchors = {title.lower().replace(" ", "-") for title in headings}
        for name, text in self.files.items():
            for target in re.findall(r"\]\(([^)\s]+)\)", text):
                link = urlsplit(target)
                if link.scheme:
                    continue
                with self.subTest(file=name, link=target):
                    path = pages.PAGES / (link.path or name)
                    self.assertTrue(path.is_file())
                    if link.fragment and path.suffix == ".jsonl":
                        self.assertRegex(link.fragment, r"^L[1-9]\d*$")
                        row = int(link.fragment[1:]) - 1
                        self.assertEqual(
                            source_ids(path)[row], name.removesuffix(".md")
                        )
                    elif link.fragment:
                        self.assertEqual(path, pages.PAGES / "README.md")
                        self.assertIn(link.fragment, anchors)
