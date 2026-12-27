"""Keep the reader's edition aligned with the released cases and their evidence."""

import json
import posixpath
import re
import unittest
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from urllib.parse import urlsplit

from benchmark.proposals import pages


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
        self.assertEqual(len(self.cases), 178)
        self.assertEqual(
            set(self.files),
            {p.relative_to(pages.PAGES).as_posix() for p in pages.PAGES.rglob("*.md")},
        )
        for name, content in self.files.items():
            with self.subTest(file=name):
                self.assertEqual(
                    (pages.PAGES / name).read_text(encoding="utf-8"), content
                )
        links = re.findall(r"\]\(([^)]+/[a-z0-9-]+\.md)\)", self.files["README.md"])
        self.assertEqual(links, [c.path for c in self.cases])

    def test_track_and_family_indexes(self):
        counts = Counter()
        folders = defaultdict(list)
        for c in self.cases:
            track, family, file = c.path.split("/")
            self.assertEqual(
                track, {"quality": "quality", "performance": "perf"}[c.prompt["track"]]
            )
            self.assertEqual(family, c.guide["family"])
            self.assertEqual(file, c.id + ".md")
            counts[track] += 1
            folders[track, family].append(file)
        self.assertEqual(counts, {"quality": 141, "perf": 37})
        for track in counts:
            self.assertIn(f"]({track}/README.md)", self.files["README.md"])
            for family in ("slm", "gr"):
                self.assertIn((track, family), folders)
        for (track, family), files in folders.items():
            self.assertIn(f"]({family}/README.md)", self.files[f"{track}/README.md"])
            index = self.files[f"{track}/{family}/README.md"]
            self.assertEqual(re.findall(r"\]\(([a-z0-9-]+\.md)\)", index), files)

    def test_previous_and_next_across_folders(self):
        for i, c in enumerate(self.cases):
            with self.subTest(case=c.id):
                parent = posixpath.dirname(c.path)
                footer = self.files[c.path].splitlines()[-1]
                links = [
                    posixpath.normpath(posixpath.join(parent, path))
                    for path in re.findall(r"\]\(([^)]+)\)", footer)
                ]
                self.assertEqual(
                    links,
                    [
                        *([self.cases[i - 1].path] if i else []),
                        "README.md",
                        *([self.cases[i + 1].path] if i + 1 < len(self.cases) else []),
                    ],
                )

    def test_catalog_links_to_every_oss_case(self):
        catalog = (pages.ROOT / "oss/catalog.md").read_text(encoding="utf-8")
        paths = re.findall(r"\]\(\.\./cases/([^)]+\.md)\)", catalog)
        self.assertCountEqual(paths, [c.path for c in self.cases if c.suite == "oss"])

    def test_prompts_interventions_and_sources(self):
        for case in self.cases:
            with self.subTest(case=case.id):
                text = self.files[case.path]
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
                        if case.suite == "oss":
                            target = (pages.ROOT / "oss/data" / url).resolve()
                            self.assertEqual(
                                target.parent, pages.ROOT / "oss/experiments"
                            )
                            self.assertIn(
                                f"](../../../oss/experiments/{target.name}#L", text
                            )
                        else:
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
                    page = pages.PAGES / name
                    path = (page.parent / link.path).resolve() if link.path else page
                    self.assertTrue(path.is_file())
                    if link.fragment and path.suffix == ".jsonl":
                        self.assertRegex(link.fragment, r"^L[1-9]\d*$")
                        row = int(link.fragment[1:]) - 1
                        self.assertEqual(source_ids(path)[row], Path(name).stem)
                    elif link.fragment and path.suffix == ".py":
                        match = re.fullmatch(r"L(\d+)-L(\d+)", link.fragment)
                        self.assertIsNotNone(match)
                        first, last = map(int, match.groups())
                        self.assertTrue(
                            1 <= first <= last <= len(path.read_text().splitlines())
                        )
                    elif link.fragment:
                        self.assertEqual(path, pages.PAGES / "README.md")
                        self.assertIn(link.fragment, anchors)
