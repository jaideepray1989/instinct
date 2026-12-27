import tempfile
import unittest
from pathlib import Path

from scripts.check_docs import check


class Documentation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def write(self, name, body):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")

    def test_checkout(self):
        _, _, errors = check()
        self.assertEqual(errors, [], "\n".join(errors))

    def test_sections_and_sources(self):
        self.write(
            "docs/one page.md", "# First run!\n## Train `Model`\n## Train Model\n"
        )
        self.write("archive/raw.txt", "one\ntwo")
        self.write(
            "docs/two.md",
            """# Results
[Run](one%20page.md#first-run) [Train](<one page.md#train-model> "Title")
[Again](one%20page.md#train-model-1) [Top](#results)
[Source](../archive/raw.txt#L1-L2)
[ref]: /archive/raw.txt#L2
""",
        )
        self.assertEqual(check(self.root), (2, 6, []))

    def test_ignores_examples_external_links_and_unmaintained_pages(self):
        for folder in ("archive", "build", "dist", ".git", ".venv"):
            self.write(folder + "/test.md", "[missing](file.md)")
        self.write("env/pyvenv.cfg", "")
        self.write("env/installed.md", "[missing](file.md)")
        self.write(
            "README.md",
            """`[path](x)` [web](https://example.org) [mail](mailto:a@b)
    [indented](x)
````markdown
```
[test](x)
````
~~~python
[example](x)
~~~
""",
        )
        self.assertEqual(check(self.root), (1, 0, []))

    def test_reports_all_failures_with_source_lines(self):
        self.write(
            "README.md",
            """[bad](#absent) ![image](oops.png)
[broken](%2E%2E/outside)
[range](README.md#L1-L4)
""",
        )
        self.assertEqual(
            check(self.root)[2],
            [
                "README.md:1: missing section in #absent",
                "README.md:1: missing path in oops.png",
                "README.md:2: escapes the repository in %2E%2E/outside",
                "README.md:3: invalid line range in README.md#L1-L4",
            ],
        )

    def test_symlink_cannot_bypass_checkout_boundary(self):
        try:
            (self.root / "outside").symlink_to(
                self.root.parent, target_is_directory=True
            )
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        self.write("README.md", "[directory](outside)")
        self.assertEqual(
            check(self.root)[2], ["README.md:1: escapes the repository in outside"]
        )
