"""Assemble the tracked checkout, verified Python artifacts and offline guide.

Run with Python 3.12 in a clean checkout after the checks in docs/release.md.
"""

import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from core import __version__
from scripts.check_distribution import PACKAGE, artifact
from scripts.check_docs import ROOT


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assemble(directory, revision):
    # Only committed files and the two expected artifacts may enter the bundle.
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / f"Instinct-{__version__}"
        tar = Path(tmp) / "source.tar"
        subprocess.run(
            ["git", "archive", revision, "--format=tar", "-o", tar],
            cwd=ROOT,
            check=True,
        )
        with tarfile.open(tar) as archive:
            archive.extractall(source, filter="data")
        dist = source / "dist"
        dist.mkdir()
        wheel = artifact(directory, f"{PACKAGE}-{__version__}-*.whl")
        sdist = artifact(directory, f"{PACKAGE}-{__version__}.tar.gz")
        with ZipFile(wheel) as package:
            source_package = source / "core"
            expected = {
                f"{PACKAGE}/{f.relative_to(source_package).as_posix()}": f
                for f in source_package.rglob("*")
                if f.is_file()
            }
            included = {
                name for name in package.namelist() if name.startswith(f"{PACKAGE}/")
            }
            if included != expected.keys() or any(
                package.read(name) != path.read_bytes()
                for name, path in expected.items()
            ):
                raise ValueError(
                    "Wheel contents differ from the committed source. Rebuild the distributions."
                )
        for path in (wheel, sdist):
            shutil.copyfile(path, dist / path.name)
        env = {
            k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}
        }
        for command in (["scripts.leaderboard", "--check"], ["scripts.build_manual"]):
            subprocess.run(
                [sys.executable, "-B", "-m", *command],
                cwd=source,
                env=env,
                check=True,
            )
        (source / "REVISION").write_text(revision + "\n", encoding="ascii")
        files = sorted(p for p in source.rglob("*") if p.is_file())
        manifest = source / "SHA256SUMS"
        manifest.write_text(
            "".join(
                f"{digest(p)}  {p.relative_to(source).as_posix()}\n" for p in files
            ),
            encoding="utf-8",
        )
        output = directory / (source.name + ".zip")
        with ZipFile(output, "x", compression=ZIP_DEFLATED) as bundle:
            for path in [*files, manifest]:
                bundle.write(path, path.relative_to(source.parent))
        print(f"{digest(output)}  {output.name}")


if __name__ == "__main__":
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    subprocess.run(["git", "diff", "--quiet", revision, "--"], cwd=ROOT, check=True)
    assemble(ROOT / "dist", revision)
