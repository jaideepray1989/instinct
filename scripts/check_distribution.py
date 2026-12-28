"""Check local artifacts from `python -m build` in a clean, offline environment."""

import argparse
import json
import os
import subprocess
import sys
import tarfile
from email.parser import BytesParser
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

PACKAGE = "instinct_core"


def artifact(directory, pattern):
    matches = list(directory.glob(pattern))
    if len(matches) != 1:
        raise SystemExit(f"Expected one {pattern} in {directory}, found {len(matches)}")
    return matches[0].resolve()


def check(directory, work):
    sdist = artifact(directory, f"{PACKAGE}-*.tar.gz")
    wheel = artifact(directory, f"{PACKAGE}-*.whl")
    name = sdist.name.removesuffix(".tar.gz")
    source = work / "source" / name
    with tarfile.open(sdist) as archive:
        archive.extractall(source.parent, filter="data")
    with ZipFile(wheel) as package:
        info = f"{name}.dist-info"
        if {path.split("/")[0] for path in package.namelist()} != {PACKAGE, info}:
            raise SystemExit("Unexpected top-level wheel contents")
        if any(
            (source / folder / "assets").exists() for folder in ("core", "modelgrove")
        ) or any(path.startswith(f"{PACKAGE}/assets/") for path in package.namelist()):
            raise SystemExit("Legacy assets must be absent from the wheel and sdist")
        metadata = BytesParser().parsebytes(package.read(f"{info}/METADATA"))
        if metadata["License-Expression"] != "Apache-2.0":
            raise SystemExit("Missing or unexpected wheel license expression")
        for filename in ("LICENSE", "THIRD_PARTY.md"):
            packaged = package.read(f"{info}/licenses/{filename}")
            if packaged != (source / filename).read_bytes():
                raise SystemExit(
                    f"{filename} differs between wheel and source distribution"
                )

    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)

    def run(*args, capture=False):
        result = subprocess.run(
            args,
            cwd=work,
            env=env,
            check=True,
            text=True,
            stdout=subprocess.PIPE if capture else None,
        )
        if capture:
            return result.stdout.strip()

    run(sys.executable, "-I", "-m", "venv", "venv")
    binary = work / "venv" / ("Scripts" if os.name == "nt" else "bin")
    python = binary / ("python.exe" if os.name == "nt" else "python")
    cli = binary / ("instinct.exe" if os.name == "nt" else "instinct")
    pip = (python, "-I", "-m", "pip", "--isolated", "--no-cache-dir")
    run(*pip, "install", "--no-index", "--no-deps", wheel)
    run(*pip, "check")
    expected = f"instinct {metadata['Version']}"
    for command in ((cli,), (python, "-I", "-m", PACKAGE)):
        if run(*command, "--version", capture=True) != expected:
            raise SystemExit(f"CLI version differs from {expected}")

    # Only the test directory is added to sys.path. Imports must use the wheel.
    run(python, "-I", "-m", "unittest", "discover", "-s", source / "tests", "-v")
    run(cli, "verify", "sequence", "--source", source)
    for command in ("demo", "benchmark", "impact"):
        run(cli, command)
    seed = json.loads(run(cli, "memory", "seed", capture=True))
    if seed["inserted"] != 60 or seed["skipped"] != 0:
        raise SystemExit(f"Unexpected tutorial simulation: {seed}")
    hits = json.loads(
        run(cli, "ask", "sequence", "learning rate", "-k", "1", capture=True)
    )
    if not hits or hits[0]["playbook"]["id"] != "lr":
        raise SystemExit("Unusable installation of the sequence tutorial")
    print(f"Verified {expected} in a clean environment")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("dist"))
    with TemporaryDirectory(prefix="instinct-check-") as temporary:
        check(parser.parse_args().directory, Path(temporary))
