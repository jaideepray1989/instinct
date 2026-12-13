"""Use the previous experiment's pinned inputs, scorer and aggregate exporter unchanged."""
import runpy
import sys

from design import PREVIOUS

if __name__ == "__main__":
    name = sys.argv.pop(1)
    if name not in ("inputs", "evaluate", "aggregate"):
        raise ValueError(name)
    runpy.run_path(str(PREVIOUS/(name+".py")), run_name="__main__")
