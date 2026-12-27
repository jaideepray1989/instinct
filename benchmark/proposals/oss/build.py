"""Measure OSS decisions locally. Default to checking the published snapshot, never overwriting it."""

import argparse
import importlib
import importlib.metadata
import json
import math
import os
import platform
import random
import subprocess
import zlib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import bench

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[key] = "1"


# The historical cosine ranking has near ties. Different OpenBLAS kernels
# change their order on the first seed. Use the verified kernel only where
# the CPU supports it, before importing NumPy, and respect an explicit override.
if platform.machine() == "x86_64" and Path("/proc/cpuinfo").is_file():
    flags = set(Path("/proc/cpuinfo").read_text().split())
    if {"avx2", "fma"} <= flags:
        os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
    # The trustworthiness metric sorts tied pixel distances with np.argsort.
    # Its AVX-512 implementation breaks exact ties in a different order.
    if "avx512f" in flags:
        os.environ.setdefault(
            "NPY_DISABLE_CPU_FEATURES",
            "AVX512F,AVX512CD,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL",
        )


def snapshot(row, module, number, release):
    track = bench.SUITES[module]
    slug = row["slug"]
    cid = f"oss-{track[0]}{number:03d}"
    higher = row["higher"]
    direction = "higher" if higher else "lower"
    baseline, base = row["baseline"]
    variants = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", row["variants"]))
    series = {
        "base": list(map(float, base)),
        **{k: list(map(float, v[-1])) for k, v in variants.items()},
    }
    means, winner, support, n = bench.summarize(series, higher)
    m = {
        "module": module,
        "slug": slug,
        "metric": row["metric"],
        "direction": direction,
        "values": series,
        "protocol": row["protocol"],
        "support": support,
    }
    if 2 * support <= n:
        # Do not use unstable leaders as scored questions. Keep the measurements for audit.
        release["screened_out"].append(
            {**m, "arms": [baseline, *[v[0] for v in variants.values()]]}
        )
        return None
    c = {
        "id": cid,
        "track": track,
        "group": "oss-" + module,
        **{k: row[k] for k in ("domain", "situation", "objective", "constraints")},
    }
    arms = []
    for k, (name, match, exclude, idea, _) in variants.items():
        effect = round((means[k] - means["base"]) * (1 if higher else -1), 9)
        arms.append(
            {
                "id": k,
                "name": name,
                "match": match,
                "not_match": exclude,
                "effect": effect,
                "direction": "positive"
                if effect > 0
                else "negative"
                if effect < 0
                else "none",
                "measured_value": means[k],
                "source_row": f"measurements.jsonl / {cid} / values.{k}",
            }
        )
    answer = {
        "id": cid,
        "winners": [winner],
        "design": "head_to_head",
        "metric": row["metric"],
        "metric_direction": direction,
        "effect_unit": row["metric"] + (" increase" if higher else " reduction"),
        "baseline_name": baseline,
        "baseline_value": means["base"],
        "interventions": arms,
        "source": bench.source(release["revision"], release["date"], module, slug),
        "evidence": [
            row["protocol"],
            f"Arm {winner} leads on the mean and ranks first or tied first in {support} of {n} paired observations.",
        ],
        "notes": row["notes"],
        "canary": bench.CANARY,
    }
    rng = random.Random(cid)
    other = rng.choice([k for k in variants if k != winner])
    labels = [winner, other, "NONE"]
    rng.shuffle(labels)
    gold = [
        {
            "case_id": cid,
            "item": j,
            "idea": row["miss"] if k == "NONE" else variants[k][3],
            "label": k,
            "is_winner": k == winner,
            "canary": bench.CANARY,
        }
        for j, k in enumerate(labels, 1)
    ]
    return c, answer, gold, {"id": cid, **m}


# These historical cases used the private retrieval corpus or trial ledgers.
EXTERNAL_CASES = {f"oss-q{i:03d}" for i in range(1, 14)} | {
    f"oss-p{i:03d}" for i in (1, 6, 13, 16, 17, 18, 19)
}


def public_subset(rows):
    return {
        key: [r for r in values if r.get("id", r.get("case_id")) not in EXTERNAL_CASES]
        for key, values in rows.items()
    }


def run(revision, date, assets=None):
    import sklearn
    from threadpoolctl import threadpool_info, threadpool_limits

    packages = [
        s.split("==")[0]
        for s in (bench.ROOT / "requirements.txt").read_text().splitlines()
        if s and not s.startswith("#")
    ]
    cpu = platform.processor()
    if Path("/proc/cpuinfo").is_file():
        cpu = next(
            (
                s.split(":", 1)[1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            cpu,
        )
    release = {
        "revision": revision,
        "date": date,
        "screened_out": [],
        "inputs": {},
        "experiments": {},
        "python": platform.python_version(),
        "platform": platform.system() + " " + platform.machine(),
        "cpu": cpu,
        "zlib": zlib.ZLIB_RUNTIME_VERSION,
        "packages": {name: importlib.metadata.version(name) for name in packages},
    }
    rows = {key: [] for key in bench.FILES}
    numbers = Counter()
    if assets is None:
        # Omitted cases must leave holes in the numbering. Calibration shuffles
        # and proposal comparisons depend on stable IDs across editions.
        public_ids = {
            (m["module"], m["slug"]): int(m["id"][-3:])
            for m in bench.core.read_jsonl(bench.DATA / "measurements.jsonl")
            if m["id"] not in EXTERNAL_CASES
        }
    modules = {
        name: importlib.import_module("experiments." + name) for name in bench.SUITES
    }
    with threadpool_limits(limits=1):
        release["threads"] = [
            {k: t[k] for k in ("internal_api", "version", "num_threads")}
            for t in threadpool_info()
        ]
        for name, module in modules.items():
            release["experiments"][name] = bench.sha(Path(module.__file__))
            if name in {"ranking", "runtime", "storage"}:
                if assets is not None:
                    for filename in module.ASSETS:
                        release["inputs"]["modelgrove/assets/" + filename] = bench.sha(
                            assets / filename
                        )
                experiments = module.generate(assets)
            else:
                for path in module.ASSETS:
                    root = Path(sklearn.__file__).parents[1]
                    release["inputs"][path.relative_to(root).as_posix()] = bench.sha(
                        path
                    )
                experiments = module.generate()
            before = len(rows["cases"])
            for row in experiments:
                track = bench.SUITES[name]
                number = (
                    numbers[track] + 1
                    if assets is not None
                    else public_ids.get((name, row["slug"]), 0)
                )
                result = snapshot(row, name, number, release)
                if result is not None:
                    bench.require(
                        number, f"Previously excluded case passed: {row['slug']}"
                    )
                    numbers[track] += 1
                    for key, value in zip(bench.FILES, result):
                        rows[key].extend(value if key == "judge_gold" else [value])
            print(f"{name}: {len(rows['cases']) - before} retained", flush=True)
    release["counts"] = bench.counts(rows)
    bench.verify_rows(rows, release, minimum=86 if assets is None else 100)
    return rows, release


def write(out, rows, release):
    out.mkdir(parents=True, exist_ok=False)
    release["sha256"] = {}
    for key, records in rows.items():
        path = out / (key + ".jsonl")
        path.write_text(
            "".join(
                json.dumps(
                    r, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                )
                + "\n"
                for r in records
            ),
            encoding="utf-8",
        )
        release["sha256"][key] = bench.sha(path)
    (out / "release.json").write_text(
        json.dumps(release, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    bench.validate(out)


def reproduce(assets):
    old = bench.validate()
    saved = bench.load(bench.DATA / "release.json")
    if assets is None:
        old = public_subset(old)
        saved["inputs"] = {
            k: v
            for k, v in saved["inputs"].items()
            if not k.startswith("modelgrove/assets/")
        }
        saved["counts"] = bench.counts(old)
        print(
            f"Recomputing {len(old['cases'])} cases. The other {len(EXTERNAL_CASES)} use saved measurements only.",
            flush=True,
        )
    rows, release = run(saved["revision"], saved["date"], assets)
    for field in ("inputs", "experiments", "packages", "counts"):
        bench.require(release[field] == saved[field], f"changed {field}")
    bench.require(
        rows["cases"] == old["cases"] and rows["judge_gold"] == old["judge_gold"],
        "changed prompts or fixtures",
    )
    for m, ref, ans, expected in zip(
        rows["measurements"], old["measurements"], rows["answers"], old["answers"]
    ):
        cid = m["id"]
        bench.require(
            m["slug"] == ref["slug"] and ans["winners"] == expected["winners"],
            f"{cid}: different winner",
        )
        if m["module"] == "runtime":
            continue
        for label, values in ref["values"].items():
            actual = m["values"][label]
            bench.require(
                len(actual) == len(values)
                and all(
                    math.isclose(x, y, abs_tol=1e-8, rel_tol=1e-7)
                    for x, y in zip(actual, values)
                ),
                f"{cid}/{label}: measurement drift",
            )
    print(
        "Deterministic measurements and CPU timing winners reproduced for the selected cases."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, help="Build a new snapshot in an unused directory instead"
    )
    parser.add_argument(
        "--assets",
        type=Path,
        help="Optional directory of authorized original inputs for all cases",
    )
    args = parser.parse_args()
    if args.assets is not None:
        inputs = bench.load(bench.DATA / "release.json")["inputs"]
        for name, digest in inputs.items():
            if name.startswith("modelgrove/assets/"):
                path = args.assets / Path(name).name
                if not path.is_file() or bench.sha(path) != digest:
                    parser.error(f"Missing or mismatched input: {path}")
    if args.out:
        if args.assets is None:
            parser.error(
                "--out requires --assets for a complete snapshot. Omit both to check the public subset."
            )
        if args.out.exists():
            parser.error("Choose a new output directory.")
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=bench.ROOT, text=True
        ).strip()
        if subprocess.check_output(
            ["git", "status", "--porcelain", "--", "experiments"], cwd=bench.ROOT
        ):
            parser.error("Commit the experiment code before citing it.")
        write(
            args.out,
            *run(revision, datetime.now(timezone.utc).date().isoformat(), args.assets),
        )
    else:
        reproduce(args.assets)
