"""Report study accounting from public artifacts, with no inference-token estimates."""

import json

from adapters import DRAWS
from reader import ROOT, get


def summarize():
    counts = {}
    for what, folder in [
        ("distinct_new_validation", "cache"),
        ("distinct_private", "private/cache"),
    ]:
        files = list((ROOT / folder).glob("*/*.json"))
        if not files:
            continue
        fits = [fit for f in files for fit in get(f)["fits"]]
        counts[what] = {
            "programs": len(files),
            "fits": len(fits),
            "cpu_seconds": round(sum(x["cpu_seconds"] for x in fits), 3),
        }
    starter = [
        fit
        for path in (ROOT / "public/start").glob("I*.json")
        for fit in get(path)["trials"][0]["validation"]["fits"]
    ]
    counts["fresh_starter"] = {
        "programs": len(starter) // 2,
        "fits": len(starter),
        "cpu_seconds": round(sum(x["cpu_seconds"] for x in starter), 3),
    }
    counts["contexts"] = {
        "plain": 3,
        "proposers": 9,
        "reviewers": 9,
        "continuations": 3,
    }
    counts["researcher_model"] = "gpt-6.3-astra"
    counts["reasoning_effort"] = "max"
    counts["policy_response_bytes"] = {}
    for a in "BCD":
        jobs = [a + d for d in DRAWS]
        files = [
            f"decisions/{stage}{j}.json"
            for stage in ["recall", "reflect", "alt"]
            for j in jobs
        ]
        files.extend(
            [
                "decisions/vote" + get("mapping/" + j + ".json")["file"] + ".json"
                for j in jobs
            ]
        )
        counts["policy_response_bytes"][a] = sum(
            len(json.dumps(get(f), ensure_ascii=False, separators=(",", ":")).encode())
            for f in files
        )
    counts["followups"] = sum(len(get("packets/last" + d + ".json")) for d in DRAWS)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    summarize()
