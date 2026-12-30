"""Exploratory. Compare Plateau candidates to their own four-option independent draft."""

from adapters import DRAWS
from analyze import save
from base import read
from execute import P


def describe():
    choices = read("choices.json")
    table = []
    for d in DRAWS:
        draft = read("decisions/draft" + d + ".json")
        for a in "BCD":
            j = a + d
            alt = read("decisions/alt" + j + ".json")
            for k in P:
                r = read(f"locks/{j}/{k}.json")
                s = read(f"results/{j}/{k}.json")
                prior = {c for c, h in draft[k]}
                for i, (c, h) in enumerate(alt[k], 1):
                    picked = choices[j][k][1]["origin"] == "alternative" + str(i)
                    selected = picked and r["lock"]["selected"] == 6
                    table.append(
                        {
                            "arm": a,
                            "draw": d,
                            "id": k,
                            "task": r["task"],
                            "family": r["task"].split(".")[1],
                            "slot": i,
                            "code": c,
                            "absent_from_draft": int(c not in prior),
                            "chosen_for_edit": int(picked),
                            "selected_on_validation": int(selected),
                            "confirmed_as_selected": int(
                                selected and s["plateau"]["confirmed"]
                            ),
                        }
                    )
    save("novelty", table)
    for a in "BCD":
        for v in (0, 1):
            matching = [
                r for r in table if r["arm"] == a and r["absent_from_draft"] == v
            ]
            print(
                a,
                "outside draft",
                v,
                len(matching),
                *[
                    sum(r[f] for r in matching)
                    for f in [
                        "chosen_for_edit",
                        "selected_on_validation",
                        "confirmed_as_selected",
                    ]
                ],
            )


if __name__ == "__main__":
    describe()
