from base import IDS, engine


def group(t):
    s = t.source.lower()
    for prefix, label in [
        ("wine", "Wine"),
        ("breast cancer", "Breast cancer"),
        ("diabetes", "Diabetes"),
        ("python", "Python"),
        ("16-token", "16-token"),
        ("digit", "Digits"),
    ]:
        if prefix in s:
            return label
    return t.family + " simulation"


if __name__ == "__main__":
    from collections import defaultdict

    out = defaultdict(list)
    for k, v in IDS.items():
        out[group(engine.TASKS[v])].append(k)
    print(dict(out))
    for k, v in IDS.items():
        if k[1:] in [
            "13",
            "14",
            "15",
            "16",
            "17",
            "18",
            "19",
            "20",
            "21",
        ] and k.startswith("P"):
            print(k, engine.TASKS[v].source[:96])
