"""Check reviewer and continuation response shape without accessing scores."""

import sys

from reader import get, valid


def check(uid):
    continuation = len(uid) == 1
    question = get("packets/" + ("last" if continuation else "review") + uid + ".json")
    answer = get("decisions/" + ("last" if continuation else "vote") + uid + ".json")
    assert set(answer) == set(question), set(answer) ^ set(question)
    for k, v in answer.items():
        if continuation:
            assert len(v) == 2 and len({c for c, h in v}) == 2, k
            assert all(
                isinstance(c, str) and valid(question[k], c) and h.strip() for c, h in v
            ), k
        else:
            order, why = v
            assert isinstance(order, list) and len(set(order)) == len(order), k
            assert set(order) <= {1, 2, 3} and why.strip(), k
    print("Validated", len(answer), "responses.")


if __name__ == "__main__":
    check(sys.argv[1])
