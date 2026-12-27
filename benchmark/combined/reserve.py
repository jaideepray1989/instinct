"""Prepare an unscored plan packet or apply an author's complementary review."""

import argparse
import json
import sys

from modelgrove.memory.complementary import PROMPT, decide


def apply(packet, response):
    """Resolve idea texts only. Fitting the selected architecture is a separate step."""
    decision = decide(packet, response)
    index = decision["index"]
    reserve = response["candidates"][index]["text"] if index is not None else None
    original = list(packet["draft"])
    if len(original) == 5:
        selected = original + ([reserve] if reserve else [])
    else:
        selected = [original[0], reserve or original[1]]
    return dict(
        original=original, reserve=reserve, selected=selected, decision=decision
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Read plan parameters and attach paper evidence",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run an illustrative example without data or a model",
    )
    args = parser.parse_args()
    if args.demo and args.prepare:
        parser.error("Select one mode")
    try:
        if args.demo:
            packet = dict(
                trigger=True,
                draft=[
                    "Increase width",
                    "Add another head",
                    "Tie the item table",
                    "Normalize pooled history",
                    "Use item popularity",
                ],
                sources={},
            )
            review = dict(
                gap="All five drafts discard the order of a user's actions.",
                transfer="The task reports sequential purchases. This is a hypothesis without a measured precedent.",
                candidates=[
                    dict(
                        text="Replace average pooling with a GRU over the same item vectors.",
                        scores=[4, 4, 1, 4, 4],
                        source="Q",
                    ),
                    dict(
                        text="Downweight older events with a learned decay.",
                        scores=[3, 3, 1, 3, 4],
                        source="Q",
                    ),
                    dict(
                        text="Replace the mean with a coordinatewise maximum.",
                        scores=[2, 2, 1, 2, 4],
                        source="Q",
                    ),
                ],
            )
            result = apply(packet, review)
        elif args.prepare:
            from .complementary import plan

            params = json.load(sys.stdin)
            result = dict(prompt=PROMPT, packet=plan(**params), review=None)
        else:
            data = json.load(sys.stdin)
            result = apply(data["packet"], data.get("review"))
        print(json.dumps(result, indent=2, allow_nan=False))
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
