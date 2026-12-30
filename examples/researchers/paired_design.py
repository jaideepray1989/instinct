"""Plan a single future two-sided 5% signed-rank comparison without reading scores.

Independent tasks are unchanged with probability z. Conditional on a nonzero
difference, its sign is positive with probability q independently of its magnitude.
Absolute differences are distinct. The output is the probability of rejection in
the positive direction. This is also the probability of passing a positive mean
requirement if magnitudes are proportional to rank. No draws or refits count as
extra tasks. The calculation uses exact integer weights and rounds only on export.
"""

import argparse
import csv
import sys
from fractions import Fraction
from math import comb


def _extend(weights, rank, positive, negative):
    """Append one independent sign and return counts by negative rank sum."""
    result = [0] * (len(weights) + rank)
    for i, weight in enumerate(weights):
        result[i] += weight * positive
        result[i + rank] += weight * negative
    return result


def _check(value):
    x = Fraction(str(value))
    if not 0 <= x <= 1:
        raise ValueError("A probability must be between zero and one")
    return x


def conditional(n, win):
    """Return exact directional rejection probabilities for 0 through n nonzero tasks."""
    if type(n) is not int or not 0 <= n <= 200:
        raise ValueError("Expected an integer between 0 and 200 tasks")
    q = _check(win)
    null = [1]
    alternative = [1]
    result = [Fraction(0)]
    for rank in range(1, n + 1):
        null = _extend(null, rank, 1, 1)
        alternative = _extend(
            alternative, rank, q.numerator, q.denominator - q.numerator
        )
        # Smaller negative rank sums are stronger evidence for improvement.
        # Under fair signs P(two-sided) = 2 * lower tail / 2**rank here.
        tail = favorable = 0
        for count, weight in zip(null, alternative, strict=True):
            tail += count
            if 40 * tail >= 1 << rank:
                break
            favorable += weight
        result.append(Fraction(favorable, q.denominator**rank))
    return result


def sensitivity(curve, tasks, zero):
    """Average over a binomial number of nonzero paired task means."""
    if type(tasks) is not int or not 1 <= tasks < len(curve):
        raise ValueError("Task count outside the computed curve")
    z = _check(zero)
    return sum(
        comb(tasks, m) * (1 - z) ** m * z ** (tasks - m) * curve[m]
        for m in range(tasks + 1)
    )


def scenarios(sizes, wins, zeros):
    for q in wins:
        curve = conditional(max(sizes), q)
        for z in zeros:
            for n in sizes:
                yield {
                    "tasks": n,
                    "conditional_win": float(_check(q)),
                    "zero_rate": float(_check(z)),
                    "positive_rejection_probability": float(sensitivity(curve, n, z)),
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks", type=int, nargs="+", default=[14, 28, 42, 56, 84, 112]
    )
    parser.add_argument("--win", nargs="+", default=["0.65", "0.75", "0.85"])
    parser.add_argument("--zero", nargs="+", default=["0", "0.25", "0.50"])
    args = parser.parse_args()
    try:
        rows = list(scenarios(args.tasks, args.win, args.zero))
    except (ValueError, ZeroDivisionError) as e:
        parser.error(str(e))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
