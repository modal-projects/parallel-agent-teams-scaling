"""Expected best of N samples, estimated from a pool of L runs.

With the pool sorted, v_(1) <= ... <= v_(L), the average best over all C(L, N) subsets of N runs is

    E[max of N] = sum_{i=N}^{L} v_(i) * C(i-1, N-1) / C(L, N),

so one pool gives the whole curve from N = 1 (the mean) to N = L (the maximum). A sample is one agent (parallel
agents) or one team of k agents (parallel teams, "multi-team@k"); a budget of B agents buys B/k teams.
"""
from __future__ import annotations

from math import comb


def expected_best(values, n: int) -> float:
    """Exact expected maximum of n values drawn without replacement from `values`."""
    xs = sorted(values)
    L = len(xs)
    if not 1 <= n <= L:
        raise ValueError(f"n={n} outside 1..{L}")
    total = comb(L, n)
    return sum(x * comb(i, n - 1) for i, x in enumerate(xs) if i >= n - 1) / total


def curve(values, cost: int = 1) -> list[tuple[int, float]]:
    """[(budget, E[best of m samples])] for m = 1..L, a sample costing `cost` agents."""
    return [(cost * m, expected_best(values, m)) for m in range(1, len(values) + 1)]


def teams_curve(team_scores, k: int) -> list[tuple[int, float]]:
    """Parallel teams of size k: expected best of m teams at a budget of m*k agents."""
    return curve(team_scores, cost=k)


def at_budget(values, budget: int, cost: int = 1) -> float | None:
    """Expected best at a budget of `budget` agents (floor(budget/cost) samples), None if the pool is too small."""
    m = budget // cost
    return expected_best(values, m) if 1 <= m <= len(values) else None


def near(values, budget: int, cost: int = 1) -> tuple[int, float]:
    """(budget actually used, expected best) at the largest budget <= `budget` the pool supports."""
    m = min(budget // cost, len(values))
    return cost * m, expected_best(values, m)


def interpolate(points: list[tuple[int, float]], x: float) -> float:
    """Linear interpolation of a curve [(budget, value)] at budget x (used to compare at equal budget)."""
    lo = max((p for p in points if p[0] <= x), default=points[0])
    hi = min((p for p in points if p[0] >= x), default=lo)
    return lo[1] if hi[0] == lo[0] else lo[1] + (hi[1] - lo[1]) * (x - lo[0]) / (hi[0] - lo[0])


def gain_at_largest_common_budget(solo, teams, k: int, max_budget: int = 100) -> tuple[int, float, float, float]:
    """(budget, solo value, team value, % gain) at the largest budget <= max_budget both curves reach.
    The team curve is interpolated when the solo pool is smaller than the team budget."""
    sc = [p for p in curve(solo) if p[0] <= max_budget]
    tc = [p for p in teams_curve(teams, k) if p[0] <= max_budget]
    n = min(sc[-1][0], tc[-1][0])
    v_solo = dict(sc)[n]
    v_team = interpolate(tc, n)
    return n, v_solo, v_team, 100 * (v_team - v_solo) / abs(v_solo)


if __name__ == "__main__":     # the worked example of Section 2
    pool = [2, 4, 5, 7, 9]
    assert round(expected_best(pool, 1), 6) == 5.4 and round(expected_best(pool, 2), 6) == 7.1
    assert expected_best(pool, 5) == 9
    print("best of 1, 2, 5 from", pool, "=", [round(expected_best(pool, n), 2) for n in (1, 2, 5)])
