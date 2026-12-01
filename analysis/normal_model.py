"""The statistical model of Section 4: a sample's score is normal, so the expected best of N samples is mu + sigma*a_N.

a_N, the expected maximum of N standard normals, is computed exactly by Gauss-Legendre quadrature of
N z phi(z) Phi(z)^(N-1) on [-10, 10] (Appendix A). Also here: Blom's approximation, the leading-order sqrt(2 ln N),
the normal fit of a pool (mean and population standard deviation), the Shapiro-Wilk W statistic (Royston's 1992
coefficients, no SciPy needed), and the mean gain a method at cost c needs to beat one at cost 1.
"""
from __future__ import annotations

import math
from functools import lru_cache
from statistics import NormalDist

import numpy as np

_x, _w = np.polynomial.legendre.leggauss(512)
_Z, _W = 10 * _x, 10 * _w
_PHI = np.exp(-_Z * _Z / 2) / np.sqrt(2 * np.pi)
_CDF = np.array([NormalDist().cdf(z) for z in _Z])
_N01 = NormalDist()


@lru_cache(maxsize=None)
def a(n: int) -> float:
    """E[max of n iid N(0,1)], exact up to quadrature error."""
    if n < 1:
        raise ValueError(n)
    return float(np.sum(_W * n * _Z * _PHI * _CDF ** (n - 1)))


def blom(n: int) -> float:
    """Blom (1958): a_n ~ Phi^-1((n - 0.375) / (n + 0.25))."""
    return _N01.inv_cdf((n - 0.375) / (n + 0.25))


def leading(n: int) -> float:
    """Leading-order approximation sqrt(2 ln n)."""
    return math.sqrt(2 * math.log(n))


def fit(values) -> tuple[float, float]:
    """(mean, population standard deviation) of a pool."""
    v = np.asarray(values, float)
    return float(v.mean()), float(v.std(ddof=0))


def predict(mu: float, sigma: float, budget: int, cost: int = 1) -> float:
    """Expected best at a budget of `budget` agents when one sample costs `cost` agents: mu + sigma * a_floor(B/c)."""
    return mu + sigma * a(budget // cost)


def required_mean_gain(budget: int, cost: int) -> float:
    """Mean gain, in units of a common sigma, that a cost-c method needs to beat a cost-1 method at this budget."""
    return a(budget) - a(budget // cost)


def shapiro_w(values) -> float:
    """Shapiro-Wilk W (Royston 1992 coefficients, as in AS R94 / SciPy). Equals 1 for a perfectly normal sample."""
    x = np.sort(np.asarray(values, float))
    n = len(x)
    if n < 3:
        raise ValueError("Shapiro-Wilk needs n >= 3")
    ss = float(((x - x.mean()) ** 2).sum())
    if ss == 0:
        return float("nan")
    if n == 3:
        c = np.array([-math.sqrt(0.5), 0.0, math.sqrt(0.5)])
    else:
        m = np.array([_N01.inv_cdf((i - 0.375) / (n + 0.25)) for i in range(1, n + 1)])
        mm = float((m * m).sum())
        u = 1 / math.sqrt(n)
        an = -2.706056 * u**5 + 4.434685 * u**4 - 2.071190 * u**3 - 0.147981 * u**2 + 0.221157 * u + m[-1] / math.sqrt(mm)
        c = m / math.sqrt(mm)
        if n > 5:
            an1 = (-3.582633 * u**5 + 5.682633 * u**4 - 1.752461 * u**3 - 0.293762 * u**2 + 0.042981 * u
                   + m[-2] / math.sqrt(mm))
            eps = (mm - 2 * m[-1] ** 2 - 2 * m[-2] ** 2) / (1 - 2 * an**2 - 2 * an1**2)
            c = m / math.sqrt(eps)
            c[-1], c[-2], c[0], c[1] = an, an1, -an, -an1
        else:
            eps = (mm - 2 * m[-1] ** 2) / (1 - 2 * an**2)
            c = m / math.sqrt(eps)
            c[-1], c[0] = an, -an
    return float((c @ x) ** 2 / ss)


if __name__ == "__main__":
    assert abs(a(1)) < 1e-10 and abs(a(2) - 1 / math.sqrt(math.pi)) < 1e-10
    print("N      exact  Blom   sqrt(2lnN)")
    for n in (2, 10, 20, 100, 200):
        print(f"{n:<6} {a(n):.3f}  {blom(n):.3f}  {leading(n):.3f}")
    print("required mean gain for cost 10:", {b: round(required_mean_gain(b, 10), 2) for b in (20, 50, 100, 200, 1000)})
