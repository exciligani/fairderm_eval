from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

import numpy as np
from numpy.typing import NDArray
from scipy import stats as st

from .roc import midrank

Floats = NDArray[np.float64]
Ints = NDArray[np.int_]
T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class TestResult:
    statistic: float
    pvalue: float


def delong_variance(scores: Floats, labels: Ints) -> tuple[float, float]:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    m = pos.shape[0]
    n = neg.shape[0]
    if m == 0 or n == 0:
        return float("nan"), float("nan")
    tx = midrank(pos)
    ty = midrank(neg)
    tz = midrank(np.concatenate([pos, neg]))
    auc = float((tz[:m].sum() - m * (m + 1) / 2.0) / (m * n))
    pos_components = (tz[:m] - tx) / n
    neg_components = 1.0 - (tz[m:] - ty) / m
    s_pos = float(pos_components.var(ddof=1)) if m > 1 else 0.0
    s_neg = float(neg_components.var(ddof=1)) if n > 1 else 0.0
    variance = s_pos / m + s_neg / n
    return auc, variance


def delong_test(
    scores_a: Floats,
    labels_a: Ints,
    scores_b: Floats,
    labels_b: Ints,
) -> tuple[float, float, TestResult]:
    auc_a, var_a = delong_variance(scores_a, labels_a)
    auc_b, var_b = delong_variance(scores_b, labels_b)
    se = math.sqrt(var_a + var_b)
    if se == 0.0 or math.isnan(se):
        return auc_a, auc_b, TestResult(float("nan"), float("nan"))
    z = (auc_a - auc_b) / se
    pvalue = float(2.0 * st.norm.sf(abs(z)))
    return auc_a, auc_b, TestResult(z, pvalue)


def mcnemar_test(discordant_bc: tuple[int, int]) -> TestResult:
    b, c = discordant_bc
    n = b + c
    if n == 0:
        return TestResult(0.0, 1.0)
    if n < 25:
        pvalue = min(1.0, 2.0 * float(st.binom.cdf(min(b, c), n, 0.5)))
        return TestResult(float(min(b, c)), pvalue)
    statistic = (abs(b - c) - 1.0) ** 2 / n
    pvalue = float(st.chi2.sf(statistic, 1))
    return TestResult(statistic, pvalue)


def two_proportion_ztest(x1: int, n1: int, x2: int, n2: int) -> TestResult:
    if n1 == 0 or n2 == 0:
        return TestResult(float("nan"), float("nan"))
    p1 = x1 / n1
    p2 = x2 / n2
    pooled = (x1 + x2) / (n1 + n2)
    se = math.sqrt(pooled * (1.0 - pooled) * (1.0 / n1 + 1.0 / n2))
    if se == 0.0:
        return TestResult(float("nan"), float("nan"))
    z = (p1 - p2) / se
    return TestResult(z, float(2.0 * st.norm.sf(abs(z))))


def holm_bonferroni(pvalues: Sequence[float]) -> Floats:
    p = np.asarray(pvalues, dtype=np.float64)
    k = p.shape[0]
    order = np.argsort(p)
    adjusted = np.empty(k, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        value = (k - rank) * p[idx]
        running = max(running, value)
        adjusted[idx] = min(1.0, running)
    return adjusted


def benjamini_hochberg(pvalues: Sequence[float]) -> Floats:
    p = np.asarray(pvalues, dtype=np.float64)
    k = p.shape[0]
    order = np.argsort(p)
    adjusted = np.empty(k, dtype=np.float64)
    running = 1.0
    for rank in range(k - 1, -1, -1):
        idx = order[rank]
        value = k / (rank + 1) * p[idx]
        running = min(running, value)
        adjusted[idx] = min(1.0, running)
    return adjusted


def stratified_bootstrap_ci(
    strata: Sequence[Sequence[T]],
    statistic: Callable[[Sequence[Sequence[T]]], float],
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    point = statistic(strata)
    sizes = [len(s) for s in strata]
    draws = np.empty(n_boot, dtype=np.float64)
    for it in range(n_boot):
        resampled: list[list[T]] = []
        for items, size in zip(strata, sizes, strict=True):
            if size == 0:
                resampled.append([])
                continue
            picks = rng.integers(0, size, size=size)
            resampled.append([items[int(i)] for i in picks])
        draws[it] = statistic(resampled)
    finite = draws[~np.isnan(draws)]
    if finite.shape[0] == 0:
        return point, float("nan"), float("nan")
    lo = float(np.percentile(finite, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(finite, 100.0 * (1.0 - alpha / 2.0)))
    return point, lo, hi


def cohens_h(p1: float, p2: float) -> float:
    return 2.0 * math.asin(math.sqrt(p1)) - 2.0 * math.asin(math.sqrt(p2))


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> TestResult:
    rho, pvalue = st.spearmanr(np.asarray(x), np.asarray(y))
    return TestResult(float(rho), float(pvalue))


def partial_spearman(
    x: Sequence[float],
    y: Sequence[float],
    z: Sequence[float],
) -> TestResult:
    rx = st.rankdata(x)
    ry = st.rankdata(y)
    rz = st.rankdata(z)
    rxy = float(np.corrcoef(rx, ry)[0, 1])
    rxz = float(np.corrcoef(rx, rz)[0, 1])
    ryz = float(np.corrcoef(ry, rz)[0, 1])
    denom = math.sqrt((1.0 - rxz**2) * (1.0 - ryz**2))
    if denom == 0.0:
        return TestResult(float("nan"), float("nan"))
    partial = (rxy - rxz * ryz) / denom
    n = len(x)
    if n <= 3 or abs(partial) >= 1.0:
        return TestResult(partial, float("nan"))
    t_stat = partial * math.sqrt((n - 3) / (1.0 - partial**2))
    pvalue = float(2.0 * st.t.sf(abs(t_stat), n - 3))
    return TestResult(partial, pvalue)


def pareto_front(points: Sequence[tuple[float, float]]) -> list[bool]:
    arr = np.asarray(points, dtype=np.float64)
    n = arr.shape[0]
    mask = [True] * n
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            better_or_equal = arr[j, 0] >= arr[i, 0] and arr[j, 1] <= arr[i, 1]
            strictly_better = arr[j, 0] > arr[i, 0] or arr[j, 1] < arr[i, 1]
            if better_or_equal and strictly_better:
                mask[i] = False
                break
    return mask


def wilcoxon_signed_rank(x: Sequence[float], y: Sequence[float]) -> TestResult:
    statistic, pvalue = st.wilcoxon(np.asarray(x), np.asarray(y))
    return TestResult(float(statistic), float(pvalue))
