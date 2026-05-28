from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar
from statsmodels.stats.multitest import multipletests

from fairderm_eval.domain.stats import (
    benjamini_hochberg,
    cohens_h,
    delong_test,
    delong_variance,
    holm_bonferroni,
    mcnemar_test,
    pareto_front,
    partial_spearman,
    spearman_rho,
    stratified_bootstrap_ci,
    two_proportion_ztest,
)


def test_delong_auc_matches_sklearn() -> None:
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, size=300)
    scores = rng.random(300) + 0.3 * labels
    auc, var = delong_variance(scores.astype(float), labels.astype(int))
    assert auc == pytest.approx(float(roc_auc_score(labels, scores)), abs=1e-9)
    assert var > 0.0


def test_delong_variance_matches_bootstrap() -> None:
    rng = np.random.default_rng(2)
    labels = rng.integers(0, 2, size=400)
    scores = rng.random(400) + 0.5 * labels
    _, var = delong_variance(scores.astype(float), labels.astype(int))
    boots = []
    n = labels.shape[0]
    for _ in range(800):
        idx = rng.integers(0, n, size=n)
        boots.append(roc_auc_score(labels[idx], scores[idx]))
    assert var == pytest.approx(float(np.var(boots)), rel=0.4)


def test_delong_two_sample_independent() -> None:
    rng = np.random.default_rng(3)
    la = rng.integers(0, 2, size=200)
    sa = rng.random(200) + 0.8 * la
    lb = rng.integers(0, 2, size=200)
    sb = rng.random(200) + 0.1 * lb
    auc_a, auc_b, result = delong_test(
        sa.astype(float), la.astype(int), sb.astype(float), lb.astype(int)
    )
    assert auc_a > auc_b
    assert 0.0 <= result.pvalue <= 1.0


@pytest.mark.parametrize(("b", "c"), [(3, 10), (1, 5), (40, 70), (100, 30)])
def test_mcnemar_matches_statsmodels(b: int, c: int) -> None:
    table = [[50, b], [c, 50]]
    exact = (b + c) < 25
    reference = sm_mcnemar(table, exact=exact, correction=not exact)
    result = mcnemar_test((b, c))
    assert result.pvalue == pytest.approx(float(reference.pvalue), abs=1e-6)


def test_holm_matches_statsmodels() -> None:
    pvalues = [0.001, 0.01, 0.03, 0.04, 0.2]
    expected = multipletests(pvalues, method="holm")[1]
    assert holm_bonferroni(pvalues) == pytest.approx(expected)


def test_bh_matches_statsmodels() -> None:
    pvalues = [0.001, 0.008, 0.02, 0.04, 0.3]
    expected = multipletests(pvalues, method="fdr_bh")[1]
    assert benjamini_hochberg(pvalues) == pytest.approx(expected)


def test_cohens_h_closed_form() -> None:
    assert cohens_h(0.5, 0.5) == pytest.approx(0.0)
    assert cohens_h(0.25, 0.75) == pytest.approx(-1.0471975512, abs=1e-6)


def test_pareto_front() -> None:
    points = [(0.9, 0.1), (0.8, 0.2), (0.95, 0.3), (0.7, 0.05)]
    mask = pareto_front(points)
    assert mask[0] is True
    assert mask[1] is False
    assert mask[2] is True
    assert mask[3] is True


def test_spearman_monotonic() -> None:
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [2.0, 4.0, 6.0, 8.0, 10.0]
    assert spearman_rho(x, y).statistic == pytest.approx(1.0)


def test_partial_spearman_in_range() -> None:
    rng = np.random.default_rng(5)
    z = rng.random(50)
    x = z + 0.1 * rng.random(50)
    y = z + 0.1 * rng.random(50)
    result = partial_spearman(x.tolist(), y.tolist(), z.tolist())
    assert -1.0 <= result.statistic <= 1.0


def test_bootstrap_determinism_and_coverage() -> None:
    strata = [[1.0, 2.0, 3.0, 4.0], [10.0, 12.0, 14.0]]

    def stat(groups: list) -> float:
        flat = [v for g in groups for v in g]
        return float(np.mean(flat))

    point_a, lo_a, hi_a = stratified_bootstrap_ci(strata, stat, n_boot=500, seed=11)
    point_b, lo_b, hi_b = stratified_bootstrap_ci(strata, stat, n_boot=500, seed=11)
    assert (lo_a, hi_a) == (lo_b, hi_b)
    assert lo_a <= point_a <= hi_a


def test_two_proportion_sign() -> None:
    result = two_proportion_ztest(2, 100, 40, 100)
    assert result.statistic < 0.0
    assert result.pvalue < 0.05
