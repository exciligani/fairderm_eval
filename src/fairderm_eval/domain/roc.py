from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]


def midrank(values: Floats) -> Floats:
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    n = values.shape[0]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_values[j] == sorted_values[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=np.float64)
    out[order] = ranks
    return out


def auc_score(scores: Floats, labels: NDArray[np.int_]) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    m = pos.shape[0]
    n = neg.shape[0]
    if m == 0 or n == 0:
        return float("nan")
    ranks = midrank(np.concatenate([pos, neg]))
    return float((ranks[:m].sum() - m * (m + 1) / 2.0) / (m * n))


def roc_curve(scores: Floats, labels: NDArray[np.int_]) -> tuple[Floats, Floats]:
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    pos_total = float((labels == 1).sum())
    neg_total = float((labels == 0).sum())
    tp = np.cumsum(y == 1).astype(np.float64)
    fp = np.cumsum(y == 0).astype(np.float64)
    tpr = np.concatenate([[0.0], tp / pos_total]) if pos_total > 0 else np.zeros(y.shape[0] + 1)
    fpr = np.concatenate([[0.0], fp / neg_total]) if neg_total > 0 else np.zeros(y.shape[0] + 1)
    return fpr, tpr
