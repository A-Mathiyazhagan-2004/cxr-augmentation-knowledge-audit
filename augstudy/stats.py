"""AUROC bootstrap CI and fast DeLong test (Sun & Xu, 2014 algorithm)."""
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score


def bootstrap_ci(y, p, n=2000, seed=0, alpha=0.05):
    rng = np.random.RandomState(seed)
    aucs, N = [], len(y)
    for _ in range(n):
        i = rng.randint(0, N, N)
        if len(np.unique(y[i])) < 2:
            continue
        aucs.append(roc_auc_score(y[i], p[i]))
    return float(np.percentile(aucs, 100 * alpha / 2)), float(np.percentile(aucs, 100 * (1 - alpha / 2)))


def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x)
    T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(N); out[J] = T
    return out


def _fast_delong(preds_sorted, m):
    """preds_sorted: [k, n] with the m positives first."""
    n = preds_sorted.shape[1] - m
    pos, neg = preds_sorted[:, :m], preds_sorted[:, m:]
    k = preds_sorted.shape[0]
    tx = np.stack([_midrank(pos[r]) for r in range(k)])
    ty = np.stack([_midrank(neg[r]) for r in range(k)])
    tz = np.stack([_midrank(preds_sorted[r]) for r in range(k)])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    return aucs, np.atleast_2d(cov)


def delong_test(y, p1, p2):
    """Two-sided p-value for H0: AUC(p1) == AUC(p2) on the same cases."""
    y = np.asarray(y)
    order = np.argsort(-y, kind="mergesort")       # positives first
    m = int(y.sum())
    preds = np.vstack([p1, p2])[:, order]
    aucs, cov = _fast_delong(preds, m)
    l = np.array([1, -1])
    var = l @ cov @ l
    z = (aucs[0] - aucs[1]) / np.sqrt(max(var, 1e-12))
    return float(aucs[0]), float(aucs[1]), float(2 * stats.norm.sf(abs(z)))


def wilcoxon(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if np.allclose(a, b):
        return float("nan"), 1.0
    r = stats.wilcoxon(a, b)
    return float(r.statistic), float(r.pvalue)
