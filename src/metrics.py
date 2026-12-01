"""Performance measures shared by every stage."""
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

N_BOOTSTRAP = 2000
EPS = 1e-6


def brier(y_true, y_prob) -> float:
    y_true, y_prob = np.asarray(y_true, dtype=float), np.asarray(y_prob, dtype=float)
    return float(np.mean((y_prob - y_true) ** 2))


def ipa(y_true, y_prob) -> float:
    """Index of prediction accuracy: 1 - Brier / Brier of the prevalence-only model."""
    y_true, y_prob = np.asarray(y_true, dtype=float), np.asarray(y_prob, dtype=float)
    brier_null = np.mean((y_true.mean() - y_true) ** 2)
    if brier_null == 0:
        return np.nan
    return 1.0 - np.mean((y_prob - y_true) ** 2) / brier_null


def classification_metrics(y_true, y_pred, y_prob=None) -> Dict[str, float]:
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    m["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else 0
    if y_prob is not None:
        m["auroc"] = roc_auc_score(y_true, y_prob)
        m["auprc"] = average_precision_score(y_true, y_prob)
    return m


def all_metrics(y_true, y_prob, threshold=0.5) -> Dict[str, float]:
    """Threshold metrics at p > threshold, plus Brier score and IPA."""
    y_true, y_prob = np.asarray(y_true, dtype=int), np.asarray(y_prob, dtype=float)
    m = classification_metrics(y_true, (y_prob > threshold).astype(int), y_prob)
    m["brier"] = brier(y_true, y_prob)
    m["ipa"] = float(ipa(y_true, y_prob))
    return m


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def calibration_intercept_slope(y_true, y_prob) -> Tuple[float, float]:
    """
    Slope: coefficient of logit(p) in a logistic regression of y on logit(p).
    Intercept (calibration-in-the-large): estimated with the slope fixed at 1.
    """
    y = np.asarray(y_true, dtype=int)
    lp = _logit(y_prob)
    slope = float(LogisticRegression(C=np.inf, solver="lbfgs", max_iter=1000)
                  .fit(lp.reshape(-1, 1), y).coef_[0][0])

    def nll(a):
        z = a + lp
        return float(np.mean(np.logaddexp(0, z) - y * z))

    intercept = float(minimize_scalar(nll, bounds=(-10, 10), method="bounded").x)
    return intercept, slope


def calibration_bins(y_true, y_prob):
    """Quantile bins of predicted probability with Wilson 95% intervals."""
    yt, yp = np.asarray(y_true, dtype=int), np.asarray(y_prob, dtype=float)
    n_bins = 5 if len(yt) >= 100 else 3
    edges = np.quantile(yp, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    xs, ys, lo, hi = [], [], [], []
    for i in range(n_bins):
        m = (yp > edges[i]) & (yp <= edges[i + 1])
        if not m.sum():
            continue
        k, n = int(yt[m].sum()), int(m.sum())
        phat, z = k / n, 1.96
        centre = (phat + z * z / (2 * n)) / (1 + z * z / n)
        half = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        xs.append(yp[m].mean()); ys.append(phat)
        lo.append(max(0.0, centre - half)); hi.append(min(1.0, centre + half))
    return np.array(xs), np.array(ys), np.array(lo), np.array(hi)


def net_benefit(y_true, y_prob, thresholds):
    """Net benefit of the model and of treating everyone, at each threshold."""
    y, p = np.asarray(y_true, dtype=int), np.asarray(y_prob, dtype=float)
    n = len(y)
    model, treat_all = [], []
    for t in thresholds:
        tp = int(((p >= t) & (y == 1)).sum())
        fp = int(((p >= t) & (y == 0)).sum())
        w = t / (1 - t) if t < 1 else np.inf
        model.append(tp / n - (fp / n) * w)
        treat_all.append(y.mean() - (1 - y.mean()) * w)
    return np.array(model), np.array(treat_all)


def standardized_mean_difference(a, b) -> float:
    """SMD between two samples; binary columns use the proportion form."""
    a, b = a.dropna(), b.dropna()
    if len(a) == 0 or len(b) == 0:
        return np.nan
    if a.dtype == bool or b.dtype == bool or set(a.unique()) <= {0, 1}:
        p1, p2 = float(np.mean(a)), float(np.mean(b))
        denom = np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)
        return np.nan if denom == 0 else (p1 - p2) / denom
    m1, m2 = float(np.mean(a)), float(np.mean(b))
    denom = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return np.nan if denom == 0 else (m1 - m2) / denom


# ------------------------------------------------------------- bootstrap CIs

TRANSPORT_METRICS = ("brier", "ipa", "auroc", "slope")


def _transport_point(y, p) -> Dict[str, float]:
    return {
        "brier": brier(y, p),
        "ipa": ipa(y, p),
        "auroc": float(roc_auc_score(y, p)),
        "slope": calibration_intercept_slope(y, p)[1],
    }


def patient_bootstrap(y, p, groups, seed) -> Dict[str, Tuple[float, float, float]]:
    """
    Point estimate and percentile 95% CI for Brier score, IPA, AUROC and
    calibration slope, resampling whole patients with replacement.
    """
    y, p, groups = np.asarray(y, dtype=int), np.asarray(p, dtype=float), np.asarray(groups)
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    rows_for = {g: np.flatnonzero(groups == g) for g in unique}
    draws: Dict[str, List[float]] = {m: [] for m in TRANSPORT_METRICS}
    for _ in range(N_BOOTSTRAP):
        picked = rng.integers(0, len(unique), len(unique))
        idx = np.concatenate([rows_for[unique[i]] for i in picked])
        yt, yp = y[idx], p[idx]
        if len(np.unique(yt)) < 2:
            continue
        try:
            est = _transport_point(yt, yp)
        except Exception:
            continue
        for m in TRANSPORT_METRICS:
            draws[m].append(est[m])
    point = _transport_point(y, p)
    return {m: (point[m], *np.percentile(draws[m], [2.5, 97.5]).tolist())
            for m in TRANSPORT_METRICS}


def auroc_ipa_bootstrap(y, p, seed=42) -> Dict[str, Tuple[float, float, float]]:
    """Point estimate and percentile 95% CI for AUROC and IPA (one row per patient)."""
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y)
    aucs, ipas = [], []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        yt, yp = y[idx], p[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, yp))
        ipas.append(ipa(yt, yp))
    return {
        "auroc": (roc_auc_score(y, p), *np.percentile(aucs, [2.5, 97.5]).tolist()),
        "ipa": (ipa(y, p), *np.percentile(ipas, [2.5, 97.5]).tolist()),
    }
