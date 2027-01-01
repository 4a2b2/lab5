"""Statistical evaluation helpers: bootstrap confidence intervals and
McNemar's test for paired classifier comparisons on a held-out set.
"""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def bootstrap_ci(y_true, y_pred, metric: str = "accuracy", n_boot: int = 2000,
                 seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI for Accuracy or Macro-F1 (resampling samples)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rng = np.random.RandomState(seed)
    n = len(y_true)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.randint(0, n, n)
        yt, yp = y_true[idx], y_pred[idx]
        if metric == "accuracy":
            vals[b] = accuracy_score(yt, yp)
        elif metric == "macro_f1":
            vals[b] = f1_score(yt, yp, average="macro", zero_division=0)
        else:
            raise ValueError(metric)
    lo = float(np.percentile(vals, 100 * alpha / 2))
    hi = float(np.percentile(vals, 100 * (1 - alpha / 2)))
    return {"metric": metric, "point": float(accuracy_score(y_true, y_pred) if metric == "accuracy"
                                              else f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "ci_low": lo, "ci_high": hi, "alpha": alpha, "n_boot": n_boot}


def mcnemar_test(y_true, pred_a, pred_b, exact_max: int = 1000):
    """Two-sided McNemar test comparing predictions ``pred_a`` and ``pred_b``."""
    y_true = np.asarray(y_true)
    pred_a = np.asarray(pred_a)
    pred_b = np.asarray(pred_b)
    a_ok = pred_a == y_true
    b_ok = pred_b == y_true
    b = int(np.sum(a_ok & ~b_ok))  # a right, b wrong
    c = int(np.sum(~a_ok & b_ok))  # a wrong, b right
    n_disc = b + c
    if n_disc == 0:
        return {"b": b, "c": c, "statistic": 0.0, "pvalue": 1.0, "method": "none"}
    try:
        from scipy.stats import binomtest, chi2

        if n_disc <= exact_max:
            res = binomtest(b, n_disc, 0.5, alternative="two-sided")
            return {"b": b, "c": c, "statistic": float(min(b, c) / max(n_disc, 1)),
                    "pvalue": float(res.pvalue), "method": "exact_binomial"}
        stat = (abs(b - c) - 1) ** 2 / n_disc
        return {"b": b, "c": c, "statistic": float(stat),
                "pvalue": float(chi2.sf(stat, 1)), "method": "chi2_continuity"}
    except ImportError:  # pragma: no cover
        stat = (abs(b - c) - 1) ** 2 / n_disc
        return {"b": b, "c": c, "statistic": float(stat), "pvalue": None, "method": "chi2_no_scipy"}


def paired_summary(y_true, pred_a, pred_b, n_boot: int = 2000, seed: int = 0):
    return {
        "mcnemar": mcnemar_test(y_true, pred_a, pred_b),
        "accuracy_a": bootstrap_ci(y_true, pred_a, "accuracy", n_boot, seed),
        "accuracy_b": bootstrap_ci(y_true, pred_b, "accuracy", n_boot, seed),
        "macro_f1_a": bootstrap_ci(y_true, pred_a, "macro_f1", n_boot, seed),
        "macro_f1_b": bootstrap_ci(y_true, pred_b, "macro_f1", n_boot, seed),
    }
