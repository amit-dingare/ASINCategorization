"""Classification metrics for the four-way comparison (Step 4)."""
from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.metrics import f1_score

LEVELS = ("clean", "light", "heavy")


def stuffing_level(junk_ratio: float, heavy_min: float = 0.25) -> str:
    """clean = no junk words, light = < heavy_min of words, heavy = >= heavy_min."""
    return "clean" if junk_ratio == 0 else ("light" if junk_ratio < heavy_min else "heavy")


def summarize(y: np.ndarray, pred: np.ndarray, level: np.ndarray) -> dict:
    out = {"accuracy": float((y == pred).mean()), "macro_f1": float(f1_score(y, pred, average="macro"))}
    for L in LEVELS:
        m = level == L
        out[f"acc_{L}"] = float((y[m] == pred[m]).mean()) if m.any() else float("nan")
        out[f"n_{L}"] = int(m.sum())
    return out


def confused_pairs(y: np.ndarray, pred: np.ndarray, k: int = 10) -> list[tuple[str, str, int]]:
    """Most frequent (true, predicted) error pairs."""
    c = Counter((a, b) for a, b in zip(y, pred) if a != b)
    return [(a, b, n) for (a, b), n in c.most_common(k)]


def paired_bootstrap(correct_a: np.ndarray, correct_b: np.ndarray, n: int = 2000, seed: int = 0) -> dict:
    """Accuracy difference a - b with a 95% paired-bootstrap interval.

    Returns NaNs for an empty slice (e.g. the "heavy" subset on real data, which has no
    ground-truth stuffing level), instead of failing.
    """
    if len(correct_a) == 0:
        return {"diff": float("nan"), "ci95": [float("nan"), float("nan")]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(correct_a), size=(n, len(correct_a)))
    diffs = correct_a[idx].mean(1) - correct_b[idx].mean(1)
    return {"diff": float(correct_a.mean() - correct_b.mean()),
            "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}


def coverage_curve(confidence: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Auto-accept items with confidence >= t for each observed t. Returns (thresholds, coverage, accuracy)."""
    order = np.argsort(-confidence, kind="stable")
    c, ok = confidence[order], correct[order].astype(float)
    n = np.arange(1, len(c) + 1)
    return c, n / len(c), np.cumsum(ok) / n


def choose_tau(confidence: np.ndarray, correct: np.ndarray, target: float) -> float:
    """Lowest cutoff whose auto-accepted items reach `target` accuracy (fit on VAL, applied to TEST)."""
    thr, cov, acc = coverage_curve(confidence, correct)
    ok = np.where(acc >= target)[0]
    return float(thr[ok.max()]) if len(ok) else float(confidence.max() + 1e-6)


def routed(confidence: np.ndarray, correct: np.ndarray, tau: float) -> dict:
    """Coverage and accuracy of auto-accepted items at cutoff tau; the rest go to review."""
    m = confidence >= tau
    return {"tau": float(tau), "coverage": float(m.mean()), "accuracy_auto": float(correct[m].mean()) if m.any() else float("nan"),
            "review_share": float(1 - m.mean()), "accuracy_in_review": float(correct[~m].mean()) if (~m).any() else float("nan")}
