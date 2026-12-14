"""Baseline anomaly detectors for univariate telemetry.

Both detectors return an anomaly *score* for every test point (higher =
more anomalous). Turning scores into 0/1 detections is a separate step
(a threshold), so the same scores can be evaluated with different
thresholds later.

Only column 0 (the telemetry value) is used here; command columns are
ignored for now.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def _with_history(test: np.ndarray, history: np.ndarray | None, window: int) -> tuple[np.ndarray, int]:
    """Prepend the last `window` training points so the first test points have context."""
    if history is None or len(history) == 0:
        return test, 0
    tail = history[-window:]
    return np.concatenate([tail, test]), len(tail)


# --- 1. Rolling z-score ------------------------------------------------------


def rolling_zscore(test: np.ndarray, window: int = 100, history: np.ndarray | None = None) -> np.ndarray:
    """|x_t - mean| / std, where mean and std come from the previous `window` points.

    The current point is excluded from its own statistics (shift by 1),
    otherwise a single spike would partly hide itself.
    """
    series, offset = _with_history(test, history, window)
    s = pd.Series(series)
    mean = s.rolling(window, min_periods=window // 2).mean().shift(1)
    std = s.rolling(window, min_periods=window // 2).std().shift(1)
    z = ((s - mean).abs() / std.replace(0, np.nan)).fillna(0.0)
    return z.to_numpy()[offset:]


# --- 2. Isolation Forest on window features ----------------------------------


def window_features(series: np.ndarray, window: int = 50) -> pd.DataFrame:
    """Features describing the `window` points ending at each time step."""
    s = pd.Series(series)
    roll = s.rolling(window, min_periods=2)
    t = np.arange(window) - (window - 1) / 2
    slope = s.rolling(window, min_periods=window).apply(
        lambda w: np.dot(t, w - w.mean()) / np.dot(t, t), raw=True
    )
    feats = pd.DataFrame({
        "value": s,
        "mean": roll.mean(),
        "std": roll.std(),
        "min": roll.min(),
        "max": roll.max(),
        "slope": slope,
        "diff": s.diff(),
    })
    feats["dev_from_mean"] = feats["value"] - feats["mean"]
    return feats.bfill().fillna(0.0)


class IsolationForestDetector:
    """Fit on training windows (assumed mostly normal), score test windows."""

    def __init__(self, window: int = 50, n_estimators: int = 200, random_state: int = 42):
        self.window = window
        self.model = IsolationForest(n_estimators=n_estimators, random_state=random_state)

    def fit(self, train: np.ndarray) -> "IsolationForestDetector":
        self.train_ = train
        self.model.fit(window_features(train, self.window))
        self.train_scores_ = -self.model.score_samples(window_features(train, self.window))
        return self

    def score(self, test: np.ndarray) -> np.ndarray:
        series, offset = _with_history(test, self.train_, self.window)
        scores = -self.model.score_samples(window_features(series, self.window))
        return scores[offset:]


# --- From scores to detections -----------------------------------------------


def threshold_scores(scores: np.ndarray, threshold: float) -> np.ndarray:
    """0/1 detections: 1 where score > threshold."""
    return (scores > threshold).astype(int)


def to_events(mask: np.ndarray) -> list[tuple[int, int]]:
    """Turn a 0/1 vector into a list of (start, end) runs of ones, inclusive."""
    padded = np.concatenate([[0], mask.astype(int), [0]])
    changes = np.flatnonzero(np.diff(padded))
    return [(int(s), int(e) - 1) for s, e in zip(changes[::2], changes[1::2])]
