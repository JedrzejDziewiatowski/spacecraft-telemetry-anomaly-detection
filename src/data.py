"""Loading the NASA SMAP/MSL telemetry dataset.

Expected layout (created by scripts/download_data.py):
    data/raw/smap_msl/train/<channel>.npy
    data/raw/smap_msl/test/<channel>.npy
    data/raw/smap_msl/labeled_anomalies.csv

Each .npy file is a 2D array (time steps x features). Column 0 is the
telemetry value itself; the remaining columns are one-hot encoded
commands sent to the spacecraft.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "smap_msl"


def _parse_classes(value: str) -> list[str]:
    """Turn '[point, contextual]' into ['point', 'contextual']."""
    return [c.strip().strip("'\"") for c in value.strip("[]").split(",") if c.strip()]


def load_labels(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Return one row per channel with parsed anomaly intervals.

    Columns: chan_id, spacecraft, anomaly_sequences (list of [start, end]),
    class (list of 'point' / 'contextual'), num_values (test length),
    n_anomalies, anomalous_points.
    """
    labels = pd.read_csv(data_dir / "labeled_anomalies.csv")
    labels["anomaly_sequences"] = labels["anomaly_sequences"].apply(ast.literal_eval)
    labels["class"] = labels["class"].apply(_parse_classes)
    labels["n_anomalies"] = labels["anomaly_sequences"].apply(len)
    labels["anomalous_points"] = labels["anomaly_sequences"].apply(
        lambda seqs: sum(end - start + 1 for start, end in seqs)
    )
    return labels


def load_channel(chan_id: str, data_dir: Path = DATA_DIR) -> tuple[np.ndarray, np.ndarray]:
    """Return (train, test) arrays for one channel, e.g. 'P-1' or 'M-6'."""
    train = np.load(data_dir / "train" / f"{chan_id}.npy")
    test = np.load(data_dir / "test" / f"{chan_id}.npy")
    return train, test


def anomaly_mask(chan_id: str, labels: pd.DataFrame) -> np.ndarray:
    """Return a 0/1 vector over the test series: 1 = labelled anomaly."""
    row = labels.loc[labels["chan_id"] == chan_id].iloc[0]
    mask = np.zeros(int(row["num_values"]), dtype=int)
    for start, end in row["anomaly_sequences"]:
        mask[start : end + 1] = 1
    return mask
