"""Prepare the NASA SMAP/MSL spacecraft telemetry anomaly dataset.

Source: Hundman et al. (2018), https://github.com/khundman/telemanom
The original S3 download is no longer available; the dataset is now
distributed on Kaggle:
https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl

Steps:
    1. Download the ZIP from the Kaggle page above (free account required).
    2. Put it in data/raw/ (any file name ending in .zip).
    3. From the project root run:
           uv run python scripts/download_data.py

Result:
    data/raw/smap_msl/train/<channel>.npy
    data/raw/smap_msl/test/<channel>.npy
    data/raw/smap_msl/labeled_anomalies.csv
"""

from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

import requests

KAGGLE_PAGE = (
    "https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl"
)
LABELS_URL = (
    "https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv"
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
TARGET_DIR = RAW_DIR / "smap_msl"


def find_zip() -> Path:
    """Return the Kaggle ZIP placed in data/raw/, or exit with instructions."""
    zips = sorted(RAW_DIR.glob("*.zip")) if RAW_DIR.exists() else []
    if not zips:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        sys.exit(
            "Nie znaleziono pliku ZIP z danymi.\n"
            f"1. Pobierz go ze strony: {KAGGLE_PAGE}\n"
            "   (przycisk 'Download', potrzebne darmowe konto Kaggle)\n"
            f"2. Wrzuć plik .zip do folderu: {RAW_DIR}\n"
            "3. Uruchom ten skrypt ponownie."
        )
    if len(zips) > 1:
        print(f"Znaleziono kilka plików ZIP, używam: {zips[0].name}")
    return zips[0]


def extract(zip_path: Path, target: Path) -> None:
    """Unzip the archive and place train/, test/ and labels directly in target."""
    tmp_dir = RAW_DIR / "_tmp_extract"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    print(f"Rozpakowywanie: {zip_path.name}")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(tmp_dir)

    target.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        found = next((p for p in tmp_dir.rglob(split) if p.is_dir()), None)
        if found is None:
            shutil.rmtree(tmp_dir)
            sys.exit(f"Błąd: w archiwum nie ma folderu '{split}'. Czy to właściwy plik?")
        shutil.move(str(found), str(target / split))

    labels = next(tmp_dir.rglob("labeled_anomalies.csv"), None)
    if labels is not None:
        shutil.move(str(labels), str(target / "labeled_anomalies.csv"))

    shutil.rmtree(tmp_dir)


def download_labels(destination: Path) -> None:
    """Fetch the anomaly labels from the telemanom repository."""
    print(f"Pobieranie etykiet: {LABELS_URL}")
    response = requests.get(LABELS_URL, timeout=60)
    response.raise_for_status()
    destination.write_bytes(response.content)


def main() -> None:
    if (TARGET_DIR / "train").exists() and (TARGET_DIR / "test").exists():
        print(f"Dane już są w {TARGET_DIR} - nic nie robię.")
        return

    zip_path = find_zip()
    extract(zip_path, TARGET_DIR)

    labels_path = TARGET_DIR / "labeled_anomalies.csv"
    if not labels_path.exists():
        download_labels(labels_path)

    n_train = len(list((TARGET_DIR / "train").glob("*.npy")))
    n_test = len(list((TARGET_DIR / "test").glob("*.npy")))
    print(f"Gotowe: {n_train} kanałów treningowych, {n_test} testowych.")
    print(f"Lokalizacja: {TARGET_DIR}")


if __name__ == "__main__":
    main()
