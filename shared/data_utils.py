"""
shared/data_utils.py
--------------------
Data loading, feature engineering, and stratified splitting.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

FEATURE_COLS = [
    "mom", "mom1", "mom2", "mom3",
    "ROC_5", "ROC_10", "ROC_15", "ROC_20",
    "EMA_10", "EMA_20", "EMA_50", "EMA_200",
    "DTB4WK", "DTB3", "DTB6", "DGS5", "DGS10",
    "Oil", "Gold", "DAAA", "DBAA",
    "GBP", "JPY", "CAD", "CNY",
]


def load_and_prepare(filepath, scaler=None, fit_scaler=True):
    """
    Load CSV, engineer binary target (Up/Down), scale features.

    Returns: X (np.ndarray), y (np.ndarray), scaler, feature_names
    """
    df = pd.read_csv(filepath)

    # Target: 1 = market went Up today vs yesterday
    df["target"] = (df["Close"].diff() > 0).astype(int)

    available = [c for c in FEATURE_COLS if c in df.columns]
    df = df[available + ["target"]].dropna()

    X = df[available].values
    y = df["target"].values

    if fit_scaler:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    else:
        X = scaler.transform(X)

    return X, y, scaler, available


def stratified_split(X, y, train_size, test_size, random_state=42):
    """Stratified train/test split with exact sample counts."""
    total_needed = train_size + test_size
    if total_needed > len(X):
        raise ValueError(
            f"Requested {total_needed} samples but only {len(X)} available."
        )
    X_sub, _, y_sub, _ = train_test_split(
        X, y, train_size=total_needed, stratify=y, random_state=random_state
    )
    return train_test_split(
        X_sub, y_sub, train_size=train_size, stratify=y_sub, random_state=random_state
    )


def class_dist(y, label=""):
    """Print class distribution and return as dict."""
    unique, counts = np.unique(y, return_counts=True)
    d = dict(zip(unique.tolist(), counts.tolist()))
    if label:
        print(f"    {label}: Down={d.get(0,0)}  Up={d.get(1,0)}")
    return d
