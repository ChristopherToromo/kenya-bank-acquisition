"""Step 6 - Evaluation: ranking quality, calibration and lift."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src import config


def model_metrics(y, p, w=None) -> dict:
    """Unweighted metrics, plus survey-weighted ROC-AUC when weights are given."""
    out = {
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
    }
    if w is not None:
        out["roc_auc_weighted"] = round(float(roc_auc_score(y, p, sample_weight=w)), 4)
    return out


def lift_table(y, p, bins: int = 10) -> pd.DataFrame:
    """Customers sorted by score and cut into deciles (1 = highest scores)."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df = df.sort_values("p", ascending=False).reset_index(drop=True)
    df["decile"] = (np.arange(len(df)) * bins // len(df)) + 1
    base = df["y"].mean()
    t = df.groupby("decile").agg(customers=("y", "size"), conversions=("y", "sum"), avg_score=("p", "mean"))
    t["conversion_rate"] = t["conversions"] / t["customers"]
    t["lift"] = t["conversion_rate"] / base
    t["cum_share_of_conversions"] = t["conversions"].cumsum() / t["conversions"].sum()
    return t.round(3)
