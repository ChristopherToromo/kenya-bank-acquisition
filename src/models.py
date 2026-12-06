"""Step 5 - Modelling: a simple baseline, a stronger model, and calibration."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.features import CATEGORICAL, NUMERIC


def train_baseline(X: pd.DataFrame, y: pd.Series, exclude=()):
    """Logistic regression: the benchmark the stronger model has to beat."""
    pre = ColumnTransformer([
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                              OneHotEncoder(handle_unknown="ignore")), [c for c in CATEGORICAL if c not in exclude]),
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
         [c for c in NUMERIC if c not in exclude]),
    ])
    model = make_pipeline(pre, LogisticRegression(max_iter=2000, class_weight=None))
    X = X.copy()
    X[CATEGORICAL] = X[CATEGORICAL].astype(str)
    return model.fit(X, y)


def predict_baseline(model, X: pd.DataFrame) -> np.ndarray:
    X = X.copy()
    X[CATEGORICAL] = X[CATEGORICAL].astype(str)
    return model.predict_proba(X)[:, 1]


def train_lgbm(X_train, y_train, X_valid, y_valid) -> lgb.LGBMClassifier:
    """Gradient-boosted trees with early stopping on the validation period."""
    model = lgb.LGBMClassifier(**config.LGBM_PARAMS)
    model.fit(
        X_train, y_train,
        eval_X=(X_valid,),
        eval_y=(y_valid,),
        eval_metric="auc",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    return model


class CalibratedModel:
    """Wraps a fitted model with Platt scaling learned on held-out validation data.

    Raw boosted-tree scores rank customers well but aren't guaranteed to be true
    probabilities. Calibration makes a score of 0.30 mean "about 30% of these
    customers convert", which is what the profit calculation needs. Platt scaling
    (a logistic fit on the log-odds of the raw score) was chosen over isotonic
    regression: isotonic gave some customers a score of exactly 1.0 and a worse
    Brier score on validation-sized data.
    """

    def __init__(self, model, X_cal: pd.DataFrame, y_cal: pd.Series):
        self.model = model
        self.platt = LogisticRegression().fit(self._logit(self.raw_score(X_cal)), y_cal)

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def raw_score(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.platt.predict_proba(self._logit(self.raw_score(X)))[:, 1]
