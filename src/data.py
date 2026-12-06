"""Step 2 - Data: verify and load FinAccess 2024, label account status, split by cluster."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from src import config

# Raw survey column -> clean name. Only these columns are read.
COLUMNS = {
    "A07": "cluster", "indWeight": "weight", "filt": "adult",
    "C1_12": "c1_12",
    "county": "county", "A08": "urban_rural", "Sex": "sex", "A18": "age",
    "Education": "education", "Marital": "marital", "Quintiles": "wealth_quintile",
    "livelihoodcat": "livelihood", "NHM": "household_size", "ID_card": "has_id",
    "fl_score": "financial_literacy", "experienced_shock": "experienced_shock",
    "S1": "phone_ownership", "S2__2": "has_smartphone", "S3": "internet_frequency", "S7_5": "app_skill",
    # non-bank products. Bank, mobile-bank (M-Shwari, KCB M-Pesa), microfinance and digital
    # savings variables are left out because they are bank accounts or sit on one.
    "mobile_money_access": "mobile_money", "Sacco_usage": "sacco", "Informal_group_usage": "chama",
    "Fuliza_loan": "fuliza", "hustler_fund_loan": "hustler_fund", "digital_app_loan": "digital_app_loan",
    "NHIF": "nhif", "NSSF": "nssf", "Pension_excluding_NSSF": "private_pension",
}
STATUS_MAP = {"Currently use": "Current", "Used to use": "Lapsed", "Never used": "Never"}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify() -> None:
    if not config.RAW_FILE.exists():
        raise FileNotFoundError(f"Put 2024_Finaccess_Publicdata.dta in {config.RAW_DIR} (see README).")
    if sha256(config.RAW_FILE) != config.RAW_SHA256:
        raise ValueError("The file does not match the official FinAccess 2024 public file.")


def load() -> pd.DataFrame:
    """All adults with account status. Cached as parquet."""
    if config.PROCESSED_FILE.exists():
        return pd.read_parquet(config.PROCESSED_FILE)
    import pyreadstat

    verify()
    df, _ = pyreadstat.read_dta(config.RAW_FILE, usecols=list(COLUMNS), apply_value_formats=True)
    df = df.rename(columns=COLUMNS)
    df = df[df["adult"] == 1].drop(columns="adult")
    df[config.STATUS] = df.pop("c1_12").map(STATUS_MAP)
    df = df[df[config.STATUS].notna()].reset_index(drop=True)
    df[config.TARGET] = (df[config.STATUS] == "Current").astype(int)
    config.PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.PROCESSED_FILE, index=False)
    return df


def cluster_split(df: pd.DataFrame) -> pd.Series:
    """Assign whole survey clusters to train/valid/test (70/15/15) within each county."""
    rng = np.random.default_rng(config.RANDOM_STATE)
    part = {}
    for _, g in df.groupby("county", observed=True):
        clusters = g[config.CLUSTER].unique()
        rng.shuffle(clusters)
        n = len(clusters)
        a = int(round(n * config.TRAIN_FRACTION))
        b = int(round(n * (config.TRAIN_FRACTION + config.VALID_FRACTION)))
        for i, c in enumerate(clusters):
            part[c] = "train" if i < a else "valid" if i < b else "test"
    return df[config.CLUSTER].map(part)
