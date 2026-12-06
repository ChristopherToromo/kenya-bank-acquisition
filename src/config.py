"""Project settings: data source, acquisition economics and model parameters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RAW_FILE = RAW_DIR / "2024_Finaccess_Publicdata.dta"
PROCESSED_FILE = ROOT / "data" / "processed" / "adults.parquet"
FIG_DIR = ROOT / "reports" / "figures"
MODEL_DIR = ROOT / "models"
METRICS_FILE = ROOT / "reports" / "metrics.json"

# Official FinAccess 2024 public microdata (CBK, KNBS, FSD Kenya), Stata format.
# Linked from https://finaccess.knbs.or.ke/reports-and-datasets (hosted on Google Drive).
GDRIVE_FILE_ID = "1FVLHMXH7kbl0hqKVc-ZfluQYN-pp0UZ_"
RAW_SHA256 = "fe2d1839b2433f79541942f541c4b83822f525b38d98e50c8b40906974f70a4c"

# Account status from question C1_12 "Registered on a bank / microfinance bank account".
STATUS = "account_status"          # Current / Lapsed / Never
TARGET = "has_account"             # 1 = current account holder, 0 = never had one
WEIGHT = "weight"                  # how many Kenyan adults each respondent represents
CLUSTER = "cluster"                # survey enumeration area

TRAIN_FRACTION = 0.70
VALID_FRACTION = 0.15

# Acquisition economics (illustrative, KES). Change them in the app.
VALUE_PER_ACCOUNT_KES = 1_500      # first-year margin from one new active account
CHANNELS = {
    # cost per contact, and the share of a prospect's look-alike score that turns into an
    # account when contacted through this channel ("conversion factor")
    "Digital (SMS + app onboarding)": {"cost": 10, "factor": 0.05},
    "Agent visit": {"cost": 150, "factor": 0.25},
}
# Digital onboarding needs a smartphone and internet use at least weekly.
DIGITAL_READY_INTERNET = {"Daily", "Weekly"}

# Pilot: two-sided test, 5% significance, 80% power.
PILOT_ALPHA, PILOT_POWER = 0.05, 0.80
ORGANIC_MONTHLY_OPENING = 0.005    # assumed share of untouched prospects who open anyway in the pilot window

PROTECTED = ["sex"]
RANDOM_STATE = 42

LGBM_PARAMS = dict(
    n_estimators=3000, learning_rate=0.02, num_leaves=15, min_child_samples=40,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0,
    random_state=RANDOM_STATE, verbose=-1,
)
