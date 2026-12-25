import logging
import urllib.request
import zlib

import pandas as pd

from src import config

log = logging.getLogger("pipeline")


def load_raw(path=config.RAW_FILE):
    if not path.exists() and path == config.RAW_FILE:
        log.info("Downloading data...")
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(config.DATA_URL, path)
    return pd.read_csv(path)


def validate(df, need_target=True):
    required = [config.ID_COL] + config.FEATURES + ([config.TARGET] if need_target else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if df.empty:
        raise ValueError("File has no rows")
    if df[config.ID_COL].duplicated().any():
        raise ValueError("Duplicate customer IDs found")
    if (pd.to_numeric(df["MonthlyCharges"], errors="coerce") < 0).any():
        raise ValueError("Negative MonthlyCharges found")
    if need_target and not set(df[config.TARGET].unique()) <= {"Yes", "No"}:
        raise ValueError("Churn must contain only Yes or No")


def clean(df):
    df = df.copy()
    for col in config.NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # new customers have a blank TotalCharges
    df.loc[df["tenure"] == 0, "TotalCharges"] = 0
    if config.TARGET in df.columns:
        df[config.TARGET] = (df[config.TARGET] == "Yes").astype(int)
    return df


def split(df):
    # same customer ID always goes to the same set
    is_test = df[config.ID_COL].map(lambda i: zlib.crc32(str(i).encode()) % 100 < 20)
    return df[~is_test], df[is_test]
