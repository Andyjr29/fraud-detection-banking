# Feature engineering : uniquement a partir de Time et Amount
import numpy as np
import pandas as pd

# groupe de features -> colonnes creees
FEATURE_GROUPS = {
    "hour": ["hour"],
    "log_amount": ["log_amount"],
    "amount_flags": ["amount_low", "amount_high"],
    "delta_prev": ["delta_prev_log"],
}


def add_delta_prev(df):
    # df doit etre dans l'ordre chronologique du flux (ordre du CSV apres dedoublonnage)
    assert df["Time"].is_monotonic_increasing, "df doit etre trie par Time"
    out = df.copy()
    out["delta_prev_log"] = np.log1p(out["Time"].diff().fillna(0))
    return out


def fit_amount_bounds(amount, q_low=0.05, q_high=0.95):
    # seuils appris sur le train uniquement
    return {"low": float(amount.quantile(q_low)), "high": float(amount.quantile(q_high))}


def add_basic_features(df, bounds):
    out = df.copy()
    out["hour"] = (out["Time"] // 3600) % 24
    out["log_amount"] = np.log1p(out["Amount"])
    out["amount_low"] = (out["Amount"] <= bounds["low"]).astype(int)
    out["amount_high"] = (out["Amount"] >= bounds["high"]).astype(int)
    return out
