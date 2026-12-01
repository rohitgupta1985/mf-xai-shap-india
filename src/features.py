"""
Feature engineering and data splitting for the MF-XAI thesis.

All features at date t use information available at the close of day t only.
Two targets, both looking H trading days ahead (default H = 20, about 1 month):
  target_vol : forward realised volatility, annualised % = std(daily returns
               t+1..t+H) * sqrt(252) * 100           -> main (risk) target
  target_ret : forward return, % = (NAV[t+H] / NAV[t] - 1) * 100
                                                     -> secondary (return) target
"""
import numpy as np
import pandas as pd

# AMFI renamed some sub-categories over time - map them to one label
SUBCAT_MAP = {
    "Sectoral Fund": "Sectoral/ Thematic",
    "Thematic Fund": "Sectoral/ Thematic",
    "Dynamic Asset Allocation or Balanced Advantage": "Balanced Advantage / Dynamic Asset Allocation",
    "Balanced Advantage Fund/ Dynamic Asset Allocation": "Balanced Advantage / Dynamic Asset Allocation",
}


def load_nav(path):
    df = pd.read_csv(path, parse_dates=["nav_date"])
    df["sub_category"] = df["sub_category"].str.strip().replace(SUBCAT_MAP)
    # Liquid/overnight funds publish weekend NAVs; keep Mon-Fri so every
    # scheme shares the same trading calendar
    df = df[df.nav_date.dt.dayofweek < 5]
    return df.sort_values(["scheme_code", "nav_date"]).reset_index(drop=True)


def build_features(df, horizon=20):
    df = df.copy()
    g = df.groupby("scheme_code", group_keys=False)
    nav = df["nav_value"]
    df["ret_1d"] = g["nav_value"].pct_change()

    # --- past returns over several windows (momentum) ---
    for w in (5, 10, 20, 60):
        df[f"ret_{w}d"] = g["nav_value"].pct_change(w)
    # --- lagged daily returns ---
    for k in (1, 2, 3, 4, 5):
        df[f"ret_lag{k}"] = g["ret_1d"].shift(k - 1) if k > 1 else df["ret_1d"]
    # --- rolling statistics of daily returns ---
    for w in (7, 14, 30):
        r = g["ret_1d"]
        df[f"roll_mean_{w}"] = r.transform(lambda s: s.rolling(w).mean())
        df[f"roll_std_{w}"] = r.transform(lambda s: s.rolling(w).std())
    # --- trend: distance of NAV from moving averages and from 60-day high ---
    for w in (20, 50):
        df[f"nav_vs_ma{w}"] = nav / g["nav_value"].transform(lambda s: s.rolling(w).mean()) - 1
    df["drawdown_60"] = nav / g["nav_value"].transform(lambda s: s.rolling(60).max()) - 1

    # --- peer / market context, built from the dataset itself ---
    # mean 5-day return of all funds in the same category on the same date
    df["cat_ret_5d"] = df.groupby(["category", "nav_date"])["ret_5d"].transform("mean")
    eq = df[df.category == "Equity"].groupby("nav_date")["ret_1d"].mean()
    df["mkt_eq_ret_1d"] = df["nav_date"].map(eq)          # equity-market proxy
    df["mkt_eq_ret_5d"] = df["nav_date"].map(
        df[df.category == "Equity"].groupby("nav_date")["ret_5d"].mean())

    # --- calendar ---
    df["day_of_week"] = df.nav_date.dt.dayofweek
    df["month"] = df.nav_date.dt.month

    # --- category one-hot ---
    for c in ("Equity", "Debt", "Hybrid"):
        df[f"cat_{c}"] = (df.category == c).astype(int)

    # --- targets (the only columns that look into the future) ---
    df["target_ret"] = (g["nav_value"].shift(-horizon) / nav - 1) * 100
    fwd_std = g["ret_1d"].transform(
        lambda s: s[::-1].rolling(horizon).std()[::-1].shift(-1))
    df["target_vol"] = fwd_std * np.sqrt(252) * 100
    # naive baselines, computed only from the past
    df["base_vol_trailing"] = g["ret_1d"].transform(
        lambda s: s.rolling(horizon).std()) * np.sqrt(252) * 100
    df["base_ret_trailing"] = g["nav_value"].pct_change(horizon) * 100
    return df


FEATURES = (
    ["ret_1d", "ret_5d", "ret_10d", "ret_20d", "ret_60d"]
    + [f"ret_lag{k}" for k in (2, 3, 4, 5)]
    + [f"roll_{s}_{w}" for w in (7, 14, 30) for s in ("mean", "std")]
    + ["nav_vs_ma20", "nav_vs_ma50", "drawdown_60"]
    + ["cat_ret_5d", "mkt_eq_ret_1d", "mkt_eq_ret_5d"]
)

# Built but NOT used as model inputs:
#  * calendar features - with only ~2 years of training data each month appears twice, so "month" lets a
#    model memorise specific past episodes (e.g. June 2024) instead of learning risk behaviour. The SHAP
#    audit in notebook 04 shows this; they were removed after that audit.
#  * category one-hots - constant inside the per-category models, so they carry no information.
CALENDAR = ["day_of_week", "month"]
CATEGORY_DUMMIES = ["cat_Equity", "cat_Debt", "cat_Hybrid"]


def time_split(df, test_frac=0.2, val_frac=0.1, horizon=20):
    """
    Chronological split on a single date cut-off shared by all schemes.
    A gap of `horizon` trading days is dropped before each boundary so that
    no training target overlaps the next period (prevents look-ahead leakage).
    Returns train, val, test DataFrames.
    """
    dates = np.sort(df.nav_date.unique())
    n = len(dates)
    test_start = dates[int(n * (1 - test_frac))]
    val_start = dates[int(n * (1 - test_frac - val_frac))]
    gap = lambda d: dates[max(np.searchsorted(dates, d) - horizon, 0)]
    train = df[df.nav_date < gap(val_start)]
    val = df[(df.nav_date >= val_start) & (df.nav_date < gap(test_start))]
    test = df[df.nav_date >= test_start]
    return train, val, test
