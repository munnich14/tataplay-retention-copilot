"""features.py -- shared feature building for Part B (training) and copilot.py (re-scoring).

Both callers build the modelling row through build_table(), so the training features and the
re-scoring features are computed by exactly the same code.
"""
import sqlite3

import numpy as np
import pandas as pd

SNAPSHOT = pd.Timestamp("2026-03-31")
TARGET = "churned"
NUMERIC = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week",
           "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d",
           "n_success_6m", "n_failed_6m", "recency_days"]
CATEGORICAL = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUMERIC + CATEGORICAL
# columns that do not exist at prediction time (see data dictionary "Known when")
LEAKY_NUMERIC = ["next_cycle_recharge_inr"]
LEAKY_CATEGORICAL = ["closure_request_logged"]


def recharge_features(rech, snapshot=SNAPSHOT):
    """Per subscriber: n_success_6m, n_failed_6m and recency_days, using recharges on or before the snapshot.

    rech needs subscriber_id, recharge_date (date-like), status (lower case).
    recency_days = days from the snapshot to the last successful recharge (NaN if there is none).
    """
    r = rech.copy()
    r["recharge_date"] = pd.to_datetime(r["recharge_date"])
    r = r[r["recharge_date"] <= snapshot]
    succ = r["status"] == "success"
    g = pd.DataFrame({
        "n_success_6m": succ.groupby(r["subscriber_id"]).sum(),
        "n_failed_6m": (r["status"] == "failed").groupby(r["subscriber_id"]).sum(),
    })
    last = r[succ].groupby("subscriber_id")["recharge_date"].max()
    g["recency_days"] = (snapshot - last).dt.days
    return g.reset_index()


def build_table(subs, rech, snapshot=SNAPSHOT):
    """Join the three recharge features to each subscriber row.

    Subscribers with no recharge rows get 0 for both counts and NaN recency.
    Python None values (as they arrive from SQLite) are converted to NaN so the pipeline imputes them.
    """
    subs = subs.replace({None: np.nan})
    rf = recharge_features(rech, snapshot) if len(rech) else \
        pd.DataFrame(columns=["subscriber_id", "n_success_6m", "n_failed_6m", "recency_days"])
    t = subs.merge(rf, on="subscriber_id", how="left")
    t["n_success_6m"] = t["n_success_6m"].fillna(0).astype(int)
    t["n_failed_6m"] = t["n_failed_6m"].fillna(0).astype(int)
    t["recency_days"] = pd.to_numeric(t["recency_days"], errors="coerce").astype(float)
    for c in NUMERIC:
        t[c] = pd.to_numeric(t[c], errors="coerce").astype(float)
    for c in CATEGORICAL:
        t[c] = t[c].astype(object).where(t[c].notna(), np.nan)
    return t


def load_clean_table(clean_dir="data/clean"):
    """Build the full modelling table from the clean CSVs written by Part A."""
    subs = pd.read_csv(f"{clean_dir}/subscribers.csv")
    rech = pd.read_csv(f"{clean_dir}/recharges.csv")
    return build_table(subs, rech)


def load_from_db(subscriber_id, db="data/tataplay.db"):
    """Read one subscriber and its recharges from SQLite with SQL and build its feature row."""
    with sqlite3.connect(db) as con:
        subs = pd.read_sql("SELECT * FROM subscribers WHERE subscriber_id = ?", con, params=(subscriber_id,))
        rech = pd.read_sql("SELECT subscriber_id, recharge_date, status FROM recharges "
                           "WHERE subscriber_id = ? AND recharge_date <= ?", con,
                           params=(subscriber_id, SNAPSHOT.strftime("%Y-%m-%d")))
    return build_table(subs, rech)
