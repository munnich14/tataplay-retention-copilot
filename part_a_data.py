"""part_a_data.py -- Part A: audit the raw exports, clean them, store them in SQLite and run sql/queries.sql.

Run:  python part_a_data.py
Reads  data/raw/{subscribers,recharges,plans}.csv
Writes data/clean/{subscribers,recharges,plans}.csv and data/tataplay.db
No missing value is filled here: imputation happens inside the Part B pipeline, after the split.
"""
import os
import re
import sqlite3

import pandas as pd

RAW, CLEAN = os.path.join("data", "raw"), os.path.join("data", "clean")
DB = os.path.join("data", "tataplay.db")
SQL_FILE = os.path.join("sql", "queries.sql")

CITY_MAP = {"bangalore": "Bengaluru", "bombay": "Mumbai", "madras": "Chennai", "calcutta": "Kolkata",
            "new delhi": "Delhi", "hyd": "Hyderabad", "chennai": "Chennai", "mumbai": "Mumbai",
            "bengaluru": "Bengaluru", "delhi": "Delhi", "hyderabad": "Hyderabad", "pune": "Pune", "kolkata": "Kolkata"}
AUTO_MAP = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}
NUMERIC_SUB = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week",
               "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d",
               "next_cycle_recharge_inr", "churned"]
PLAIN_NUMBER = re.compile(r"^-?\d+(\.\d+)?$")


def section(title):
    """Print a section header."""
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def audit_table(df, name):
    """Print shape, dtypes and missing count / percentage per column of a raw table."""
    section(f"AUDIT {name}: shape {df.shape}")
    blank = df.isna() | df.astype(str).apply(lambda c: c.str.strip() == "")
    out = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": blank.sum(),
                        "missing_pct": (blank.mean() * 100).round(2)})
    print(out.to_string())


def audit(subs_raw, rech_raw):
    """Audit the raw tables and print the reference figures."""
    # typed read only for the dtype view
    audit_table(pd.read_csv(os.path.join(RAW, "subscribers.csv")), "subscribers.csv")
    audit_table(pd.read_csv(os.path.join(RAW, "recharges.csv")), "recharges.csv")

    age = pd.to_numeric(subs_raw["age"], errors="coerce")
    facts = {
        "subscribers rows": len(subs_raw),
        "subscribers exact duplicate rows": int(subs_raw.duplicated().sum()),
        "distinct subscriber_id": subs_raw["subscriber_id"].nunique(),
        "blank age": int(subs_raw["age"].isna().sum()),
        "age values outside 10-100": int(((age < 10) | (age > 100)).sum()),
        "blank payment_mode": int(subs_raw["payment_mode"].isna().sum()),
        "distinct raw city spellings": subs_raw["city"].nunique(),
        "distinct raw auto_renew spellings": subs_raw["auto_renew"].nunique(),
        "blank next_cycle_recharge_inr": int(subs_raw["next_cycle_recharge_inr"].isna().sum()),
        "recharges rows": len(rech_raw),
        "recharges exact duplicate rows": int(rech_raw.duplicated().sum()),
        "distinct recharge_id": rech_raw["recharge_id"].nunique(),
        "amount_inr not plain numbers": int((~rech_raw["amount_inr"].str.strip().str.match(PLAIN_NUMBER)).sum()),
        "distinct raw status spellings": rech_raw["status"].nunique(),
        "recharge rows with unknown subscriber_id": int((~rech_raw["subscriber_id"].isin(subs_raw["subscriber_id"])).sum()),
    }
    section("AUDIT reference figures")
    for k, v in facts.items():
        print(f"{k:45s} {v:>8,}")
    print("raw city spellings:", sorted(subs_raw["city"].unique()))
    print("raw auto_renew spellings:", sorted(subs_raw["auto_renew"].unique()))
    print("raw status spellings:", sorted(rech_raw["status"].unique()))


def clean_subscribers(subs_raw):
    """Deduplicate, standardise city and auto_renew, null impossible ages. No imputation."""
    section("CLEAN subscribers")
    s = subs_raw.drop_duplicates().copy()
    print(f"rule 1 drop exact duplicates: {len(subs_raw) - len(s)} rows removed -> {len(s)} rows")

    before = s["city"].copy()
    s["city"] = s["city"].str.strip().str.lower().map(CITY_MAP)
    assert s["city"].notna().all(), "unmapped city spelling"
    print(f"rule 2 standardise city: {(before != s['city']).sum()} values changed")

    before = s["auto_renew"].copy()
    s["auto_renew"] = s["auto_renew"].str.strip().str.lower().map(AUTO_MAP)
    assert s["auto_renew"].notna().all()
    print(f"rule 3 auto_renew to Yes/No: {(before != s['auto_renew']).sum()} values changed")

    for c in NUMERIC_SUB:
        s[c] = pd.to_numeric(s[c], errors="coerce")
    bad_age = (s["age"] < 10) | (s["age"] > 100)
    s.loc[bad_age, "age"] = float("nan")
    print(f"rule 4 ages outside 10-100 set to missing: {int(bad_age.sum())} values")
    print(f"rule 5 numeric columns typed (blank stays missing); no missing value was filled")

    print("\ncity counts:\n" + s["city"].value_counts().to_string())
    print("\nauto_renew counts:\n" + s["auto_renew"].value_counts().to_string())
    print(f"\nmissing age {int(s['age'].isna().sum())}, missing payment_mode {int(s['payment_mode'].isna().sum())}")
    print(f"churned {int(s['churned'].sum())} of {len(s)} ({s['churned'].mean() * 100:.2f}%)")
    return s.reset_index(drop=True)


def clean_recharges(rech_raw, subs):
    """Deduplicate, drop orphans, lower-case status, coerce amounts (rebuild text ones), parse dates."""
    section("CLEAN recharges")
    r = rech_raw.drop_duplicates().copy()
    print(f"rule 1 drop exact duplicates: {len(rech_raw) - len(r)} rows removed -> {len(r)} rows")
    n = len(r)
    r = r[r["subscriber_id"].isin(subs["subscriber_id"])].copy()
    print(f"rule 2 drop rows with unknown subscriber: {n - len(r)} rows removed -> {len(r)} rows")

    before = r["status"].copy()
    r["status"] = r["status"].str.strip().str.lower()
    print(f"rule 3 lower-case status: {(before != r['status']).sum()} values changed")

    amt = pd.to_numeric(r["amount_inr"].str.strip(), errors="coerce")
    bad = amt.isna()
    monthly = r["subscriber_id"].map(subs.set_index("subscriber_id")["monthly_recharge_inr"])
    amt[bad] = monthly[bad]
    r["amount_inr"] = amt.astype(float)
    print(f"rule 4 amount_inr to number; text amounts rebuilt from monthly_recharge_inr: {int(bad.sum())} values")

    r["recharge_date"] = pd.to_datetime(r["recharge_date"], format="%Y-%m-%d")
    print(f"rule 5 recharge_date parsed as date: {r['recharge_date'].notna().sum()} values "
          f"({r['recharge_date'].min().date()} .. {r['recharge_date'].max().date()})")

    print("\nstatus counts:\n" + r["status"].value_counts().to_string())
    tot = r.loc[r["status"] == "success", "amount_inr"].sum()
    print(f"total successful recharge amount INR {tot:,.0f}")
    return r.reset_index(drop=True)


def load_queries(path=SQL_FILE):
    """Split sql/queries.sql on '-- name: Qn' markers and return {name: sql}."""
    text = open(path, encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


def store_and_query(subs, rech, plans):
    """Write the three clean tables to SQLite and run the four queries."""
    section("STORE in data/tataplay.db")
    if os.path.exists(DB):
        os.remove(DB)
    rech_db = rech.copy()
    rech_db["recharge_date"] = rech_db["recharge_date"].dt.strftime("%Y-%m-%d")
    with sqlite3.connect(DB) as con:
        subs.to_sql("subscribers", con, index=False)
        rech_db.to_sql("recharges", con, index=False)
        plans.to_sql("plans", con, index=False)
        for t in ("subscribers", "recharges", "plans"):
            print(t, con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0], "rows")
        print("SQLite version", sqlite3.sqlite_version)
        q = load_queries()
        pd.set_option("display.width", 200)

        section("Q1 revenue by plan")
        q1 = pd.read_sql(q["Q1"], con)
        print(q1.to_string(index=False))
        # confirm one row with pandas
        m = rech[rech["status"] == "success"].merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id") \
            .merge(plans, on="plan_id")
        g = m.groupby("plan_name").agg(revenue_inr=("amount_inr", "sum"), avg=("amount_inr", "mean"),
                                       subscribers=("subscriber_id", "nunique"))
        print("pandas check (Premium):", g.loc["Premium"].round(2).to_dict())
        assert abs(g.loc["Premium", "revenue_inr"] - q1.set_index("plan_name").loc["Premium", "revenue_inr"]) < 1e-6

        section("Q2 subscribers who never successfully recharged")
        q2 = pd.read_sql(q["Q2"], con)
        print(f"{len(q2)} subscribers, of whom {(q2['tenure_months'] == 0).sum()} have tenure_months = 0")
        print("tenure distribution:", q2["tenure_months"].value_counts().sort_index().to_dict())

        section("Q3 ranking within a city")
        q3 = pd.read_sql(q["Q3"], con)
        summary = q3.groupby("city").agg(rank_eq_1=("rnk", lambda x: (x == 1).sum()),
                                         row_number_eq_1=("row_num", lambda x: (x == 1).sum()))
        print(summary.to_string())
        print("\nKolkata first four rows:")
        print(q3[q3["city"] == "Kolkata"].head(4).to_string(index=False))

        section("Q4 running total TP00010")
        print(pd.read_sql(q["Q4"], con).to_string(index=False))


def main():
    """Run the whole of Part A."""
    os.makedirs(CLEAN, exist_ok=True)
    subs_raw = pd.read_csv(os.path.join(RAW, "subscribers.csv"), dtype=str, keep_default_na=False, na_values=[""])
    rech_raw = pd.read_csv(os.path.join(RAW, "recharges.csv"), dtype=str, keep_default_na=False, na_values=[""])
    plans = pd.read_csv(os.path.join(RAW, "plans.csv"))

    audit(subs_raw, rech_raw)
    subs = clean_subscribers(subs_raw)
    rech = clean_recharges(rech_raw, subs)

    subs.to_csv(os.path.join(CLEAN, "subscribers.csv"), index=False)
    out = rech.copy()
    out["recharge_date"] = out["recharge_date"].dt.strftime("%Y-%m-%d")
    out.to_csv(os.path.join(CLEAN, "recharges.csv"), index=False)
    plans.to_csv(os.path.join(CLEAN, "plans.csv"), index=False)
    print("\nwrote data/clean/subscribers.csv, recharges.csv, plans.csv")

    store_and_query(subs, rech, plans)


if __name__ == "__main__":
    main()
