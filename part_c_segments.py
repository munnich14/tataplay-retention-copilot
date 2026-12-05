"""part_c_segments.py -- Part C: K-means segments, spend model (Linear / Ridge / Lasso) and revenue at risk.

Run:  python part_c_segments.py
Reads  data/clean/subscribers.csv (Part A), outputs/test_scores.csv (Part B)
Writes outputs/segments.csv, outputs/retention_priority.csv
"""
import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

OUT = "outputs"
SEG_COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
VIEW_COLS = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
SPEND_X = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
           "sports_hours_per_week", "channels_watched", "support_calls_90d"]
SPEND_Y = "next_cycle_recharge_inr"
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
FINAL_K = 4
NEW_SUB = {"tenure_months": 4, "hours_watched_per_week": 15, "monthly_recharge_inr": 520}


def section(title):
    """Print a section header."""
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def name_segments(profile):
    """Give each cluster a business name and action.

    Premium = highest mean monthly recharge; At-Risk = highest churn rate.
    Of the remaining clusters, the lower-spend one is the budget segment, the other the established core.
    """
    names = {}
    premium = profile["monthly_recharge_inr"].idxmax()
    at_risk = profile.drop(index=premium)["churn_rate"].idxmax()
    names[premium] = ("Premium Binge Watchers", "Protect: priority technician SLA, early access to new HD/sports content")
    names[at_risk] = ("At-Risk New Joiners", "Onboard: welcome call, set up auto-renew in month 1, free add-on trial")
    rest = profile.drop(index=[premium, at_risk]).sort_values("monthly_recharge_inr")
    labels = [("Budget Light Viewers", "Keep cheap: value packs, nudge UPI auto-renew, no discounting"),
              ("Loyal Family Core", "Grow: upsell HD / regional add-on packs at cycle start")]
    for (cid, _), lab in zip(rest.iterrows(), labels[-len(rest):] if len(rest) < 2 else labels):
        names[cid] = lab
    for cid in profile.index:                       # any extra cluster for K > 4
        names.setdefault(cid, (f"Segment {cid}", "Monitor"))
    return names


def main():
    """Run the whole of Part C."""
    os.makedirs(OUT, exist_ok=True)
    pd.set_option("display.width", 200)
    subs = pd.read_csv("data/clean/subscribers.csv")

    # ---------------------------------------------------------------- 1. K-means sweep
    section("1. K-means sweep on standardised tenure, weekly hours, monthly recharge")
    scaler = StandardScaler().fit(subs[SEG_COLS])
    Z = scaler.transform(subs[SEG_COLS])
    rows = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
        rows.append({"K": k, "inertia": round(km.inertia_, 1), "silhouette": round(silhouette_score(Z, km.labels_), 3)})
    sweep = pd.DataFrame(rows)
    sweep["inertia_drop_pct"] = (-sweep["inertia"].pct_change() * 100).round(1)
    print(sweep.to_string(index=False))

    # ---------------------------------------------------------------- 2. profile, name, assign
    section(f"2. profile for K = {FINAL_K}")
    km = KMeans(n_clusters=FINAL_K, n_init=10, random_state=42).fit(Z)
    subs["segment_id"] = km.labels_
    profile = subs.groupby("segment_id").agg(size=("subscriber_id", "count"), tenure_months=("tenure_months", "mean"),
                                             hours_watched_per_week=("hours_watched_per_week", "mean"),
                                             monthly_recharge_inr=("monthly_recharge_inr", "mean"),
                                             churn_rate=("churned", "mean"))
    names = name_segments(profile)
    profile["segment_name"] = [names[i][0] for i in profile.index]
    profile["recommended_action"] = [names[i][1] for i in profile.index]
    print(profile.round({"tenure_months": 1, "hours_watched_per_week": 1, "monthly_recharge_inr": 0,
                         "churn_rate": 3}).to_string())
    subs["segment_name"] = subs["segment_id"].map(lambda i: names[i][0])
    subs[["subscriber_id", "segment_id", "segment_name"]].to_csv(os.path.join(OUT, "segments.csv"), index=False)
    print(f"\nwrote outputs/segments.csv ({len(subs)} rows)")

    section("2b. assign a new subscriber by hand")
    x = np.array([[NEW_SUB[c] for c in SEG_COLS]], dtype=float)
    z = (x - scaler.mean_) / scaler.scale_                      # manual standardisation with the fitted scaler
    dists = np.sqrt(((km.cluster_centers_ - z) ** 2).sum(axis=1))
    print(f"new subscriber {NEW_SUB}")
    print(f"scaled: {np.round(z[0], 3).tolist()}")
    for i, d in sorted(enumerate(dists), key=lambda t: t[1]):
        print(f"  centroid {i} ({names[i][0]:24s}) distance {d:.3f}")
    nearest = int(np.argmin(dists))
    pred = int(km.predict(pd.DataFrame(z, columns=SEG_COLS).values)[0])
    print(f"hand nearest = {nearest}, kmeans.predict = {pred}, agree: {nearest == pred}")
    assert nearest == pred

    # ---------------------------------------------------------------- 3. collinearity and spend model
    section("3a. correlation of viewing columns")
    corr = subs[VIEW_COLS].corr()
    print(corr.round(3).to_string())
    pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(VIEW_COLS) for b in VIEW_COLS[i + 1:]]
    print("\npairs with |r| > 0.9:")
    for a, b, r in sorted(pairs, key=lambda t: -abs(t[2])):
        print(f"  {a:24s} {b:24s} {r:.3f} {'ABOVE 0.9' if abs(r) > 0.9 else ''}")

    section("3b. spend model on churned = 0")
    stay = subs[subs["churned"] == 0]
    X_train, X_test, y_train, y_test = train_test_split(stay[SPEND_X], stay[SPEND_Y], test_size=0.2, random_state=42)
    print(f"train {len(X_train)} rows, test {len(X_test)} rows")
    models = {}
    lin = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]).fit(X_train, y_train)
    models["LinearRegression"] = (lin, None, cross_val_score(lin, X_train, y_train, cv=5, scoring="r2").mean())
    for name, est in [("Ridge", Ridge()), ("Lasso", Lasso(max_iter=10000))]:
        gs = GridSearchCV(Pipeline([("scaler", StandardScaler()), ("model", est)]), {"model__alpha": ALPHAS},
                          cv=5, scoring="r2").fit(X_train, y_train)
        models[name] = (gs.best_estimator_, gs.best_params_["model__alpha"], gs.best_score_)
    rows = []
    for name, (m, alpha, cv_r2) in models.items():
        p = m.predict(X_test)
        rows.append({"model": name, "best_alpha": alpha, "cv_r2": round(cv_r2, 4), "test_r2": round(r2_score(y_test, p), 4),
                     "test_mae": round(mean_absolute_error(y_test, p), 2),
                     "test_rmse": round(float(np.sqrt(mean_squared_error(y_test, p))), 2)})
    print(pd.DataFrame(rows).to_string(index=False))
    coefs = pd.DataFrame({n: m.named_steps["model"].coef_ for n, (m, _, _) in models.items()}, index=SPEND_X)
    print("\ncoefficients on standardised features:")
    print(coefs.round(3).to_string())

    section("3c. Lasso zero coefficients")
    lasso_coef = coefs["Lasso"]
    print("exactly zero:", list(lasso_coef[lasso_coef == 0].index))

    section("3d. stability of the hours_watched_per_week coefficient over five 80% subsamples")
    h = SPEND_X.index("hours_watched_per_week")
    stab = {"LinearRegression": [], "Ridge(alpha=30)": []}
    for k in range(5):
        Xs = X_train.sample(frac=0.8, random_state=k)
        ys = y_train.loc[Xs.index]
        for name, est in [("LinearRegression", LinearRegression()), ("Ridge(alpha=30)", Ridge(alpha=30))]:
            m = Pipeline([("scaler", StandardScaler()), ("model", est)]).fit(Xs, ys)
            stab[name].append(m.named_steps["model"].coef_[h])
    for name, v in stab.items():
        print(f"{name:17s} coefs {np.round(v, 2).tolist()}  std(ddof=0) {np.std(v):.2f}  std(ddof=1) {np.std(v, ddof=1):.2f}")

    # ---------------------------------------------------------------- 4. revenue at risk
    section("4. revenue at risk on Part B test subscribers")
    ridge = models["Ridge"][0]
    scores = pd.read_csv(os.path.join(OUT, "test_scores.csv"))
    t = scores.merge(subs[["subscriber_id", "segment_name"] + SPEND_X], on="subscriber_id")
    t["predicted_next_recharge_inr"] = ridge.predict(t[SPEND_X]).round(2)
    t["revenue_at_risk_inr"] = (t["churn_probability"] * t["predicted_next_recharge_inr"]).round(2)
    top = t.sort_values("revenue_at_risk_inr", ascending=False).head(15)
    top = top[["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr",
               "segment_name", "churned"]]
    top.to_csv(os.path.join(OUT, "retention_priority.csv"), index=False)
    print(top.round(3).to_string(index=False))
    print(f"\nsum of revenue at risk (top 15): INR {top['revenue_at_risk_inr'].sum():,.2f}")
    print(f"actually churned: {int(top['churned'].sum())} of 15")
    print(f"total revenue at risk, all 480 test subscribers: INR {t['revenue_at_risk_inr'].sum():,.2f}")


if __name__ == "__main__":
    main()
