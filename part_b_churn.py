"""part_b_churn.py -- Part B: churn prediction you can trust.

Run:  python part_b_churn.py
Reads  data/clean/subscribers.csv, data/clean/recharges.csv (via features.py)
Writes outputs/churn_model.joblib, outputs/churn_threshold.json, outputs/test_scores.csv

Order in which the sets are used:
  1. train      -> fit every preprocessor and model, GridSearchCV (5-fold CV inside train only)
  2. validation -> model comparison, depth sweep, leakage experiment, cost-based threshold choice, model selection
  3. test       -> touched once at the end, with the frozen models and frozen thresholds
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import (CATEGORICAL, FEATURES, LEAKY_CATEGORICAL, LEAKY_NUMERIC, NUMERIC, TARGET,
                      load_clean_table)

OUT = "outputs"
COST_FN, COST_FP = 1200, 300          # missed churner, needless offer
THRESHOLDS = np.round(np.arange(0.10, 0.9001, 0.05), 2)


def section(title):
    """Print a section header."""
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def make_preprocessor(numeric=NUMERIC, categorical=CATEGORICAL):
    """Median-impute + scale numerics, mode-impute + one-hot categoricals."""
    num = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)])


def make_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    """Preprocessor + model in one Pipeline, so nothing is fitted outside the training rows."""
    return Pipeline([("prep", make_preprocessor(numeric, categorical)), ("model", model)])


def churn_metrics(y, pred):
    """Accuracy, precision, recall and F1 of the churn class."""
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0)}


def cost(y, pred):
    """Business cost: 1,200 per missed churner + 300 per needless offer."""
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return COST_FN * fn + COST_FP * fp


def fmt(d):
    """Format a metric dict to 3 decimals."""
    return {k: round(float(v), 3) for k, v in d.items()}


def main():
    """Run the whole of Part B."""
    os.makedirs(OUT, exist_ok=True)
    pd.set_option("display.width", 200)
    df = load_clean_table()

    # ---------------------------------------------------------------- 1. framing / class balance
    section("1. class balance")
    print(f"churners {int(df[TARGET].sum())} of {len(df)} ({df[TARGET].mean() * 100:.2f}%)")

    # ---------------------------------------------------------------- 2. modelling table + split
    section("2a. modelling table")
    print(f"{len(NUMERIC)} numeric + {len(CATEGORICAL)} categorical features")
    print(f"recency_days missing for {int(df['recency_days'].isna().sum())} subscribers")

    X = df[["subscriber_id"] + FEATURES + LEAKY_NUMERIC + LEAKY_CATEGORICAL]
    y = df[TARGET]
    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25, stratify=y_rest,
                                                      random_state=42)
    section("2b. split")
    for n, (a, b) in {"train": (X_train, y_train), "validation": (X_val, y_val), "test": (X_test, y_test)}.items():
        print(f"{n:11s} {len(a):5d} rows {int(b.sum()):4d} churners")

    section("2c. leakage experiment (validation set)")
    leaky = make_pipeline(RandomForestClassifier(n_estimators=100, random_state=42),
                          NUMERIC + LEAKY_NUMERIC, CATEGORICAL + LEAKY_CATEGORICAL)
    leaky.fit(X_train, y_train)
    clean = make_pipeline(RandomForestClassifier(n_estimators=100, random_state=42))
    clean.fit(X_train[FEATURES], y_train)
    for name, m, cols in [("with leakage", leaky, FEATURES + LEAKY_NUMERIC + LEAKY_CATEGORICAL),
                          ("without leakage", clean, FEATURES)]:
        p = m.predict(X_val[cols])
        print(f"{name:16s} accuracy {accuracy_score(y_val, p):.3f}  churn F1 {f1_score(y_val, p):.3f}")

    # from here on only the 16 legitimate features are used
    Xtr, Xva, Xte = X_train[FEATURES], X_val[FEATURES], X_test[FEATURES]

    # ---------------------------------------------------------------- 3. preprocessing
    section("3. preprocessing fitted on training rows only")
    prep = make_preprocessor().fit(Xtr)
    Z = prep.transform(Xtr)
    Z = Z.toarray() if hasattr(Z, "toarray") else Z
    num_pipe = prep.named_transformers_["num"]
    age_idx, ten_idx = NUMERIC.index("age"), NUMERIC.index("tenure_months")
    print(f"output columns: {Z.shape[1]}")
    print(f"learned median age: {num_pipe.named_steps['imputer'].statistics_[age_idx]:.1f}")
    print(f"scaler mean tenure_months (train): {num_pipe.named_steps['scaler'].mean_[ten_idx]:.2f}  "
          f"vs full-data mean {df['tenure_months'].mean():.2f}")
    def dense(a):
        return a.toarray() if hasattr(a, "toarray") else np.asarray(a)
    nans = [int(np.isnan(dense(prep.transform(x))).sum()) for x in (Xtr, Xva, Xte)]
    print(f"missing values after transform (train / val / test): {nans[0]} / {nans[1]} / {nans[2]}")
    assert sum(nans) == 0

    # ---------------------------------------------------------------- 4. baselines and simple models
    section("4. baseline and simple models (validation)")
    dummy = DummyClassifier(strategy="most_frequent").fit(Xtr, y_train)
    pd_ = dummy.predict(Xva)
    print(f"majority baseline: accuracy {accuracy_score(y_val, pd_):.3f}  F1 {f1_score(y_val, pd_, zero_division=0):.3f}")
    lr = make_pipeline(LogisticRegression(max_iter=1000)).fit(Xtr, y_train)
    print("logistic regression:", fmt(churn_metrics(y_val, lr.predict(Xva))))
    for name, model in [("decision tree", DecisionTreeClassifier(random_state=42)),
                        ("random forest", RandomForestClassifier(n_estimators=100, random_state=42))]:
        m = make_pipeline(model).fit(Xtr, y_train)
        print(f"{name:14s} train accuracy {accuracy_score(y_train, m.predict(Xtr)):.3f}  "
              f"validation F1 {f1_score(y_val, m.predict(Xva)):.3f}")
    print("\ndepth sweep (decision tree):")
    rows = []
    for d in range(1, 11):
        m = make_pipeline(DecisionTreeClassifier(max_depth=d, random_state=42)).fit(Xtr, y_train)
        rows.append({"max_depth": d, "train_accuracy": round(accuracy_score(y_train, m.predict(Xtr)), 3),
                     "val_f1": round(f1_score(y_val, m.predict(Xva)), 3)})
    sweep = pd.DataFrame(rows)
    print(sweep.to_string(index=False))
    print(f"best validation F1 at depth {int(sweep.loc[sweep['val_f1'].idxmax(), 'max_depth'])}")

    # ---------------------------------------------------------------- 5. tune with CV
    section("5. GridSearchCV on training rows (StratifiedKFold 5, shuffle, rs=42, scoring f1)")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lr_grid = {"model__C": [0.01, 0.1, 1, 10, 100]}
    rf_grid = {"model__n_estimators": [50, 100, 150], "model__max_depth": [3, 4, 5, 6, 8],
               "model__max_features": [3, 4, 5]}
    gs_lr = GridSearchCV(make_pipeline(LogisticRegression(max_iter=1000)), lr_grid, cv=cv, scoring="f1").fit(Xtr, y_train)
    gs_rf = GridSearchCV(make_pipeline(RandomForestClassifier(random_state=42)), rf_grid, cv=cv,
                         scoring="f1").fit(Xtr, y_train)
    for name, gs in [("logistic regression", gs_lr), ("random forest", gs_rf)]:
        n = len(gs.cv_results_["params"])
        i = gs.best_index_
        print(f"{name}: {n} combinations, {n * 5} fits; best {gs.best_params_}; "
              f"CV F1 {gs.cv_results_['mean_test_score'][i]:.3f} (std {gs.cv_results_['std_test_score'][i]:.3f})")
    print("\nlogistic regression CV F1 per C:")
    print(pd.DataFrame({"C": gs_lr.cv_results_["param_model__C"], "mean_f1": gs_lr.cv_results_["mean_test_score"].round(3),
                        "std_f1": gs_lr.cv_results_["std_test_score"].round(3)}).to_string(index=False))

    # ---------------------------------------------------------------- 6. threshold by cost, then test once
    section("6. cost-based threshold on validation set")
    tuned = {"random_forest": gs_rf.best_estimator_, "logistic_regression": gs_lr.best_estimator_}
    chosen, curves = {}, {}
    for name, m in tuned.items():
        p = m.predict_proba(Xva)[:, 1]
        curve = [(t, cost(y_val, (p >= t).astype(int))) for t in THRESHOLDS]
        curves[name] = curve
        t_best, c_best = min(curve, key=lambda tc: (tc[1], tc[0]))
        chosen[name] = (float(t_best), int(c_best))
        print(f"{name}: cheapest threshold {t_best:.2f}, validation cost INR {c_best:,}")
    print("\nvalidation cost curve:")
    print(pd.DataFrame({"threshold": THRESHOLDS, **{k: [c for _, c in v] for k, v in curves.items()}}).to_string(index=False))

    selected = min(chosen, key=lambda k: chosen[k][1])
    print(f"\nselected by validation cost: {selected}")

    section("6b. test set -- used once, with frozen models and thresholds")
    n_churn = int(y_test.sum())
    print(f"no action cost INR {COST_FN * n_churn:,};  offer everybody INR {COST_FP * (len(y_test) - n_churn):,}")
    test_rows = []
    for name, m in tuned.items():
        t = chosen[name][0]
        pred = (m.predict_proba(Xte)[:, 1] >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        met = churn_metrics(y_test, pred)
        test_rows.append({"model": name, "threshold": t, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                          "precision": round(met["precision"], 3), "recall": round(met["recall"], 3),
                          "f1": round(met["f1"], 3), "cost_inr": cost(y_test, pred),
                          "cost_pct_of_no_action": round(100 * cost(y_test, pred) / (COST_FN * n_churn), 1)})
    tr = pd.DataFrame(test_rows)
    print(tr.to_string(index=False))
    s = tr.set_index("model").loc[selected]
    print(f"\nselected model bars: cost {s['cost_inr']:,} <= 74,160? {s['cost_inr'] <= 74160};  "
          f"recall {s['recall']} >= 0.55? {s['recall'] >= 0.55};  F1 {s['f1']} >= 0.50? {s['f1'] >= 0.50}")

    # ---------------------------------------------------------------- 7. explain, persist, score
    section("7a. explanation")
    rf_best = gs_rf.best_estimator_
    names = rf_best.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(rf_best.named_steps["model"].feature_importances_, index=names).sort_values(ascending=False)
    print("random forest top 5 importances:\n" + imp.head(5).round(3).to_string())
    lr_best = gs_lr.best_estimator_
    coef = pd.Series(lr_best.named_steps["model"].coef_[0],
                     index=lr_best.named_steps["prep"].get_feature_names_out())
    print("\nlogistic regression coefficients (standardised numerics):")
    print(coef[[f"num__{c}" for c in NUMERIC]].round(3).to_string())
    print("\nlargest categorical coefficients:")
    print(coef[[c for c in coef.index if c.startswith("cat__")]].sort_values().round(3).to_string())

    section("7b. persist and reload")
    model = tuned[selected]
    joblib.dump(model, os.path.join(OUT, "churn_model.joblib"))
    with open(os.path.join(OUT, "churn_threshold.json"), "w") as f:
        json.dump({"model": selected, "threshold": chosen[selected][0], "validation_cost_inr": chosen[selected][1]}, f, indent=2)
    reloaded = joblib.load(os.path.join(OUT, "churn_model.joblib"))
    t = chosen[selected][0]
    p1, p2 = model.predict_proba(Xte)[:, 1], reloaded.predict_proba(Xte)[:, 1]
    same = np.array_equal((p1 >= t).astype(int), (p2 >= t).astype(int)) and np.array_equal(p1, p2)
    print(f"reloaded model reproduces test probabilities and predictions exactly: {same}")
    assert same

    section("7c. test scores")
    scores = pd.DataFrame({"subscriber_id": X_test["subscriber_id"].values, "churn_probability": p2,
                           "churned": y_test.values})
    scores.to_csv(os.path.join(OUT, "test_scores.csv"), index=False)
    print(f"wrote outputs/test_scores.csv ({len(scores)} rows)")


if __name__ == "__main__":
    main()
