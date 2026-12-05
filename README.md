# Tata Play Subscriber Retention & Support Copilot

## Overview

An internal tool, built as one repository, that tackles the three problems raised in the weekly retention review:

| Part | What it does | Main outputs |
|---|---|---|
| A | Audits and cleans the messy subscriber and recharge exports, stores them in SQLite and runs four analytical SQL queries | `data/clean/*.csv`, `data/tataplay.db`, `sql/queries.sql` |
| B | Predicts which subscribers cancel in April 2026, without leakage, with cross-validated tuning and a cost-based alert threshold | `outputs/churn_model.joblib`, `outputs/test_scores.csv` |
| C | K-means segments, a Ridge/Lasso next-cycle spend model, and a ranked revenue-at-risk list | `outputs/segments.csv`, `outputs/retention_priority.csv` |
| D | A reliable chat-API client, few-shot ticket classifier, Pydantic-validated ticket extraction, a grounded RAG policy assistant, and a retention-brief writer that combines Parts A–D | `outputs/ticket_classification.csv`, `outputs/ticket_extractions.jsonl`, `outputs/rag_eval.csv`, `outputs/retention_briefs.jsonl` |

All data is synthetic and fictional (made by `generate_data.py`); the brand name only frames the scenario. Money is in INR.
Every language-model call goes through the supplied offline `mock_llm.py` (no key, no network, no cost).

**Repository layout**

```
generate_data.py        supplied, unmodified
mock_llm.py             supplied, unmodified
requirements.txt        pip freeze of the environment used
.gitignore  .env.example
features.py             shared feature builder (Part B training + copilot re-scoring)
llm_client.py           call_llm(): headers, payload, retry on 429, errors, live switch
rag.py                  chunk_text(), Chroma collection, retrieve(), answer()
part_a_data.py          Part A
part_b_churn.py         Part B
part_c_segments.py      Part C
part_d1_client_demo.py  Part D task 1
part_d2_classify.py     Part D task 2
part_d3_extract.py      Part D task 3
part_d4_rag.py          Part D task 4
copilot.py              Part D task 5 (build_brief)
sql/queries.sql         Q1-Q4
data/raw/ data/policies/        written by generate_data.py
data/clean/ data/tataplay.db    written by Part A
outputs/                        written by Parts B-D
```

**Versions used:** Python 3.12.10, pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, pydantic 2.14.4, langchain-core 1.8.4,
chromadb 1.5.9, joblib 1.6.0, requests 2.34.2, SQLite 3.49.1. Embeddings: Chroma's built-in `ONNXMiniLM_L6_V2`
(all-MiniLM-L6-v2 without PyTorch; one-time ~80 MB download to `~/.cache/chroma`). `sentence-transformers` is therefore not
installed; setting `EMBEDDINGS=sentence-transformers` switches `rag.py` to `SentenceTransformerEmbeddingFunction` if you install it.

## Reproduce

Run from the repository root (Windows PowerShell shown; on macOS/Linux use `python3 -m venv .venv` and `source .venv/bin/activate`).

1. `python -m venv .venv`
2. `.venv\Scripts\activate`  (macOS/Linux: `source .venv/bin/activate`)
3. `pip install -r requirements.txt`
4. `python generate_data.py`  → last line `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`
5. `python part_a_data.py`
6. `python part_b_churn.py`
7. `python part_c_segments.py`
8. `python part_d1_client_demo.py`
9. `python part_d2_classify.py`
10. `python part_d3_extract.py`
11. `python part_d4_rag.py`  (first run downloads the embedding model once; needs internet one time)
12. `python copilot.py`

Each script prints every number reported below. The order matters: every Part reads the files the previous Part wrote.

---

## Part A

### A1 Set-up
Virtual environment `.venv`, libraries pinned in `requirements.txt` (`pip freeze`), `.gitignore` lists `.env`, `.venv/` and
`__pycache__/`. `generate_data.py` printed exactly `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`.
Both supplied files are byte-for-byte copies of the brief.

### A2 Audit of the raw tables

**subscribers.csv** — shape (2,415, 17)

| column | dtype | missing | missing % |
|---|---|---|---|
| subscriber_id | str | 0 | 0.00 |
| city | str | 0 | 0.00 |
| plan_id | str | 0 | 0.00 |
| tenure_months | int64 | 0 | 0.00 |
| age | float64 | 99 | 4.10 |
| payment_mode | str | 116 | 4.80 |
| auto_renew | str | 0 | 0.00 |
| add_on_count | int64 | 0 | 0.00 |
| monthly_recharge_inr | int64 | 0 | 0.00 |
| hours_watched_per_week | float64 | 0 | 0.00 |
| hd_hours_per_week | float64 | 0 | 0.00 |
| sports_hours_per_week | float64 | 0 | 0.00 |
| channels_watched | int64 | 0 | 0.00 |
| support_calls_90d | int64 | 0 | 0.00 |
| closure_request_logged | str | 0 | 0.00 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.00 |

**recharges.csv** — shape (13,055, 6); all six columns (`recharge_id, subscriber_id, recharge_date, amount_inr, status, channel`)
are read as text (str) because `amount_inr` contains text such as `INR 498`; 0 missing values in every column (0.00 %).

| figure | value |
|---|---|
| subscribers rows | 2,415 |
| exact duplicate subscriber rows | 15 |
| distinct subscriber_id | 2,400 |
| blank age | 99 |
| age values outside 10–100 | 6 |
| blank payment_mode | 116 |
| distinct raw city spellings | 22 |
| distinct raw auto_renew spellings | 6 (`N, No, Y, Yes, no, yes`) |
| blank next_cycle_recharge_inr | 516 |
| recharges rows | 13,055 |
| exact duplicate recharge rows | 60 |
| distinct recharge_id | 12,995 |
| amount_inr values that are not plain numbers | 366 |
| distinct raw status spellings | 6 (`FAILED, SUCCESS, Success, failed, pending, success`) |
| recharge rows whose subscriber_id is not in subscribers.csv | 10 |

### A3 Cleaning rules — subscribers

| rule | effect |
|---|---|
| drop exact duplicate rows | 15 rows removed → 2,400 rows |
| city: trim, ignore case, map Bangalore→Bengaluru, Bombay→Mumbai, Madras→Chennai, Calcutta→Kolkata, New Delhi→Delhi, Hyd→Hyderabad | 892 values changed; 7 cities remain |
| auto_renew: Y / yes → Yes, N / no → No | 695 values changed |
| age outside 10–100 → missing | 6 values |
| type numeric columns; blanks stay missing | no value filled |

Result: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156; auto_renew No 1,355 / Yes 1,045;
104 missing age (blank or impossible, after de-duplication) and 114 missing payment_mode remain; **514 churned (21.42 %)**.

### A4 Cleaning rules — recharges

| rule | effect |
|---|---|
| drop exact duplicate rows | 60 rows removed → 12,995 |
| drop rows whose subscriber does not exist | 10 rows removed → 12,985 |
| lower-case status | 5,099 values changed → success / failed / pending |
| amount_inr to number; text amounts rebuilt as the subscriber's monthly_recharge_inr | 364 values rebuilt (366 in raw, 2 of them were in duplicate rows) |
| parse recharge_date as a date | 12,985 dates, 2025-10-01 … 2026-03-28 |

Result: status success 11,442, failed 1,422, pending 121; total successful recharge amount **INR 6,457,573**.
`data/clean/plans.csv` is an unchanged copy of the raw plans.

**No missing value was filled in Part A** (age, payment_mode, next_cycle_recharge_inr and, later, recency_days stay missing).
Imputation is a learned step: if the median or mode were computed here on all 2,400 rows, test-set subscribers would influence
the values used to train the model. It therefore lives inside the Part B pipeline and is fitted on the training rows only.

### A5 SQLite and SQL

`data/tataplay.db` holds `subscribers` (2,400), `recharges` (12,985) and `plans` (6), written with `DataFrame.to_sql`.
The four queries live in `sql/queries.sql`; `part_a_data.py` splits the file on `-- name:` markers and runs them. Only successful recharges are used.

**Q1 — revenue by plan**

| plan_name | revenue INR | avg recharge INR | subscribers |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

pandas check (merge + groupby) for Premium: revenue 1,471,199, mean 860.35, 339 distinct subscribers — identical.

**Q2 — never successfully recharged:** 76 subscribers, of whom 68 have tenure_months = 0 (7 have 1 month, 1 has 2 months).
An INNER JOIN only returns subscribers that have at least one matching successful recharge row, so these 76 simply vanish from
the result without any error. The LEFT JOIN keeps every subscriber and fills the recharge columns with NULL, which is exactly the
marker (`recharge_id IS NULL`) that identifies them.

**Q3 — ranking within a city**

| city | subscribers with RANK() = 1 | ROW_NUMBER() = 1 |
|---|---|---|
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

Kolkata, first four rows:

| subscriber_id | total INR | RANK | DENSE_RANK | ROW_NUMBER |
|---|---|---|---|---|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For "the top spender(s) per city" use `RANK() = 1` (or DENSE_RANK, identical at position 1): it returns every subscriber tied for
the highest total, whereas `ROW_NUMBER() = 1` arbitrarily keeps one of the tied subscribers (here by subscriber_id) and silently
drops the others; for "top N" lists DENSE_RANK would also over-include, since it does not skip positions after ties.

**Q4 — running total for TP00010**

| recharge_id | date | amount | running total |
|---|---|---|---|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

5 rows; the running total ends at **2,490**.

---

## Part B

### B1 Framing

| question | answer |
|---|---|
| What decision does the prediction drive? | Whether to put a subscriber on the April retention call list (offer a retention deal) before the next cycle |
| Who acts, and what do they do differently? | The retention desk calls flagged subscribers with an offer from the retention policy; unflagged subscribers get no call |
| Target column | `churned` (1 = cancelled in April 2026) |
| Number, category or absent? | A category (binary classification) |
| Cost of a wrong prediction | False negative (missed churner): INR 1,200 lost revenue. False positive (offer to someone who would stay): INR 300 |

Class balance: **514 of 2,400 churn (21.42 %)**.

### B2 Modelling table, split and leakage

Features (from `features.py`, shared with the copilot): three recharge features as of 2026-03-31 — `n_success_6m`,
`n_failed_6m` (0 if no rows) and `recency_days` (missing when there is no successful recharge: **76 subscribers**) — plus the
twelve numeric and four categorical features listed in the brief.

| set | rows | churners | purpose |
|---|---|---|---|
| train | 1,440 | 308 | fit preprocessing and models; 5-fold CV for tuning |
| validation | 480 | 103 | compare models, choose depth, choose the cost threshold, select the final model |
| test | 480 | 103 | one final, unbiased estimate, used once after everything is frozen |

**Leakage.** `closure_request_logged` (logged while the subscriber is already leaving, i.e. in the label window) and
`next_cycle_recharge_inr` (known only after the next cycle, blank exactly for churners) do not exist on 2026-03-31.

| RandomForest (100 trees, rs=42), validation | accuracy | churn F1 |
|---|---|---|
| with the two leaky columns | 0.983 | 0.961 |
| without them | 0.823 | 0.514 |

The leaky model is reading the answer, not predicting it: a closure request is logged by people who are already leaving, and a
missing next-cycle amount literally means "did not recharge". On 31 March neither value exists, so in production the model would
receive no such signal and its real performance would collapse to (at best) the honest 0.51 F1 — it cannot be shipped.
Both columns are excluded from every model below.

### B3 Preprocessing without leakage

One `ColumnTransformer`: numeric → `SimpleImputer(median)` → `StandardScaler`; categorical → `SimpleImputer(most_frequent)` →
`OneHotEncoder(handle_unknown="ignore")`, fitted on the 1,440 training rows only and wrapped in every model `Pipeline`.

| figure | value |
|---|---|
| output columns | 31 (12 numeric + 19 one-hot) |
| learned median age | 38.0 |
| scaler mean of tenure_months (train) | 22.65 |
| full-data mean of tenure_months | 22.46 |
| missing values after transform (train / val / test) | 0 / 0 / 0 (asserted in code) |

The two means differ because the scaler only saw the 1,440 training rows, a random sample whose mean differs slightly from all
2,400 — which is exactly the point: the validation and test rows had no influence on it.

### B4 Baseline, simple models, overfitting (validation set)

| model | accuracy | precision | recall | churn F1 |
|---|---|---|---|---|
| majority class ("stays") | 0.785 | 0 | 0 | 0.000 |
| LogisticRegression(max_iter=1000) | 0.833 | 0.646 | 0.495 | 0.560 |

| model | train accuracy | validation F1 |
|---|---|---|
| DecisionTree (unrestricted) | 1.000 | 0.459 |
| RandomForest (100 trees) | 1.000 | 0.514 |

Decision-tree depth sweep:

| max_depth | train accuracy | validation F1 |
|---|---|---|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| **6** | 0.883 | **0.545** |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

Training accuracy keeps rising while validation F1 peaks at depth 6 and then falls: beyond that point the extra splits memorise
noise in the 1,440 training rows rather than patterns that generalise. A greedy tree always takes the split that best purifies the
current node and never looks back, so with no depth limit it keeps splitting until every leaf is pure — fitting individual
subscribers, which is why unrestricted trees reach 1.000 training accuracy.

### B5 Tuning with cross-validation

`StratifiedKFold(5, shuffle=True, random_state=42)`, `GridSearchCV(scoring="f1")`, training rows only.

| model | grid | combinations | fits | best parameters | mean CV F1 | std |
|---|---|---|---|---|---|---|
| LogisticRegression | C ∈ {0.01, 0.1, 1, 10, 100} | 5 | 25 | C = 100 | 0.507 | 0.035 |
| RandomForest | n_estimators {50,100,150} × max_depth {3,4,5,6,8} × max_features {3,4,5} | 45 | 225 | max_depth 8, max_features 5, n_estimators 100 | 0.439 | 0.061 |

LR CV F1 by C: 0.01 → 0.415, 0.1 → 0.500, 1 → 0.503, 10 → 0.505, 100 → 0.507 (every C ≥ 0.1 is within 0.01 of the best).
Logistic regression is the more consistent model (std 0.035 vs 0.061): its F1 changes less from one fold to the next, so its
score on new subscribers is more predictable — a model whose quality swings with the sample is a riskier thing to hand to the desk.

### B6 Cost-based threshold, then one test evaluation

Cost = 1,200 × missed churners + 300 × needless offers; thresholds 0.10 … 0.90 step 0.05, chosen on the **validation** set.

| threshold | RF val cost | LR val cost |
|---|---|---|
| 0.10 | 76,800 | 65,400 |
| 0.15 | 63,600 | 61,200 |
| 0.20 | 55,800 | **56,400** |
| 0.25 | 54,300 | 60,600 |
| 0.30 | **53,100** | 61,500 |
| 0.35 | 58,800 | 62,400 |
| 0.40 | 58,200 | 63,900 |
| 0.45 | 66,000 | 66,600 |
| 0.50 | 75,600 | 72,300 |
| 0.60 | 100,500 | 79,500 |
| 0.70 | 109,200 | 85,800 |
| 0.80 | 122,400 | 91,800 |
| 0.90 | 123,600 | 109,200 |

Chosen: random forest 0.30 (validation cost INR 53,100), logistic regression 0.20 (INR 56,400).

**Test set, used once:**

| model (threshold) | TN | FP | FN | TP | precision | recall | F1 | cost INR | % of no-action |
|---|---|---|---|---|---|---|---|---|---|
| **Random forest (0.30)** — selected | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 | 44.4 % |
| Logistic regression (0.20) | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 | 41.3 % |
| No action | – | – | – | – | – | – | – | 123,600 | 100 % |
| Offer everybody | – | – | – | – | – | – | – | 113,100 | 91.5 % |

**Selection.** The random forest is selected because it had the lower cost on the validation set (INR 53,100 vs 56,400); the
selection was fixed before the test set was scored, and the fact that logistic regression happened to be slightly cheaper on the
test set (51,000 vs 54,900) is not used, because choosing on test results would make the test estimate optimistic. The two models
are close — the validation curves are nearly flat around their optima — so the difference is within sampling noise. Logistic
regression is easier to explain to the retention desk (each coefficient says "one more support call raises the odds of leaving by
X"), and it was more stable across folds; the forest captures interactions (for example many calls *and* no auto-renew) that the
linear model cannot. Weighing a measurable cost advantage on held-out validation data against a softer explainability benefit, we
ship the forest and use its feature importances plus the LR signs below to explain it.
Bars for the selected model: cost 54,900 ≤ 74,160 ✔, recall 0.718 ≥ 0.55 ✔, F1 0.607 ≥ 0.50 ✔.

### B7 Explanation, persistence, scores

Random-forest top 5 feature importances (names from `get_feature_names_out()`):

| feature | importance | business reading |
|---|---|---|
| num__support_calls_90d | 0.196 | frustrated subscribers who keep calling are the most likely to leave |
| num__recency_days | 0.091 | the longer since the last successful recharge, the closer to lapsing |
| num__tenure_months | 0.082 | new subscribers have not formed the habit yet |
| num__n_success_6m | 0.079 | a steady record of successful recharges signals loyalty |
| num__hd_hours_per_week | 0.067 | heavy (HD) viewers get more value and stay |

Logistic-regression coefficients (C = 100, standardised numerics):

| feature | coefficient | reading |
|---|---|---|
| support_calls_90d | +1.075 | more calls → higher churn odds (strongest numeric effect) |
| tenure_months | −0.511 | longer tenure → lower churn odds |
| recency_days | +0.273 | stale last recharge → higher odds |
| n_failed_6m | +0.211 | failed recharges push subscribers out |
| monthly_recharge_inr | −0.223 | higher-spend subscribers are slightly stickier |
| auto_renew = Yes | −1.324 | auto-renew is the biggest protective factor |

Persistence: the selected pipeline is saved with `joblib.dump` to `outputs/churn_model.joblib` (threshold 0.30 in
`outputs/churn_threshold.json`), reloaded with `joblib.load`, and reproduces the 480 test probabilities and predictions exactly
(`np.array_equal` → True, asserted). `outputs/test_scores.csv` has 480 rows: `subscriber_id, churn_probability, churned`.

**No imputer, scaler, encoder, grid search or threshold search saw a test row.** Order of use:

1. split 2,400 → 1,920 + **test 480** (set aside) → 1,920 split into **train 1,440** + **validation 480**;
2. train: fit preprocessing and every model; GridSearchCV's 5 folds are carved from train only;
3. validation: leakage experiment, model comparison, depth sweep, cost-threshold search, model selection;
4. test: scored once with the frozen tuned models and frozen thresholds; nothing was changed afterwards.

---

## Part C

### C1 K-means (standardised tenure_months, hours_watched_per_week, monthly_recharge_inr; n_init=10, random_state=42)

| K | inertia | silhouette | inertia drop vs K−1 |
|---|---|---|---|
| 2 | 3728.2 | 0.420 | – |
| 3 | 2813.0 | 0.346 | 24.5 % |
| 4 | 2193.9 | 0.340 | 22.0 % |
| 5 | 1781.1 | 0.343 | 18.8 % |
| 6 | 1502.5 | 0.344 | 15.6 % |
| 7 | 1292.8 | 0.364 | 14.0 % |
| 8 | 1191.4 | 0.336 | 7.8 % |

The curve has no sharp elbow; the big gains stop around K = 4 (each further cluster buys a smaller drop), and silhouettes of K = 3,
4 and 5 are practically equal (0.340–0.346). **K = 4 is chosen** because it gives four clearly different, actionable groups
(budget, family core, premium, new joiners) whereas K = 3 merges the budget and family groups and K = 5 splits the new joiners
into two hard-to-tell-apart pieces.
Inertia always falls as K grows — more centroids can only bring every point closer to its nearest one (at K = n it is zero) — so a
lower inertia at K = 8 says nothing about usefulness. K = 2 has the best silhouette because the data has one dominant split (new,
short-tenure subscribers versus everyone else) that is very well separated, but two segments are too coarse to act on. Neither
statistic alone picks K; the elbow, silhouette and business interpretability have to be read together.

### C2 Profiles (K = 4; cluster numbers are only labels with no order)

| segment_id | name | size | mean tenure | mean hours/week | mean monthly INR | churn rate | recommended action |
|---|---|---|---|---|---|---|---|
| 0 | Budget Light Viewers | 593 | 23.6 | 7.1 | 301 | 22.4 % | value packs, nudge UPI auto-renew, no discounting |
| 1 | Loyal Family Core | 543 | 34.2 | 22.2 | 560 | 13.4 % | upsell HD / regional add-on packs at cycle start |
| 2 | **Premium** Binge Watchers | 480 | 34.2 | 33.6 | 942 | 10.6 % | protect: priority technician SLA, early access to new HD/sports content |
| 3 | **At-Risk** New Joiners | 784 | 6.3 | 14.9 | 514 | 32.8 % | onboarding call, auto-renew set-up in month 1, free add-on trial |

Premium = highest mean monthly recharge (segment 2); At-Risk = highest churn rate (segment 3). The churn label was used only to
describe segments, never to build them.

**New subscriber by hand** (tenure 4, 15 h/week, INR 520): scaled with the fitted scaler's mean and scale → (−1.206, −0.323, −0.143).
Euclidean distances: At-Risk New Joiners **0.153**, Budget Light Viewers 1.708, Loyal Family Core 2.094, Premium Binge Watchers 3.117.
Nearest = segment 3 (At-Risk); `kmeans.predict` also returns 3 ✔. `outputs/segments.csv` has 2,400 rows
(`subscriber_id, segment_id, segment_name`).

### C3 Collinearity and the spend model

Correlation matrix:

| | hours | hd | sports | channels |
|---|---|---|---|---|
| hours_watched_per_week | 1.000 | 0.979 | 0.947 | 0.938 |
| hd_hours_per_week | 0.979 | 1.000 | 0.927 | 0.921 |
| sports_hours_per_week | 0.947 | 0.927 | 1.000 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1.000 |

Pairs with |r| > 0.9: hours–HD 0.979, hours–sports 0.947, hours–channels 0.938, HD–sports 0.927, HD–channels 0.921
(sports–channels 0.891 is below the line).

Spend model on the 1,886 non-churners, `train_test_split(test_size=0.2, random_state=42)` → 1,508 train / 378 test rows.

| model | best alpha | CV R² | test R² | test MAE | test RMSE |
|---|---|---|---|---|---|
| LinearRegression | – | 0.9941 | 0.993 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.993 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.9941 | 0.993 | 20.11 | 24.65 |

Coefficients (standardised features):

| feature | Linear | Ridge | Lasso |
|---|---|---|---|
| monthly_recharge_inr | 269.902 | 269.898 | 269.600 |
| tenure_months | 0.008 | 0.008 | **0** |
| hours_watched_per_week | −5.194 | −5.182 | **0** |
| hd_hours_per_week | 33.833 | 33.826 | 30.980 |
| sports_hours_per_week | 25.160 | 25.158 | 23.867 |
| channels_watched | 0.981 | 0.981 | **0** |
| support_calls_90d | −1.026 | −1.026 | −0.931 |

Lasso sets **tenure_months, hours_watched_per_week and channels_watched** exactly to zero. Total hours carries almost no
information that HD and sports hours do not already carry (r = 0.95–0.98), so the L1 penalty finds it cheaper to drop it and
let HD and sports absorb its effect; tenure and channels add nothing to the spend target at all. With correlated features Lasso
keeps the one that explains the target most directly (here the generator really uses HD and sports hours) and zeroes the redundant ones.

**Stability** (five 80 % subsamples of the training rows, coefficient of hours_watched_per_week on standardised data):

| model | five coefficients | std (ddof=0) | std (ddof=1) |
|---|---|---|---|
| LinearRegression | −5.73, −1.71, −4.84, −7.74, −4.73 | **1.95** | 2.17 |
| Ridge(alpha=30) | 13.26, 15.55, 13.58, 13.02, 13.79 | **0.90** | 1.00 |

(Population std, `np.std` with ddof=0, is the reported figure.) Ordinary least squares spreads the shared signal among the
correlated viewing columns almost arbitrarily, so a single coefficient can swing with the sample (and even has the "wrong" sign);
Ridge shrinks the correlated coefficients towards each other and is twice as stable. With collinear features the *prediction* is
trustworthy (R² 0.993) but an individual coefficient is not — do not read "hours watched lowers spend" from the linear model.

### C4 Revenue at risk

For the 480 Part B test subscribers: `revenue_at_risk_inr = churn_probability × Ridge-predicted next recharge`.
Top 15 (`outputs/retention_priority.csv`):

| subscriber_id | churn prob. | predicted next INR | revenue at risk INR | segment | churned |
|---|---|---|---|---|---|
| TP00798 | 0.818 | 973.55 | 795.99 | Premium Binge Watchers | 1 |
| TP02346 | 0.727 | 1,012.06 | 735.79 | Premium Binge Watchers | 1 |
| TP02228 | 0.583 | 1,194.10 | 695.89 | Premium Binge Watchers | 1 |
| TP00923 | 0.532 | 1,298.76 | 690.81 | Premium Binge Watchers | 1 |
| TP00986 | 0.705 | 908.66 | 640.20 | At-Risk New Joiners | 1 |
| TP00453 | 0.576 | 1,037.07 | 597.15 | At-Risk New Joiners | 1 |
| TP00061 | 0.689 | 866.39 | 596.67 | At-Risk New Joiners | 1 |
| TP01620 | 0.653 | 893.39 | 583.63 | At-Risk New Joiners | 1 |
| TP00188 | 0.657 | 784.09 | 515.33 | Loyal Family Core | 1 |
| TP02317 | 0.443 | 1,116.04 | 494.27 | Premium Binge Watchers | 1 |
| TP01548 | 0.366 | 1,320.75 | 483.72 | Premium Binge Watchers | 0 |
| TP01015 | 0.402 | 1,195.13 | 480.61 | Premium Binge Watchers | 0 |
| TP00834 | 0.651 | 726.82 | 473.37 | At-Risk New Joiners | 1 |
| TP00447 | 0.443 | 1,059.25 | 469.76 | At-Risk New Joiners | 0 |
| TP02113 | 0.745 | 621.59 | 463.34 | Loyal Family Core | 1 |

Sum of revenue at risk for the 15: **INR 8,716.53**; **12 of the 15 actually churned** (base rate 21 %). Total revenue at risk over
all 480 test subscribers: INR 63,005.15.
This list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a
forward-looking evaluation.

---

## Part D

### D1 Reliable client (`llm_client.py`)

`call_llm(messages, temperature=0.0, max_tokens=300)` builds `Authorization: Bearer …` and `Content-Type` headers and the
payload (`model "openai/gpt-4o-mini"`, messages, temperature, max_tokens), posts to `mock_llm.post(mock_llm.URL, …)`, returns the
text only on 200, retries **only on 429** (at most 3 retries, sleeping `0.05 × 2**n` s before retry n = 0, 1, 2), raises
`LLMError` immediately for 400 / 401 / 404, and logs a warning (and counts it) when `finish_reason == "length"`. Every function
has a docstring.

**Live switch:** set `LLM_MODE=live` and `LLM_API_KEY` (or `OPENROUTER_API_KEY`), optionally `LLM_URL` / `LLM_MODEL`, in the
environment or in a git-ignored `.env` file (template: `.env.example`). The same `call_llm` then uses `requests.post` against
the real URL. No key exists in the code; no live call is made by any script.

| demonstration (mock_llm.reset() before each) | result |
|---|---|
| (a) no Authorization header | 401 "Missing or invalid Authorization header"; `call_llm` raises after 1 post (no retry) |
| (a) wrong URL | 404 "Not Found"; `call_llm` raises after 1 post (no retry) |
| (b) max_tokens = 3 | text `'I am'`, finish_reason **"length"** (warning logged) |
| (c) "What is my name?" alone | "I do not know your name." |
| (c) with "My name is Asha." + assistant reply in the same list | "Your name is Asha." — the model only knows what is in `messages` |
| (d) 30 calls in a loop | 30 successes, **3 rate-limited responses recovered**, **33 posts** in total |

### D2 Prompt design and few-shot classification

Chain: `ChatPromptTemplate.from_messages([system, ("human", "{ticket}")]) | llm_from_prompt | StrOutputParser()`, where
`llm_from_prompt` converts `.to_messages()` (types system / human / ai) to role/content dicts and calls `call_llm`.
146 readable tickets (4 `...` tickets dropped).

| prompt | valid labels | correct | accuracy | rate limits recovered |
|---|---|---|---|---|
| weak (`TICKET CLASSIFIER. Classify the ticket.`) | 0 / 146 | – | – | 18 |
| strong zero-shot (role, task, 4 labels, "respond with only the label", no new labels) | 146 / 146 | 123 | 84.25 % | 18 |
| few-shot (strong + 13 `Ticket: …` / `Label: …` examples) | 146 / 146 | 142 | **97.26 %** | 18 |

The weak prompt returns sentences such as "This looks like a cancellation ticket because the customer mentions cancel." — never
a bare label. Output in `outputs/ticket_classification.csv` (`ticket_id, true_category, zero_shot, few_shot`).

Tickets few-shot still gets wrong:

| ticket | true | predicted | text |
|---|---|---|---|
| T0041 | plan_change | billing | My last recharge went through fine, now I want to move to the Premium plan. |
| T0094 | cancellation | signal | I want to cancel my subscription because the picture keeps freezing. |
| T0110 | signal | cancellation | I do not want to cancel, but there is no signal since last night. |
| T0136 | signal | cancellation | I do not want to cancel, but there is no signal since last night. Please help. |

All four **mention two intents**: the real request plus a second topic in passing (or a negated one, "I do not want to cancel").
Fix: add few-shot examples of exactly this mixed pattern with the correct label, and state in the system prompt that the label is
the customer's main request — what they ask us to do — ignoring topics that are mentioned as a cause, as background or negated.
Chain-of-thought (asking the model to reason before answering) is worth its extra tokens when the decision needs several steps —
weighing two intents, applying a policy with conditions, arithmetic. Here a single short label over four well-separated classes is
already 97 % correct with few-shot, so reasoning text would multiply output tokens (and need a parser to strip it) for little gain.

### D3 Validated extraction with retry and graceful failure

`TicketRecord`: `subscriber_id: Optional[str]`, `category: Literal[billing, signal, plan_change, cancellation, other]`,
`urgency: int = Field(ge=1, le=5)`, `wants_refund: bool`.

| hand-made input | Pydantic result |
|---|---|
| urgency = "3" | accepted, converted to int 3 |
| urgency = 9 | ValidationError — field `urgency`, type `less_than_equal` |
| category = "refund" | ValidationError — field `category`, type `literal_error` |

Chain: system message `TICKET EXTRACTOR …` + `parser.get_format_instructions()` inserted with `.partial()`, human message = the bare
ticket text, then `call_llm`, then `PydanticOutputParser`. On `OutputParserException` the bad reply is appended as an assistant
message plus a user message `VALIDATION ERROR: <error>`, up to 2 retries; after that the ticket is recorded as `manual_review`
and the run continues. All 150 tickets in file order after `mock_llm.reset()`.

| outcome | count |
|---|---|
| valid on first attempt | 118 |
| valid after one retry | 28 |
| manual_review (T0018, T0059, T0104, T0141 — the four `...` tickets) | 4 |

| first-attempt failure kind | count |
|---|---|
| not valid JSON — chatty prose ("Sure! Here is the extracted record: {'…'}") | 12 |
| not valid JSON — unreadable ticket ("I am unable to extract anything…") | 4 |
| valid JSON breaking the schema — urgency 7 | 6 |
| valid JSON breaking the schema — category "Billing Issue" | 10 |
| **total** | **32** |

Rate-limited responses recovered: 23. Among the 146 valid records: **31 wants_refund = true**, **75 null subscriber_id**.
`outputs/ticket_extractions.jsonl` has one line per ticket (`ticket_id, status, attempts, record|null`).
In production, `manual_review` tickets go to a human triage queue with the raw text and the last error attached (and a reply
asking the customer for details when the text is unreadable); they are counted on a dashboard, never silently dropped or guessed.

### D4 Retrieval-augmented policy assistant

**(a) Chunking** `chunk_text(size=400, overlap=60)`: 13 chunks — cancellation 2, plan change 3, recharge and refund 3,
retention offers 3, technical support 2.

**(b) Store:** `chromadb.Client()` in memory, collection with `configuration={"hnsw": {"space": "cosine"}}`, embedding function
**`ONNXMiniLM_L6_V2`** (Chroma's built-in all-MiniLM-L6-v2; chosen to avoid a PyTorch install), ids `<file>::<n>`, metadata
`{source, chunk}`. `retrieve(query, k=3)` returns source, similarity (= 1 − cosine distance) and text.

**(c) Retrieval evaluation**

| question | expected file | top-1 file | top-1 sim | hit@3 | keyword baseline |
|---|---|---|---|---|---|
| top-up money deducted… get it back? | recharge_and_refund | recharge_and_refund | 0.637 | ✔ | cancellation ✘ |
| paid cash at a shop… | recharge_and_refund | recharge_and_refund | 0.575 | ✔ | ✔ |
| topped up the wrong customer ID… | recharge_and_refund | recharge_and_refund | 0.439 | ✔ | ✔ |
| automatic payment does not go through? | recharge_and_refund | recharge_and_refund | 0.453 | ✔ | cancellation ✘ |
| switch to a cheaper pack right away? | plan_change | plan_change | 0.492 | ✔ | retention_offers ✘ |
| how many extra channel packs… | plan_change | plan_change | 0.407 | ✔ | ✔ |
| cost of an HD capable box on Standard? | plan_change | plan_change | 0.617 | ✔ | ✔ |
| discount for long-term subscriber likely to leave? | retention_offers | retention_offers | 0.612 | ✔ | ✔ |
| two offers back to back? | retention_offers | retention_offers | 0.482 | ✔ | ✔ |
| picture breaking up and freezing… first? | technical_support | technical_support | 0.334 | ✔ | ✔ |
| engineer visit for Premium customer? | technical_support | technical_support | 0.540 | ✔ | ✔ |
| fee for not returning the set top box? | cancellation | cancellation | 0.576 | ✔ | ✔ |
| Who won the cricket world cup final? | – | recharge_and_refund | 0.069 | – | – |
| recipe for paneer butter masala | – | plan_change | −0.047 | – | – |
| student discount? | – | retention_offers | 0.295 | – | – |
| international roaming on the mobile app? | – | plan_change | 0.304 | – | – |

| metric | value |
|---|---|
| top-3 file hit (12 answerable) | **12 / 12** |
| top-1 file correct | **12 / 12** |
| answerable top-1 similarity | 0.334 – 0.637 (mean 0.514) |
| unanswerable top-1 similarity | 0.069, −0.047, 0.295, 0.304 |
| keyword baseline top-1 correct | **9 / 12** |

The questions are deliberately paraphrased ("top-up", "money deducted", "cheaper pack", "automatic payment") while the policies say
"recharge", "debited", "downgrade", "auto-renew"; embeddings place synonyms near each other, so meaning-based search finds the
right file, while word overlap is pulled towards whichever file happens to share generic words. The closest unanswerable
question is "Is international roaming available on the mobile app?" (0.304), followed by "student discount" (0.295): both are
phrased like genuine subscriber service questions and share vocabulary ("app", "discount", "offer") with real policies, so they
land just under the answerable range.

**(d) Threshold and grounded answers.** Lowest answerable 0.334, highest unanswerable 0.304 → threshold = midpoint **0.319**.
The margin is thin: the window between the two ranges is only 0.030 wide (±0.015 either side), so a different embedding build could
flip a borderline question (the freezing-picture question at 0.334, roaming at 0.304); none flipped in this run.
`answer()` returns exactly "I don't have enough information to answer that." without calling the model when the best similarity
is below 0.319; otherwise it sends the grounded `POLICY ASSISTANT` system message ("answer using only the context below … say you do
not have enough information otherwise") and `CONTEXT:` / `[file]` chunks / `QUESTION:`.

| run | result |
|---|---|
| grounded, answerable | **12 / 12** answers contain the expected fact |
| grounded, unanswerable | **4 / 4** get the exact fallback sentence |
| ungrounded (`POLICY ASSISTANT. Answer the question.`, no threshold) | all 16 get the same invented answer: "As of my last update, this is usually processed within 3 working days and the fee is typically INR 500." |

(One grounded answer — cash refunds — repeats a fragment because the sentence was cut across two overlapping chunks; the fact
"10 working days" is present.) All results: `outputs/rag_eval.csv`.

**(e) Chunk size**

| chunking | chunks | fact in top-3 chunks | grounded answers with the fact |
|---|---|---|---|
| 400 / 60 | 13 | 12 / 12 | 12 / 12 |
| 200 / 30 | 25 | 11 / 12 | 8 / 12 |

(Same result, 8 / 12, whether or not the 0.319 rejection threshold is applied.) A 200-character window is shorter than many
policy sentences, so a sentence and the condition that makes it the answer get split across chunks — the auto-renew "retried
twice" fact did not appear whole in any top-3 chunk. Even when the fact is retrieved, the answerer sees fragments without their
sentence context and picks the wrong half-sentence (cash refunds, downgrade timing, loyalty discount).

### D5 The Retention Copilot (`copilot.py`)

`build_brief(subscriber_id)`: (i) reads `tenure_months` and the failed-recharge count from `data/tataplay.db` with SQL (NULL sum → 0)
and builds the full feature row with `features.load_from_db` → `build_table` (the same code Part B trains with; `None` → NaN);
(ii) takes `churn_probability` from `retention_priority.csv`, re-scores with `outputs/churn_model.joblib` and **asserts agreement to
4 decimals** (all 15 pass), then derives risk_band (High ≥ 0.40, Medium ≥ 0.20, else Low); (iii) reads the segment from
`segments.csv`; (iv) retrieves 3 policy chunks for `retention offer for a {band} risk subscriber with {tenure} months tenure and
{n} failed recharges`; (v) calls the model with a `RETENTION BRIEF` system message (one JSON object only, only the policy context)
and the `FACTS:` / `POLICY CONTEXT:` user message with integer facts; (vi) parses with `PydanticOutputParser(RetentionBrief)` and
checks that subscriber_id and risk_band equal what was sent and that policy_source is a real policy file, with the same
VALIDATION ERROR retry loop as D3.

| result | value |
|---|---|
| valid and consistent briefs | **15 / 15** (all on the first attempt) |
| per risk band | High 14, Medium 1 |
| policy_source | retention_offers_policy.txt for all 15 |
| follow the rule | 15 / 15 |

| recommended action | count |
|---|---|
| Offer an auto-renew setup call and a 7 day grace extension. | 4 |
| Offer a loyalty discount of 15 percent on the next three recharges. | 4 |
| Offer a free add-on pack for 2 months. | 6 |
| No retention offer applies; keep monitoring the account. | 1 |

TP01015 has probability 0.4021, just above the 0.40 cut-off, so on this build it is High (14 / 1 rather than the reference 13 / 2);
being High with 16 months tenure and 2 failures, it receives the 15 percent discount — consistent with its own probability and the rule.

Rule verified from `retention_offers_policy.txt`, with every brief:

| subscriber | prob. | band | tenure | failed 6m | rule outcome | brief |
|---|---|---|---|---|---|---|
| TP00798 | 0.818 | High | 13 | 3 | ≥ 3 failed → setup call + grace | ✔ |
| TP02346 | 0.727 | High | 52 | 4 | ≥ 3 failed → setup call + grace | ✔ |
| TP00188 | 0.657 | High | 38 | 3 | ≥ 3 failed → setup call + grace | ✔ |
| TP02113 | 0.745 | High | 50 | 3 | ≥ 3 failed → setup call + grace | ✔ |
| TP02228 | 0.583 | High | 22 | 1 | tenure ≥ 12 → 15 % discount | ✔ |
| TP00923 | 0.532 | High | 46 | 1 | tenure ≥ 12 → 15 % discount | ✔ |
| TP02317 | 0.443 | High | 34 | 2 | tenure ≥ 12 → 15 % discount | ✔ |
| TP01015 | 0.402 | High | 16 | 2 | tenure ≥ 12 → 15 % discount | ✔ |
| TP00986 | 0.705 | High | 0 | 0 | tenure < 12 → free add-on 2 months | ✔ |
| TP00453 | 0.576 | High | 6 | 1 | tenure < 12 → free add-on 2 months | ✔ |
| TP00061 | 0.689 | High | 0 | 0 | tenure < 12 → free add-on 2 months | ✔ |
| TP01620 | 0.653 | High | 5 | 1 | tenure < 12 → free add-on 2 months | ✔ |
| TP00834 | 0.651 | High | 10 | 2 | tenure < 12 → free add-on 2 months | ✔ |
| TP00447 | 0.443 | High | 1 | 0 | tenure < 12 → free add-on 2 months | ✔ |
| TP01548 | 0.366 | Medium | 34 | 2 | not High → no offer | ✔ |

`outputs/retention_briefs.jsonl` holds one line per subscriber with the facts (probabilities, band, tenure, failures, segment,
retrieved sources) and the validated brief.

---

## Limitations and Next Steps

1. **Synthetic data.** Every number comes from a generator with known, fairly clean relationships (e.g. spend is almost a linear
   function of plan price and HD/sports hours, hence R² 0.993). Real exports will be noisier; all models must be re-validated on real data.
2. **One time window.** Churn is predicted for a single month (April 2026) from one six-month window. There is no out-of-time
   test; the next step is to train on earlier months and test on later ones, and to monitor drift month by month.
3. **Deterministic mock instead of a real model.** The classifier, extractor, policy assistant and brief writer were exercised
   against `mock_llm.py`, which follows simple keyword rules. A real LLM will make different (and less predictable) mistakes; the
   validation, retry and consistency checks are designed for that, but accuracy figures in Part D will change and need re-measuring.
4. **The priority list is built from test subscribers with known outcomes.** It illustrates the revenue-at-risk method; it is not
   a forward-looking evaluation. In production it would score the whole active base each cycle.
5. **Thin retrieval-threshold margin.** The rejection threshold (0.319) sits in a 0.03-wide gap between answerable and unanswerable
   questions, calibrated on only 16 questions. A larger labelled question set, or a re-ranker / answerability check, is needed.
6. **Small, close model comparison.** The forest beat logistic regression on validation cost by INR 3,300 but lost on test by
   INR 3,900 — a sign the difference is noise. Repeated cross-validated cost estimates (or a cost-sensitive loss) would make the
   choice more robust; calibration of probabilities was not checked.
7. **Costs are flat assumptions** (INR 1,200 / 300). Real offer costs differ by offer type and customer value; using the predicted
   revenue at risk from Part C directly in the threshold rule is a natural next step.
8. **Mixed-intent tickets** remain the main classification error; adding mixed examples and a "main request" instruction is the next prompt iteration.
