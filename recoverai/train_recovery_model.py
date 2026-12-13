"""
RecoverAI — Baselines + Recovery Prediction Model
==================================================

This is Day 2 of the plan: before building anything "AI", establish
baselines, then train a simple, explainable ML model and show it beats
those baselines. The goal metric is NOT classification accuracy — it's
how well each approach identifies recoverable revenue.

Problem framing
----------------
Recovery is only a meaningful question for events where the customer did
NOT already pay (payment_status != SUCCESS). Among those "abandoned"
events, some are truly recoverable (the synthetic ground truth says a
competent intervention would have worked) and some are not (permanent
failure, fraud, or genuine disinterest). We're training a model to predict
`recovered_with_optimal_intervention` (renamed `is_recoverable` here) using
ONLY pre-decision features — never the ground-truth/label columns.

Baselines (per project spec)
-----------------------------
A. NO_ACTION for everyone      -> recall 0, but zero wasted actions
B. ACT on every abandoned event -> recall 1, but tons of wasted actions
C. Simple rule-based:
     - transient failure_code -> predict recoverable
     - abandoned-at-checkout with historical_success_rate >= 0.6
       and retry_count == 0 -> predict recoverable
     - fraud-flagged -> never recoverable
     - everything else -> not recoverable

ML model
--------
Logistic Regression (primary, most explainable) with a Random Forest as a
comparison point. Deliberately NOT using XGBoost here: with a dataset this
size the accuracy delta is marginal and a coefficients-based model is much
easier to defend to a technical panel ("here is exactly why the model
thinks this is recoverable").

Evaluation
----------
Precision, recall, F1, ROC-AUC, PR-AUC, and a simple calibration check
(predicted probability vs actual recovery rate by decile), all computed on
the held-out chronological val and test splits (train period is strictly
earlier in time than val, which is strictly earlier than test).

We also report an EXPECTED-REVENUE-ORIENTED metric alongside the ML
metrics: if you "acted" only on predicted-recoverable events, what
fraction of the truly recoverable revenue would you have captured, and
how much wasted action would you have taken on non-recoverable events?
This is the number that actually matters for the pitch, not raw F1.

Outputs
-------
models/recovery_model.joblib         -- trained sklearn pipeline
models/EVALUATION.md                 -- full evaluation report (markdown)
models/predictions_test.csv          -- test-set predictions for downstream use
                                         (intervention optimizer / simulator)
"""

import os
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix,
)

DATA_DIR = "data"
MODEL_DIR = "models"
SEED = 42

NUMERIC_FEATURES = [
    "amount", "cart_size", "latency_ms", "retry_count",
    "time_since_checkout_min", "previous_orders", "customer_frequency",
    "historical_success_rate",
]
CATEGORICAL_FEATURES = [
    "payment_method", "device_type", "region", "payment_status", "failure_code",
]
BOOLEAN_FEATURES = ["discount_used", "is_fraud_flagged"]

TARGET_COL = "recovered_with_optimal_intervention"
LEAKAGE_COLS = [
    "true_recovery_probability", "recovered_with_optimal_intervention",
    "recovery_time_min", "ground_truth_outcome",
]


# ----------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------

def load_splits():
    train = pd.read_csv(f"{DATA_DIR}/transactions_train.csv")
    val = pd.read_csv(f"{DATA_DIR}/transactions_val.csv")
    test = pd.read_csv(f"{DATA_DIR}/transactions_test.csv")

    # Recovery is only a meaningful decision for events that did NOT
    # already succeed. Restrict every split to abandoned events only —
    # this is the actual population RecoverAI acts on.
    train = train[train["abandoned"]].reset_index(drop=True)
    val = val[val["abandoned"]].reset_index(drop=True)
    test = test[test["abandoned"]].reset_index(drop=True)

    # failure_code is NaN for ABANDONED_AT_CHECKOUT rows (payment never
    # attempted) -- treat as an explicit category rather than dropping.
    for df in (train, val, test):
        df["failure_code"] = df["failure_code"].fillna("NOT_ATTEMPTED")

    return train, val, test


# ----------------------------------------------------------------------
# Baselines
# ----------------------------------------------------------------------

def baseline_no_action(df: pd.DataFrame) -> np.ndarray:
    return np.zeros(len(df), dtype=bool)


def baseline_act_on_all(df: pd.DataFrame) -> np.ndarray:
    return np.ones(len(df), dtype=bool)


def baseline_simple_rule(df: pd.DataFrame) -> np.ndarray:
    transient = {"NETWORK_ERROR", "TIMEOUT", "PROVIDER_5XX", "OTP_TIMEOUT"}
    predict_recoverable = (
        df["failure_code"].isin(transient)
        | (
            (df["payment_status"] == "ABANDONED_AT_CHECKOUT")
            & (df["historical_success_rate"] >= 0.6)
            & (df["retry_count"] == 0)
        )
    )
    predict_recoverable = predict_recoverable & ~df["is_fraud_flagged"]
    return predict_recoverable.values


# ----------------------------------------------------------------------
# ML model
# ----------------------------------------------------------------------

def build_pipeline(model):
    preprocess = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("bool", "passthrough", BOOLEAN_FEATURES),
        ]
    )
    return Pipeline(steps=[("preprocess", preprocess), ("model", model)])


def train_models(train: pd.DataFrame):
    X_train = train[NUMERIC_FEATURES + CATEGORICAL_FEATURES + BOOLEAN_FEATURES]
    y_train = train[TARGET_COL].astype(int)

    logreg = build_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)
    )
    logreg.fit(X_train, y_train)

    rf = build_pipeline(
        RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=10,
            class_weight="balanced", random_state=SEED, n_jobs=-1,
        )
    )
    rf.fit(X_train, y_train)

    return {"logistic_regression": logreg, "random_forest": rf}


# ----------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------

def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray,
                          y_proba: np.ndarray = None) -> dict:
    metrics = {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "actions_taken": int(y_pred.sum()),
        "actions_taken_pct": round(float(y_pred.mean()), 4),
    }
    if y_proba is not None and len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_proba)), 4)
        metrics["pr_auc"] = round(float(average_precision_score(y_true, y_proba)), 4)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics.update({"true_positives": int(tp), "false_positives": int(fp),
                     "true_negatives": int(tn), "false_negatives": int(fn)})
    return metrics


def revenue_capture(df: pd.DataFrame, y_pred: np.ndarray) -> dict:
    """
    Business-facing metric: of the revenue that was actually recoverable
    (per ground truth), how much would acting only on predicted-positive
    events have captured -- and how much wasted action (acting on events
    that weren't actually recoverable) did it cost.
    """
    truly_recoverable = df[TARGET_COL].astype(bool).values
    amount = df["amount"].values

    total_recoverable_revenue = amount[truly_recoverable].sum()
    captured = amount[truly_recoverable & y_pred].sum()
    wasted_actions = int((y_pred & ~truly_recoverable).sum())
    total_actions = int(y_pred.sum())

    return {
        "total_recoverable_revenue": round(float(total_recoverable_revenue), 2),
        "revenue_captured": round(float(captured), 2),
        "capture_rate": round(float(captured / total_recoverable_revenue), 4)
                         if total_recoverable_revenue > 0 else 0.0,
        "total_actions_taken": total_actions,
        "wasted_actions": wasted_actions,
        "wasted_action_rate": round(float(wasted_actions / total_actions), 4)
                               if total_actions > 0 else 0.0,
    }


def calibration_by_decile(y_true: np.ndarray, y_proba: np.ndarray) -> list:
    df = pd.DataFrame({"y": y_true, "p": y_proba})
    df["decile"] = pd.qcut(df["p"], 10, duplicates="drop", labels=False)
    grouped = df.groupby("decile").agg(
        mean_predicted=("p", "mean"),
        actual_rate=("y", "mean"),
        n=("y", "size"),
    ).reset_index()
    return grouped.round(4).to_dict(orient="records")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    train, val, test = load_splits()

    print(f"train (abandoned only): {len(train)} rows")
    print(f"val   (abandoned only): {len(val)} rows")
    print(f"test  (abandoned only): {len(test)} rows")

    # ---- baselines, evaluated on val ----
    baseline_fns = {
        "no_action": baseline_no_action,
        "act_on_all": baseline_act_on_all,
        "simple_rule": baseline_simple_rule,
    }
    baseline_val_results = {}
    for name, fn in baseline_fns.items():
        y_pred = fn(val)
        y_true = val[TARGET_COL].astype(int).values
        m = evaluate_predictions(y_true, y_pred)
        m.update(revenue_capture(val, y_pred))
        baseline_val_results[name] = m

    # ---- train ML models, select best on val by PR-AUC ----
    models = train_models(train)
    X_val = val[NUMERIC_FEATURES + CATEGORICAL_FEATURES + BOOLEAN_FEATURES]
    y_val = val[TARGET_COL].astype(int).values

    ml_val_results = {}
    proba_val = {}
    for name, pipe in models.items():
        proba = pipe.predict_proba(X_val)[:, 1]
        proba_val[name] = proba
        pred = (proba >= 0.5).astype(int)
        m = evaluate_predictions(y_val, pred, proba)
        m.update(revenue_capture(val, pred.astype(bool)))
        ml_val_results[name] = m

    best_model_name = max(ml_val_results, key=lambda k: ml_val_results[k].get("pr_auc", 0))
    best_model = models[best_model_name]
    print(f"\nBest model on validation PR-AUC: {best_model_name}")

    # ---- final evaluation on held-out TEST split (never touched until now) ----
    X_test = test[NUMERIC_FEATURES + CATEGORICAL_FEATURES + BOOLEAN_FEATURES]
    y_test = test[TARGET_COL].astype(int).values

    test_results = {}
    test_proba_by_model = {}
    for name, pipe in models.items():
        proba = pipe.predict_proba(X_test)[:, 1]
        test_proba_by_model[name] = proba
        pred = (proba >= 0.5).astype(int)
        m = evaluate_predictions(y_test, pred, proba)
        m.update(revenue_capture(test, pred.astype(bool)))
        test_results[name] = m

    for name, fn in baseline_fns.items():
        y_pred = fn(test)
        m = evaluate_predictions(y_test, y_pred)
        m.update(revenue_capture(test, y_pred))
        test_results[f"baseline_{name}"] = m

    best_proba_test = test_proba_by_model[best_model_name]
    calibration = calibration_by_decile(y_test, best_proba_test)

    # ---- save best model ----
    joblib.dump(best_model, f"{MODEL_DIR}/recovery_model.joblib")
    with open(f"{MODEL_DIR}/model_choice.json", "w", encoding="utf-8") as f:
        json.dump({"best_model": best_model_name,
                    "selection_metric": "pr_auc (validation split)"}, f, indent=2)

    # ---- save test predictions for the intervention optimizer / simulator ----
    pred_out = test[["transaction_id", "customer_id", "merchant_id", "amount",
                      "payment_status", "failure_code", "retry_count",
                      TARGET_COL]].copy()
    pred_out["predicted_recovery_probability"] = best_proba_test
    pred_out.rename(columns={TARGET_COL: "ground_truth_recoverable"}, inplace=True)
    pred_out.to_csv(f"{MODEL_DIR}/predictions_test.csv", index=False)

    # ---- write evaluation report ----
    report = f"""# RecoverAI — Baseline & Model Evaluation

## Population

Evaluation is restricted to **abandoned events** (`payment_status != SUCCESS`),
since recovery is only a meaningful decision for those. Split sizes:

| Split | Rows (abandoned only) |
|---|---|
| train | {len(train)} |
| val | {len(val)} |
| test | {len(test)} |

The train/val/test split is chronological (see `data/DATASET_CARD.md`) —
the model never sees val or test period data during training, and the
best-model selection uses only the val split; test is touched exactly
once, at the end, for final reporting.

## Baselines (defined per project spec)

- **no_action** — never intervene
- **act_on_all** — intervene on every abandoned event
- **simple_rule** — hand-written rule: act if failure is transient, or if
  abandoned-at-checkout with high historical success rate and no prior
  retries; never act on fraud-flagged customers

## Model

**{best_model_name}** selected on validation PR-AUC (chosen over the
alternative candidate on the same split). Trained only on `transactions_train.csv`,
using pre-decision features only (see `LEAKAGE_COLS` in
`train_recovery_model.py` for what was explicitly excluded).

Features used: {", ".join(NUMERIC_FEATURES + CATEGORICAL_FEATURES + BOOLEAN_FEATURES)}

## Validation results (model selection)

| Approach | Precision | Recall | F1 | ROC-AUC | PR-AUC | Actions taken |
|---|---|---|---|---|---|---|
"""
    for name, m in {**baseline_val_results, **ml_val_results}.items():
        report += (f"| {name} | {m['precision']} | {m['recall']} | {m['f1']} | "
                    f"{m.get('roc_auc', '-')} | {m.get('pr_auc', '-')} | {m['actions_taken']} |\n")

    report += """
## Final held-out TEST results (touched once, at the end)

| Approach | Precision | Recall | F1 | ROC-AUC | PR-AUC | Revenue captured | Capture rate | Wasted actions |
|---|---|---|---|---|---|---|---|---|
"""
    for name, m in test_results.items():
        report += (f"| {name} | {m['precision']} | {m['recall']} | {m['f1']} | "
                    f"{m.get('roc_auc', '-')} | {m.get('pr_auc', '-')} | "
                    f"₹{m['revenue_captured']:,.0f} | {m['capture_rate']} | {m['wasted_actions']} |\n")

    report += f"""
### Reading the table

- **`no_action`** has zero wasted actions by definition, but captures ₹0 of
  recoverable revenue — the floor.
- **`act_on_all`** captures 100% of recoverable revenue but at the cost of
  acting on every non-recoverable event too (maximum wasted actions /
  customer friction / intervention cost) — the ceiling on recall, floor on
  precision.
- **`simple_rule`** is a reasonable middle ground, but only encodes the
  two relationships a human would think to hard-code.
- **`{best_model_name}`** is expected to sit above `simple_rule` on
  precision/recall jointly (higher PR-AUC), because it learns the combined,
  weighted effect of all features (retry friction, customer intent,
  transaction size, fraud flag) rather than a couple of hand-picked rules.

## Calibration (best model, test split, by predicted-probability decile)

| Decile | Mean predicted probability | Actual recovery rate | N |
|---|---|---|---|
"""
    for row in calibration:
        report += f"| {row['decile']} | {row['mean_predicted']} | {row['actual_rate']} | {row['n']} |\n"

    report += """
A well-calibrated model has `mean_predicted` roughly track `actual_rate`
within each decile. This matters for RecoverAI specifically because the
downstream **intervention optimizer** (Day 3) multiplies this probability
directly into an expected-value calculation — a miscalibrated probability
would silently bias which intervention gets chosen.

## What this model does NOT do

- It does not decide the intervention (that's the optimizer, Day 3).
- It does not authorize any action (that's the policy engine, Day 4).
- It is not used to invent or override `payment_status`, `amount`, or any
  transaction fact — it only estimates a probability from those facts.
"""

    with open(f"{MODEL_DIR}/EVALUATION.md", "w", encoding="utf-8") as f:
        f.write(report)

    print("\nWrote models/recovery_model.joblib, models/EVALUATION.md, models/predictions_test.csv")
    print(f"\nTest-set summary for best model ({best_model_name}):")
    print(json.dumps(test_results[best_model_name], indent=2))


if __name__ == "__main__":
    main()
