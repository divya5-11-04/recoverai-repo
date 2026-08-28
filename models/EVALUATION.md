# RecoverAI — Baseline & Model Evaluation

## Population

Evaluation is restricted to **abandoned events** (`payment_status != SUCCESS`),
since recovery is only a meaningful decision for those. Split sizes:

| Split | Rows (abandoned only) |
|---|---|
| train | 4133 |
| val | 938 |
| test | 865 |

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

**logistic_regression** selected on validation PR-AUC (chosen over the
alternative candidate on the same split). Trained only on `transactions_train.csv`,
using pre-decision features only (see `LEAKAGE_COLS` in
`train_recovery_model.py` for what was explicitly excluded).

Features used: amount, cart_size, latency_ms, retry_count, time_since_checkout_min, previous_orders, customer_frequency, historical_success_rate, payment_method, device_type, region, payment_status, failure_code, discount_used, is_fraud_flagged

## Validation results (model selection)

| Approach | Precision | Recall | F1 | ROC-AUC | PR-AUC | Actions taken |
|---|---|---|---|---|---|---|
| no_action | 0.0 | 0.0 | 0.0 | - | - | 0 |
| act_on_all | 0.4179 | 1.0 | 0.5895 | - | - | 938 |
| simple_rule | 0.5665 | 0.7934 | 0.661 | - | - | 549 |
| logistic_regression | 0.5468 | 0.7602 | 0.6361 | 0.7306 | 0.6586 | 545 |
| random_forest | 0.5459 | 0.8189 | 0.6551 | 0.7291 | 0.6371 | 588 |

## Final held-out TEST results (touched once, at the end)

| Approach | Precision | Recall | F1 | ROC-AUC | PR-AUC | Revenue captured | Capture rate | Wasted actions |
|---|---|---|---|---|---|---|---|---|
| logistic_regression | 0.5558 | 0.8 | 0.6559 | 0.788 | 0.6914 | ₹449,945 | 0.7713 | 211 |
| random_forest | 0.5361 | 0.8545 | 0.6589 | 0.7786 | 0.6688 | ₹480,996 | 0.8246 | 244 |
| baseline_no_action | 0.0 | 0.0 | 0.0 | - | - | ₹0 | 0.0 | 0 |
| baseline_act_on_all | 0.3815 | 1.0 | 0.5523 | - | - | ₹583,331 | 1.0 | 535 |
| baseline_simple_rule | 0.5531 | 0.7727 | 0.6448 | - | - | ₹471,341 | 0.808 | 206 |

### Reading the table

- **`no_action`** has zero wasted actions by definition, but captures ₹0 of
  recoverable revenue — the floor.
- **`act_on_all`** captures 100% of recoverable revenue but at the cost of
  acting on every non-recoverable event too (maximum wasted actions /
  customer friction / intervention cost) — the ceiling on recall, floor on
  precision.
- **`simple_rule`** is a reasonable middle ground, but only encodes the
  two relationships a human would think to hard-code.
- **`logistic_regression`** is expected to sit above `simple_rule` on
  precision/recall jointly (higher PR-AUC), because it learns the combined,
  weighted effect of all features (retry friction, customer intent,
  transaction size, fraud flag) rather than a couple of hand-picked rules.

## Calibration (best model, test split, by predicted-probability decile)

| Decile | Mean predicted probability | Actual recovery rate | N |
|---|---|---|---|
| 0 | 0.0684 | 0.0 | 87 |
| 1 | 0.2035 | 0.093 | 86 |
| 2 | 0.3092 | 0.2414 | 87 |
| 3 | 0.4371 | 0.2558 | 86 |
| 4 | 0.497 | 0.3218 | 87 |
| 5 | 0.5306 | 0.4302 | 86 |
| 6 | 0.5642 | 0.5 | 86 |
| 7 | 0.6077 | 0.5057 | 87 |
| 8 | 0.6867 | 0.6047 | 86 |
| 9 | 0.8069 | 0.8621 | 87 |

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
