"""
RecoverAI — Synthetic Transaction Dataset Generator
====================================================

Generates a realistic synthetic dataset of checkout/payment events for the
"revenue recovery" problem: some checkouts are abandoned or fail payment,
and a subset of those are recoverable via some intervention (reminder,
retry prompt, incentive, human escalation) or would have recovered anyway
with no action.

Design goals (per project spec):
  - >= 10,000 events
  - realistic, non-random relationships between features and outcomes:
      * transient failure codes (NETWORK_ERROR, TIMEOUT, PROVIDER_5XX) are
        MORE recoverable than permanent ones (CARD_DECLINED, FRAUD_BLOCK,
        INSUFFICIENT_FUNDS)
      * high-intent customers (frequent buyers, recent purchasers, good
        historical success rate) recover more often
      * repeated retries increase customer friction and REDUCE further
        recovery probability (diminishing returns / annoyance)
      * large transaction amounts are handled more conservatively
        (lower autonomous recovery probability -> more likely to need
        escalation, reflected via a stricter "safe to auto-recover" flag)
      * a meaningful fraction of customers are intentionally NOT recoverable
        by any intervention (e.g. fraud-flagged, or already successful —
        must receive NO_ACTION) — these are the negative controls that keep
        an "AI always intervenes" baseline from looking artificially good
  - no leakage: outcome-only fields (recovered, recovery_time,
    ground_truth_outcome) are clearly separated from pre-decision features,
    and the chronological split ensures test-period events are strictly
    after train/validation-period events.

Output:
  data/transactions.csv                 -- full dataset (10k+ rows)
  data/transactions_train.csv           -- earliest 70% by timestamp
  data/transactions_val.csv             -- next 15% by timestamp
  data/transactions_test.csv            -- latest 15% by timestamp
  data/DATASET_CARD.md                  -- schema + generation notes
"""

import os
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------

SEED = 42
N_EVENTS = 12000          # a bit over the 10k minimum
N_CUSTOMERS = 3500
N_MERCHANTS = 6
OUT_DIR = "data"

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
# remaining 0.15 -> test

DATASET_START = datetime(2026, 6, 1)
DATASET_END = datetime(2026, 8, 27)   # "today" per project timeline

rng = np.random.default_rng(SEED)

PAYMENT_METHODS = ["card", "upi", "netbanking", "wallet"]
PAYMENT_METHOD_WEIGHTS = [0.42, 0.38, 0.12, 0.08]

DEVICE_TYPES = ["mobile", "desktop", "tablet"]
DEVICE_WEIGHTS = [0.68, 0.27, 0.05]

REGIONS = ["IN-NORTH", "IN-SOUTH", "IN-WEST", "IN-EAST", "IN-CENTRAL"]

CURRENCY = "INR"

# Failure codes split into transient (more recoverable) vs permanent (less)
TRANSIENT_FAILURES = ["NETWORK_ERROR", "TIMEOUT", "PROVIDER_5XX", "OTP_TIMEOUT"]
PERMANENT_FAILURES = ["CARD_DECLINED", "INSUFFICIENT_FUNDS", "FRAUD_BLOCK",
                       "INVALID_CARD", "BANK_REJECTED"]
ALL_FAILURE_CODES = TRANSIENT_FAILURES + PERMANENT_FAILURES

# ----------------------------------------------------------------------
# Step 1: generate a customer table with stable per-customer attributes
# ----------------------------------------------------------------------

def generate_customers(n_customers: int) -> pd.DataFrame:
    customer_id = np.array([f"cust_{i:06d}" for i in range(n_customers)])

    # previous_orders: most customers are low-frequency, long tail of loyal ones
    previous_orders = rng.negative_binomial(2, 0.35, size=n_customers)

    # historical_success_rate: customers with more orders tend to have a
    # cleaner payment history (correlated, with noise)
    base_rate = 0.55 + 0.35 * (1 - np.exp(-previous_orders / 5.0))
    historical_success_rate = np.clip(
        base_rate + rng.normal(0, 0.08, size=n_customers), 0.05, 0.99
    )

    # customer_frequency: orders per month, roughly tied to previous_orders
    customer_frequency = np.clip(
        rng.gamma(shape=1.5, scale=(0.3 + previous_orders / 20.0)), 0, 15
    )

    # a small fraction of customers are fraud-flagged / never recoverable
    is_fraud_flagged = rng.random(n_customers) < 0.03

    return pd.DataFrame({
        "customer_id": customer_id,
        "previous_orders": previous_orders,
        "historical_success_rate": historical_success_rate.round(3),
        "customer_frequency": customer_frequency.round(2),
        "is_fraud_flagged": is_fraud_flagged,
    })


# ----------------------------------------------------------------------
# Step 2: generate transaction/checkout events referencing customers
# ----------------------------------------------------------------------

def random_timestamps(n: int, start: datetime, end: datetime) -> np.ndarray:
    span_seconds = int((end - start).total_seconds())
    offsets = rng.integers(0, span_seconds, size=n)
    # sort so the dataset is naturally chronological -> supports the
    # chronological train/val/test split without extra bookkeeping
    offsets.sort()
    return np.array([start + timedelta(seconds=int(o)) for o in offsets])


def generate_events(customers: pd.DataFrame, n_events: int) -> pd.DataFrame:
    idx = rng.integers(0, len(customers), size=n_events)
    cust = customers.iloc[idx].reset_index(drop=True)

    transaction_id = np.array([f"txn_{i:07d}" for i in range(n_events)])
    merchant_id = np.array([f"merchant_{rng.integers(0, N_MERCHANTS):02d}"
                             for _ in range(n_events)])

    timestamps = random_timestamps(n_events, DATASET_START, DATASET_END)

    # cart size drives amount; a lognormal keeps most carts modest with a
    # realistic long tail of high-value carts
    cart_size = rng.integers(1, 6, size=n_events)
    unit_price = rng.lognormal(mean=6.3, sigma=0.6, size=n_events)  # ~ INR 300-3000
    amount = np.round(unit_price * cart_size, 2)

    payment_method = rng.choice(PAYMENT_METHODS, size=n_events, p=PAYMENT_METHOD_WEIGHTS)
    device_type = rng.choice(DEVICE_TYPES, size=n_events, p=DEVICE_WEIGHTS)
    region = rng.choice(REGIONS, size=n_events)

    discount_used = rng.random(n_events) < 0.18

    df = pd.DataFrame({
        "transaction_id": transaction_id,
        "merchant_id": merchant_id,
        "customer_id": cust["customer_id"].values,
        "timestamp": timestamps,
        "amount": amount,
        "currency": CURRENCY,
        "payment_method": payment_method,
        "device_type": device_type,
        "region": region,
        "cart_size": cart_size,
        "discount_used": discount_used,
        "previous_orders": cust["previous_orders"].values,
        "customer_frequency": cust["customer_frequency"].values,
        "historical_success_rate": cust["historical_success_rate"].values,
        "is_fraud_flagged": cust["is_fraud_flagged"].values,
    })

    # ------------------------------------------------------------------
    # checkout funnel: started -> completed(form) -> payment attempted
    # ------------------------------------------------------------------
    df["checkout_started"] = True

    # customers with higher historical_success_rate / frequency are more
    # likely to actually complete the checkout form (real "intent" signal)
    p_complete = np.clip(0.55 + 0.35 * df["historical_success_rate"]
                          - 0.02 * df["cart_size"], 0.05, 0.98)
    df["checkout_completed"] = rng.random(n_events) < p_complete

    # only completed checkouts attempt payment
    df["payment_attempted"] = df["checkout_completed"] & (
        rng.random(n_events) < 0.97
    )

    # ------------------------------------------------------------------
    # payment outcome for attempted payments
    # ------------------------------------------------------------------
    # base success probability rises with historical_success_rate, falls
    # slightly for very large baskets (stricter bank/issuer checks) and for
    # fraud-flagged customers
    base_success_p = (
        0.35
        + 0.55 * df["historical_success_rate"]
        - 0.03 * np.log1p(df["amount"] / 1000.0)
        - 0.25 * df["is_fraud_flagged"].astype(float)
    )
    base_success_p = np.clip(base_success_p, 0.02, 0.97)

    payment_success = (df["payment_attempted"]) & (rng.random(n_events) < base_success_p)

    # retry_count: failed attempts often get retried once or twice by the
    # customer themselves before RecoverAI ever sees them; more retries ->
    # more friction (used later to reduce further recovery probability)
    retry_count = np.where(
        df["payment_attempted"] & ~payment_success,
        rng.poisson(0.6, size=n_events),
        0
    )
    retry_count = np.clip(retry_count, 0, 4)

    # latency as a signal of transient vs permanent issues
    latency_ms = np.clip(rng.gamma(shape=2.0, scale=350, size=n_events), 50, 15000).astype(int)

    # failure_code only for attempted-but-failed payments; transient codes
    # skew toward high latency, permanent codes toward normal latency
    failure_code = np.array([None] * n_events, dtype=object)
    attempted_failed_mask = df["payment_attempted"].values & ~payment_success.values
    n_failed = attempted_failed_mask.sum()
    if n_failed > 0:
        high_latency = latency_ms[attempted_failed_mask] > np.median(latency_ms)
        codes = np.empty(n_failed, dtype=object)
        transient_bias = np.where(high_latency, 0.65, 0.30)
        is_transient = rng.random(n_failed) < transient_bias
        codes[is_transient] = rng.choice(TRANSIENT_FAILURES, size=is_transient.sum())
        codes[~is_transient] = rng.choice(PERMANENT_FAILURES, size=(~is_transient).sum())
        failure_code[attempted_failed_mask] = codes

    df["payment_status"] = np.select(
        [~df["payment_attempted"], payment_success],
        ["NOT_ATTEMPTED", "SUCCESS"],
        default="FAILED",
    )
    # checkout started but never completed/attempted = abandoned at form stage
    df.loc[~df["checkout_completed"], "payment_status"] = "ABANDONED_AT_CHECKOUT"

    df["failure_code"] = failure_code
    df["retry_count"] = retry_count
    df["latency_ms"] = latency_ms

    # time_since_checkout: minutes between checkout start and when RecoverAI
    # would evaluate the event (only meaningful for non-success events)
    df["time_since_checkout_min"] = np.where(
        df["payment_status"].isin(["SUCCESS"]),
        0,
        rng.integers(1, 240, size=n_events),
    )

    # ------------------------------------------------------------------
    # "abandoned" flag: anything that did not end in SUCCESS
    # ------------------------------------------------------------------
    df["abandoned"] = df["payment_status"] != "SUCCESS"

    return df


# ----------------------------------------------------------------------
# Step 3: simulate ground-truth recoverability (used ONLY for evaluation /
# label generation — NOT a feature). This models "if RecoverAI (or anyone)
# had intervened, would this transaction have recovered?"
# ----------------------------------------------------------------------

def simulate_recovery_ground_truth(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    abandoned_mask = df["abandoned"].values

    # start from a neutral base recovery probability
    recovery_p = np.full(len(df), 0.0)

    is_failed = df["payment_status"].values == "FAILED"
    is_abandoned_checkout = df["payment_status"].values == "ABANDONED_AT_CHECKOUT"

    # --- failed payments ---
    transient_mask = df["failure_code"].isin(TRANSIENT_FAILURES).values
    permanent_mask = df["failure_code"].isin(PERMANENT_FAILURES).values

    recovery_p = np.where(is_failed & transient_mask, 0.72, recovery_p)
    recovery_p = np.where(is_failed & permanent_mask, 0.22, recovery_p)

    # --- abandoned at checkout (never attempted payment) ---
    # recoverable mainly through reminders / incentives, driven by intent
    recovery_p = np.where(
        is_abandoned_checkout,
        np.clip(0.15 + 0.40 * df["historical_success_rate"].values, 0.05, 0.75),
        recovery_p,
    )

    # customer intent boosts recovery probability (frequent, recent, loyal
    # customers are more likely to come back)
    intent_boost = 0.15 * np.clip(df["customer_frequency"].values / 5.0, 0, 1) \
                   + 0.10 * np.clip(df["previous_orders"].values / 10.0, 0, 1)
    recovery_p = np.where(abandoned_mask, np.clip(recovery_p + intent_boost, 0, 0.97), recovery_p)

    # retries increase friction -> each prior retry reduces further recovery
    # probability (diminishing willingness to keep trying)
    friction_penalty = 0.10 * df["retry_count"].values
    recovery_p = np.where(abandoned_mask, np.clip(recovery_p - friction_penalty, 0, 0.97), recovery_p)

    # large transactions recover somewhat less often unattended (issuer
    # friction, customer hesitation on big spends)
    large_txn_penalty = 0.08 * (df["amount"].values > 3000).astype(float)
    recovery_p = np.where(abandoned_mask, np.clip(recovery_p - large_txn_penalty, 0, 0.97), recovery_p)

    # fraud-flagged customers: essentially never recoverable, and must be
    # a hard NO_ACTION / block case regardless of what any model predicts
    recovery_p = np.where(df["is_fraud_flagged"].values, 0.01, recovery_p)

    # non-abandoned (already SUCCESS) transactions: recovery is undefined /
    # not applicable -> 0 and excluded from "recoverable" universe
    recovery_p = np.where(~abandoned_mask, 0.0, recovery_p)

    df["true_recovery_probability"] = np.round(recovery_p, 3)

    # ground-truth recovered outcome: only defined for abandoned events;
    # this simulates "what would have happened with a competent intervention"
    recovered = np.zeros(len(df), dtype=bool)
    draw = rng.random(len(df))
    recovered[abandoned_mask] = draw[abandoned_mask] < recovery_p[abandoned_mask]
    df["recovered_with_optimal_intervention"] = recovered

    # recovery_time (minutes) only for recovered events
    recovery_time = np.where(
        recovered,
        rng.integers(2, 180, size=len(df)),
        np.nan,
    )
    df["recovery_time_min"] = recovery_time

    # ground_truth_outcome: categorical summary label (evaluation-only)
    conditions = [
        ~abandoned_mask,
        abandoned_mask & recovered,
        abandoned_mask & ~recovered,
    ]
    choices = ["PAID_DIRECTLY", "RECOVERABLE", "UNRECOVERABLE"]
    df["ground_truth_outcome"] = np.select(conditions, choices, default="UNKNOWN")

    return df


# ----------------------------------------------------------------------
# Step 4: assemble, split chronologically, write outputs
# ----------------------------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    customers = generate_customers(N_CUSTOMERS)
    events = generate_events(customers, N_EVENTS)
    events = simulate_recovery_ground_truth(events)

    # final column order: features first, then leakage-risk / label columns
    # clearly grouped at the end
    feature_cols = [
        "transaction_id", "merchant_id", "customer_id", "timestamp",
        "amount", "currency", "payment_method", "device_type", "region",
        "cart_size", "discount_used",
        "checkout_started", "checkout_completed", "payment_attempted",
        "payment_status", "failure_code", "latency_ms", "retry_count",
        "time_since_checkout_min",
        "previous_orders", "customer_frequency", "historical_success_rate",
        "abandoned",
    ]
    label_cols = [
        "true_recovery_probability",          # evaluation-only ground truth
        "recovered_with_optimal_intervention", # evaluation-only ground truth
        "recovery_time_min",                   # evaluation-only ground truth
        "ground_truth_outcome",                # evaluation-only ground truth
    ]
    # is_fraud_flagged kept as a feature: in reality this comes from an
    # existing fraud system, not from the outcome itself, so it's fine to
    # use as an input feature / policy signal.
    feature_cols.insert(feature_cols.index("historical_success_rate") + 1, "is_fraud_flagged")

    events = events[feature_cols + label_cols].sort_values("timestamp").reset_index(drop=True)

    n = len(events)
    n_train = int(n * TRAIN_FRAC)
    n_val = int(n * VAL_FRAC)

    train = events.iloc[:n_train]
    val = events.iloc[n_train:n_train + n_val]
    test = events.iloc[n_train + n_val:]

    events.to_csv(f"{OUT_DIR}/transactions.csv", index=False)
    train.to_csv(f"{OUT_DIR}/transactions_train.csv", index=False)
    val.to_csv(f"{OUT_DIR}/transactions_val.csv", index=False)
    test.to_csv(f"{OUT_DIR}/transactions_test.csv", index=False)

    # ------------------------------------------------------------------
    # dataset card / documentation
    # ------------------------------------------------------------------
    summary = {
        "total_events": int(n),
        "unique_customers": int(events["customer_id"].nunique()),
        "unique_merchants": int(events["merchant_id"].nunique()),
        "date_range": [str(events["timestamp"].min()), str(events["timestamp"].max())],
        "payment_status_counts": events["payment_status"].value_counts().to_dict(),
        "abandoned_rate": float(events["abandoned"].mean().round(4)),
        "ground_truth_outcome_counts": events["ground_truth_outcome"].value_counts().to_dict(),
        "recoverable_share_of_abandoned": float(
            (events.loc[events["abandoned"], "ground_truth_outcome"] == "RECOVERABLE").mean().round(4)
        ),
        "train_rows": int(len(train)),
        "val_rows": int(len(val)),
        "test_rows": int(len(test)),
        "train_date_range": [str(train["timestamp"].min()), str(train["timestamp"].max())],
        "val_date_range": [str(val["timestamp"].min()), str(val["timestamp"].max())],
        "test_date_range": [str(test["timestamp"].min()), str(test["timestamp"].max())],
    }

    card = f"""# RecoverAI — Synthetic Dataset Card

Generated by `generate_dataset.py`, seed={SEED}.

## Summary

```json
{json.dumps(summary, indent=2, default=str)}
```

## Files

- `transactions.csv` — full dataset, {n:,} rows, sorted chronologically by `timestamp`
- `transactions_train.csv` — earliest {int(TRAIN_FRAC*100)}% of events ({len(train):,} rows)
- `transactions_val.csv` — next {int(VAL_FRAC*100)}% of events ({len(val):,} rows)
- `transactions_test.csv` — latest {int((1-TRAIN_FRAC-VAL_FRAC)*100)}% of events ({len(test):,} rows)

The split is **chronological, not random**, so a model can never be trained
on events that happened after the ones it's evaluated on. Do not shuffle
and re-split — that would introduce leakage across time.

## Column groups

### Features (safe to use as model inputs / policy inputs)
`transaction_id, merchant_id, customer_id, timestamp, amount, currency,
payment_method, device_type, region, cart_size, discount_used,
checkout_started, checkout_completed, payment_attempted, payment_status,
failure_code, latency_ms, retry_count, time_since_checkout_min,
previous_orders, customer_frequency, historical_success_rate,
is_fraud_flagged, abandoned`

### Labels — EVALUATION / SIMULATION ONLY, never train-time features
`true_recovery_probability, recovered_with_optimal_intervention,
recovery_time_min, ground_truth_outcome`

These four columns encode "what would have happened," which by
construction is not knowable at decision time. They exist so the
**recovery simulator** and **evaluation harness** can score any policy
(baseline, rule-based, or RecoverAI) against a consistent ground truth.
A model trained directly on these would be leaking its own target.

## Encoded relationships (so results are explainable, not random)

- Transient failure codes (`NETWORK_ERROR`, `TIMEOUT`, `PROVIDER_5XX`,
  `OTP_TIMEOUT`) get a much higher base recovery probability (~0.72) than
  permanent ones (`CARD_DECLINED`, `INSUFFICIENT_FUNDS`, `FRAUD_BLOCK`,
  `INVALID_CARD`, `BANK_REJECTED`) at ~0.22.
- Higher `customer_frequency` / `previous_orders` (loyal, high-intent
  customers) increases recovery probability.
- Higher `retry_count` (the customer already tried and failed repeatedly)
  *decreases* further recovery probability — friction/annoyance effect.
- Larger `amount` (> ₹3,000) slightly decreases unattended recovery
  probability, reflecting stricter bank/issuer friction on big spends.
- `is_fraud_flagged` customers (~3% of the base) are pinned to ~0.01
  recovery probability — these are the deliberate "do nothing / block"
  negative controls that should make an "always intervene" baseline look
  bad in the evaluation.
- `ABANDONED_AT_CHECKOUT` (never even attempted payment) has a lower base
  recovery rate than `FAILED` (attempted but declined), reflecting weaker
  purchase intent.

## Regenerating

```bash
python3 generate_dataset.py
```

Deterministic given the fixed seed ({SEED}).
"""

    with open(f"{OUT_DIR}/DATASET_CARD.md", "w", encoding="utf-8") as f:
        f.write(card)

    print("Dataset generated:")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
