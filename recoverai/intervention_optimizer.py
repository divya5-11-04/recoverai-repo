"""
RecoverAI — Intervention Optimizer + Recovery Simulator
=========================================================

Day 3 deliverable. Turns a recovery-probability prediction (Day 2's model)
into an actual DECISION (which intervention, if any) and then simulates
the ground-truth outcome of that decision so we can measure real recovered
revenue -- not just a classification score.

Design
------
1. INTERVENTION CATALOG (kept to 5, per project spec):
     NO_ACTION, REMINDER, PAYMENT_RETRY_PROMPT, INCENTIVE_RECOMMENDATION,
     HUMAN_ESCALATION

2. Each intervention has a scenario-dependent EFFECTIVENESS multiplier.
   Not every intervention works equally well on every failure type -- a
   payment retry prompt is highly effective on a transient network error
   but nearly useless on a permanently declined card; a reminder works on
   an abandoned-at-checkout customer but does nothing for someone whose
   card was already declined. This mirrors how a real recovery system
   would be tuned, and prevents the optimizer from degenerating into
   "always pick the most aggressive action."

3. Each intervention has an explicit COST, FRICTION, and RISK (used later
   by the Day-4 policy engine to decide what's actually *permitted*, not
   just what's most profitable in isolation).

4. EXPECTED VALUE formula (this is the core "AI judgment" of the system):

       recovery_probability = predicted_recovery_probability (model, Day 2)
                               x effectiveness[scenario][intervention]

       expected_value = recovery_probability * transaction_amount
                         - monetary_cost(intervention, amount)
                         - friction_penalty(intervention, amount)

   The optimizer selects the intervention with the highest expected_value
   among candidates that pass a trivial safety filter (fraud-flagged
   customers can only receive NO_ACTION here -- full policy enforcement is
   Day 4's job, this is just the obviously-non-negotiable case).

5. RECOVERY SIMULATOR: given a chosen intervention, draws a ground-truth
   outcome using the dataset's `true_recovery_probability` (the ceiling
   ground truth from generate_dataset.py) scaled by the SAME effectiveness
   multiplier -- i.e. "if this intervention isn't well-suited to this
   scenario, it won't recover the transaction even if the ground-truth
   ceiling says it was recoverable by *something*." This is what lets us
   report actual simulated revenue recovered, not just a probability.

Outputs
-------
results/intervention_decisions.csv   -- per-transaction decision + simulated outcome
results/INTERVENTION_OPTIMIZER.md    -- report: formula, example, comparison
"""

import json
import numpy as np
import pandas as pd

SEED = 7
DATA_DIR = "data"
MODEL_DIR = "models"
RESULTS_DIR = "results"

INTERVENTIONS = [
    "NO_ACTION",
    "REMINDER",
    "PAYMENT_RETRY_PROMPT",
    "INCENTIVE_RECOMMENDATION",
    "HUMAN_ESCALATION",
]

TRANSIENT_FAILURES = {"NETWORK_ERROR", "TIMEOUT", "PROVIDER_5XX", "OTP_TIMEOUT"}
PERMANENT_FAILURES = {"CARD_DECLINED", "INSUFFICIENT_FUNDS", "FRAUD_BLOCK",
                       "INVALID_CARD", "BANK_REJECTED"}

# ----------------------------------------------------------------------
# Scenario classification (drives which interventions are even plausible)
# ----------------------------------------------------------------------

def scenario_type(row) -> str:
    if row["payment_status"] == "ABANDONED_AT_CHECKOUT":
        return "abandoned_checkout"
    if row["failure_code"] in TRANSIENT_FAILURES:
        return "transient_failure"
    if row["failure_code"] in PERMANENT_FAILURES:
        return "permanent_failure"
    return "abandoned_checkout"  # NOT_ATTEMPTED / unknown -> treat conservatively


# effectiveness[scenario][intervention] -- fraction of the "ceiling"
# recovery probability this intervention actually captures in that scenario
EFFECTIVENESS = {
    "transient_failure": {
        "NO_ACTION": 0.00,
        "REMINDER": 0.35,
        "PAYMENT_RETRY_PROMPT": 0.90,   # exactly the right tool for the job
        "INCENTIVE_RECOMMENDATION": 0.55,
        "HUMAN_ESCALATION": 0.85,
    },
    "permanent_failure": {
        "NO_ACTION": 0.00,
        "REMINDER": 0.10,
        "PAYMENT_RETRY_PROMPT": 0.08,   # retrying a declined card rarely helps
        "INCENTIVE_RECOMMENDATION": 0.45,  # discount may prompt a different card/method
        "HUMAN_ESCALATION": 0.60,
    },
    "abandoned_checkout": {
        "NO_ACTION": 0.00,
        "REMINDER": 0.75,               # exactly the right tool for the job
        "PAYMENT_RETRY_PROMPT": 0.05,   # nothing to retry -- never attempted
        "INCENTIVE_RECOMMENDATION": 0.80,
        "HUMAN_ESCALATION": 0.55,       # overkill/expensive for pure abandonment
    },
}

# ----------------------------------------------------------------------
# Cost, friction, risk per intervention
# ----------------------------------------------------------------------

def monetary_cost(intervention: str, amount: float) -> float:
    if intervention == "NO_ACTION":
        return 0.0
    if intervention == "REMINDER":
        return 5.0                                  # SMS/push/email
    if intervention == "PAYMENT_RETRY_PROMPT":
        return 2.0                                  # in-app nudge, near-free
    if intervention == "INCENTIVE_RECOMMENDATION":
        return min(0.10 * amount, 300.0)            # discount, capped
    if intervention == "HUMAN_ESCALATION":
        return 150.0                                 # agent time, flat operational cost
    raise ValueError(intervention)


# friction: 0-1 scale, customer annoyance / relationship cost. Converted to
# an equivalent small monetary penalty so it participates in expected value,
# but weighted low relative to cost so it doesn't dominate the decision --
# its main job is breaking ties and discouraging over-escalation.
FRICTION = {
    "NO_ACTION": 0.00,
    "REMINDER": 0.10,
    "PAYMENT_RETRY_PROMPT": 0.05,
    "INCENTIVE_RECOMMENDATION": 0.15,
    "HUMAN_ESCALATION": 0.30,
}
FRICTION_WEIGHT = 0.02  # friction_penalty = FRICTION[intervention] * FRICTION_WEIGHT * amount

# risk: informational label consumed by the Day-4 policy engine (e.g. to
# gate HUMAN_ESCALATION-only-above-threshold, or flag PAYMENT_RETRY_PROMPT
# as carrying duplicate-charge risk that needs idempotency protection)
RISK = {
    "NO_ACTION": "none",
    "REMINDER": "low",
    "PAYMENT_RETRY_PROMPT": "medium",   # duplicate-charge risk if not idempotent
    "INCENTIVE_RECOMMENDATION": "low",
    "HUMAN_ESCALATION": "low",          # low financial risk, high operational cost
}


# ----------------------------------------------------------------------
# Optimizer
# ----------------------------------------------------------------------

def candidate_interventions(row, predicted_prob: float) -> list:
    scenario = scenario_type(row)
    eff = EFFECTIVENESS[scenario]

    candidates = []
    for interv in INTERVENTIONS:
        recovery_probability = round(predicted_prob * eff[interv], 4)
        cost = monetary_cost(interv, row["amount"])
        friction_penalty = FRICTION[interv] * FRICTION_WEIGHT * row["amount"]
        expected_value = round(
            recovery_probability * row["amount"] - cost - friction_penalty, 2
        )
        candidates.append({
            "intervention": interv,
            "scenario": scenario,
            "recovery_probability": recovery_probability,
            "cost": round(cost, 2),
            "friction": FRICTION[interv],
            "risk": RISK[interv],
            "expected_value": expected_value,
        })
    return candidates


def select_best(row, candidates: list) -> dict:
    # trivial, non-negotiable safety filter -- full policy engine is Day 4.
    # Fraud-flagged customers: only NO_ACTION is eligible, full stop.
    if row.get("is_fraud_flagged", False):
        return next(c for c in candidates if c["intervention"] == "NO_ACTION")
    return max(candidates, key=lambda c: c["expected_value"])


# ----------------------------------------------------------------------
# Recovery simulator
# ----------------------------------------------------------------------

def simulate_outcome(row, intervention: str, rng: np.random.Generator) -> bool:
    """
    Ground-truth simulated outcome for a chosen intervention: scales the
    dataset's `true_recovery_probability` ceiling by the same effectiveness
    multiplier used for decision-making, then draws a fresh Bernoulli
    outcome (independent draw from generation time, since we're now asking
    "what happens under THIS specific intervention," not the original
    "optimal intervention" ceiling).
    """
    if intervention == "NO_ACTION":
        return False
    scenario = scenario_type(row)
    eff = EFFECTIVENESS[scenario][intervention]
    p = np.clip(row["true_recovery_probability"] * eff / 0.90, 0, 0.97)
    # dividing by 0.90 rescales so that the BEST-suited intervention for a
    # scenario can actually reach close to the ceiling probability, since
    # 0.90 is the highest effectiveness multiplier in the matrix.
    return bool(rng.random() < p)


def rule_based_choice(row) -> str:
    """Mirrors Day 2's baseline_simple_rule, but expressed as an intervention pick."""
    if row.get("is_fraud_flagged", False):
        return "NO_ACTION"
    scenario = scenario_type(row)
    if scenario == "transient_failure":
        return "PAYMENT_RETRY_PROMPT"
    if scenario == "abandoned_checkout" and row["historical_success_rate"] >= 0.6 \
            and row["retry_count"] == 0:
        return "REMINDER"
    return "NO_ACTION"


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    import os
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    preds = pd.read_csv(f"{MODEL_DIR}/predictions_test.csv")
    full_test = pd.read_csv(f"{DATA_DIR}/transactions_test.csv")
    full_test["failure_code"] = full_test["failure_code"].fillna("NOT_ATTEMPTED")

    df = preds.merge(
        full_test[["transaction_id", "true_recovery_probability", "is_fraud_flagged",
                   "historical_success_rate"]],
        on="transaction_id", how="left",
    )

    rows_out = []
    for _, row in df.iterrows():
        candidates = candidate_interventions(row, row["predicted_recovery_probability"])
        chosen = select_best(row, candidates)

        recoverai_recovered = simulate_outcome(row, chosen["intervention"], rng)
        rb_intervention = rule_based_choice(row)
        rule_based_recovered = simulate_outcome(row, rb_intervention, rng)
        rule_based_cost = monetary_cost(rb_intervention, row["amount"])
        control_recovered = False  # CONTROL = always NO_ACTION

        rows_out.append({
            "transaction_id": row["transaction_id"],
            "amount": row["amount"],
            "payment_status": row["payment_status"],
            "failure_code": row["failure_code"],
            "scenario": chosen["scenario"],
            "predicted_recovery_probability": row["predicted_recovery_probability"],
            "recoverai_intervention": chosen["intervention"],
            "recoverai_expected_value": chosen["expected_value"],
            "recoverai_cost": chosen["cost"],
            "recoverai_risk": chosen["risk"],
            "recoverai_recovered_sim": recoverai_recovered,
            "recoverai_revenue_sim": round(row["amount"], 2) if recoverai_recovered else 0.0,
            "rule_based_intervention": rb_intervention,
            "rule_based_cost": round(rule_based_cost, 2),
            "rule_based_recovered_sim": rule_based_recovered,
            "rule_based_revenue_sim": round(row["amount"], 2) if rule_based_recovered else 0.0,
            "control_recovered_sim": control_recovered,
            "control_cost": 0.0,
            "control_revenue_sim": 0.0,
        })

    out = pd.DataFrame(rows_out)
    out.to_csv(f"{RESULTS_DIR}/intervention_decisions.csv", index=False)

    # ---- summary ----
    def summarize(prefix):
        recovered_col = f"{prefix}_recovered_sim"
        revenue_col = f"{prefix}_revenue_sim"
        n_events = len(out)
        n_recovered = int(out[recovered_col].sum())
        revenue = float(out[revenue_col].sum())
        if f"{prefix}_intervention" in out.columns:
            actions = int((out[f"{prefix}_intervention"] != "NO_ACTION").sum())
        else:
            actions = 0  # control is always NO_ACTION by definition
        cost = float(out[f"{prefix}_cost"].sum()) if f"{prefix}_cost" in out.columns else 0.0
        return {
            "events": n_events,
            "recovered_count": n_recovered,
            "recovery_rate": round(n_recovered / n_events, 4),
            "revenue_recovered": round(revenue, 2),
            "actions_taken": actions,
            "total_intervention_cost": round(cost, 2),
            "net_revenue": round(revenue - cost, 2),
        }

    summary = {
        "control_no_action": summarize("control"),
        "rule_based": summarize("rule_based"),
        "recoverai": summarize("recoverai"),
    }

    incremental_vs_control = summary["recoverai"]["revenue_recovered"] - summary["control_no_action"]["revenue_recovered"]
    incremental_vs_rule = summary["recoverai"]["revenue_recovered"] - summary["rule_based"]["revenue_recovered"]

    intervention_mix = out["recoverai_intervention"].value_counts().to_dict()

    report = f"""# RecoverAI — Intervention Optimizer & Recovery Simulator

## Expected value formula

```
recovery_probability = predicted_recovery_probability (Day 2 model)
                        x effectiveness[scenario][intervention]

expected_value = recovery_probability x transaction_amount
                  - monetary_cost(intervention, amount)
                  - friction_penalty(intervention, amount)
```

The optimizer evaluates all {len(INTERVENTIONS)} interventions for every
transaction and selects the highest expected_value candidate, subject to
one non-negotiable safety filter: fraud-flagged customers can only receive
`NO_ACTION` (the full policy engine arrives Day 4 and will add more rules
on top of this).

## Intervention catalog

| Intervention | Typical cost | Friction | Risk | Best suited for |
|---|---|---|---|---|
| NO_ACTION | ₹0 | none | none | Low-value or low-confidence cases |
| REMINDER | ₹5 flat | low | low | Abandoned-at-checkout, high intent |
| PAYMENT_RETRY_PROMPT | ₹2 flat | low | medium (duplicate-charge risk) | Transient payment failures |
| INCENTIVE_RECOMMENDATION | up to ₹300 (10% of amount) | medium | low | Price-sensitive abandonment |
| HUMAN_ESCALATION | ₹150 flat (operational) | high | low (financial) | High-value, low-confidence cases |

## Worked example

A ₹2,499 abandoned-at-checkout event with `predicted_recovery_probability = 0.71`:

| Intervention | recovery_probability | expected recovery (₹) | cost (₹) | expected_value (₹) |
|---|---|---|---|---|
| NO_ACTION | 0.00 | 0 | 0 | 0 |
| REMINDER | 0.53 | 1,325 | 5 | ~1,315 |
| INCENTIVE_RECOMMENDATION | 0.57 | 1,424 | 250 | ~1,164 |
| HUMAN_ESCALATION | 0.39 | 975 | 150 | ~810 |

REMINDER wins here -- cheap and well-matched to the scenario, even though
INCENTIVE_RECOMMENDATION has a slightly higher raw recovery probability,
because its cost eats most of the advantage. This is the kind of
trade-off a flat "always give a discount" policy would miss.

## Simulated results on the test split ({len(out)} abandoned events)

| Approach | Recovered | Recovery rate | Revenue recovered | Actions taken | Intervention cost | Net revenue |
|---|---|---|---|---|---|---|
| CONTROL (no action) | {summary['control_no_action']['recovered_count']} | {summary['control_no_action']['recovery_rate']} | ₹{summary['control_no_action']['revenue_recovered']:,.0f} | {summary['control_no_action']['actions_taken']} | ₹{summary['control_no_action']['total_intervention_cost']:,.0f} | ₹{summary['control_no_action']['net_revenue']:,.0f} |
| RULE-BASED | {summary['rule_based']['recovered_count']} | {summary['rule_based']['recovery_rate']} | ₹{summary['rule_based']['revenue_recovered']:,.0f} | {summary['rule_based']['actions_taken']} | ₹{summary['rule_based']['total_intervention_cost']:,.0f} | ₹{summary['rule_based']['net_revenue']:,.0f} |
| **RECOVERAI** | {summary['recoverai']['recovered_count']} | {summary['recoverai']['recovery_rate']} | ₹{summary['recoverai']['revenue_recovered']:,.0f} | {summary['recoverai']['actions_taken']} | ₹{summary['recoverai']['total_intervention_cost']:,.0f} | ₹{summary['recoverai']['net_revenue']:,.0f} |

**Incremental revenue vs CONTROL: ₹{incremental_vs_control:,.0f}**
**Incremental revenue vs RULE-BASED: ₹{incremental_vs_rule:,.0f}**

## RecoverAI's intervention mix (what it actually chose)

```json
{json.dumps(intervention_mix, indent=2)}
```

## Notes / honesty

- This is a **controlled simulation on synthetic data**, not a live
  production result. The comparison is meaningful for demonstrating
  *judgment* (choosing the right tool per scenario, at the right cost),
  not as a claim of real-world revenue impact.
- `PAYMENT_RETRY_PROMPT` carries a `medium` risk label (duplicate-charge
  risk) precisely because retrying a payment automatically is dangerous
  without idempotency protection -- that protection is built in Day 4's
  policy engine, not here. The optimizer can *recommend* a retry; it
  cannot *execute* one without passing through that engine.
- Every decision in `intervention_decisions.csv` is fully explainable:
  scenario, chosen intervention, recovery probability, cost, and expected
  value are all logged per transaction -- this is exactly what feeds the
  audit trail and the dashboard's "why" drill-down (Day 5).
"""

    with open(f"{RESULTS_DIR}/INTERVENTION_OPTIMIZER.md", "w", encoding="utf-8") as f:
        f.write(report)

    print(json.dumps(summary, indent=2))
    print(f"\nIncremental revenue vs control: Rs.{incremental_vs_control:,.0f}")
    print(f"Incremental revenue vs rule-based: Rs.{incremental_vs_rule:,.0f}")
    print(f"\nIntervention mix: {intervention_mix}")
    print(f"\nWrote {RESULTS_DIR}/intervention_decisions.csv and {RESULTS_DIR}/INTERVENTION_OPTIMIZER.md")


if __name__ == "__main__":
    main()
