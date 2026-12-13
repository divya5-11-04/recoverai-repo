"""
RecoverAI — Full-Scale Experiment (Day 6)
=============================================

Runs the complete pipeline -- recovery model -> intervention optimizer ->
policy engine -> recovery simulator -- across the FULL synthetic dataset
(12,000 events, satisfying the project spec's "at least 10,000 events"
requirement) and compares three approaches:

    CONTROL      -- always NO_ACTION
    RULE_BASED   -- the hand-written rule from Day 2/3
    RECOVERAI    -- model + optimizer + policy engine, end to end

Honesty note on methodology (read this before quoting these numbers to a
panel): the recovery model was trained on the chronologically-earliest
70% of events (`transactions_train.csv`). This experiment runs the model
across the FULL dataset, which means roughly 70% of the events scored
here are ones the model saw during training. That inflates the model's
apparent performance on this specific run relative to genuinely unseen
data.

This is intentional and disclosed, not a mistake: Day 2's EVALUATION.md
already reports the honest, leakage-free metrics on the held-out test
split -- that's the number that establishes the model actually works.
This experiment's job is different: it's a **business-scale simulation**
demonstrating what running the full system across a realistic transaction
volume looks like (matching the project spec's literal requirement to
run the comparison across >= 10,000 events), not a second model
evaluation. Say so explicitly if asked -- do not present this run's
numbers as a substitute for Day 2's test-split metrics.

Outputs
-------
results/full_experiment.csv           -- per-transaction results, all approaches
results/EXPERIMENT_RESULTS.md         -- full report
results/chart_revenue_by_approach.png
results/chart_net_revenue_by_approach.png
results/chart_recovery_rate_by_scenario.png
"""

import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .intervention_optimizer import (
    candidate_interventions, select_best, simulate_outcome, rule_based_choice,
    scenario_type, monetary_cost,
)
from .policy_engine import evaluate_policy, IdempotencyStore

DATA_DIR = "data"
MODEL_DIR = "models"
RESULTS_DIR = "results"
SEED = 99

NUMERIC_FEATURES = [
    "amount", "cart_size", "latency_ms", "retry_count",
    "time_since_checkout_min", "previous_orders", "customer_frequency",
    "historical_success_rate",
]
CATEGORICAL_FEATURES = [
    "payment_method", "device_type", "region", "payment_status", "failure_code",
]
BOOLEAN_FEATURES = ["discount_used", "is_fraud_flagged"]


def main():
    rng = np.random.default_rng(SEED)

    full = pd.read_csv(f"{DATA_DIR}/transactions.csv")
    full["failure_code"] = full["failure_code"].fillna("NOT_ATTEMPTED")
    model = joblib.load(f"{MODEL_DIR}/recovery_model.joblib")

    abandoned = full[full["abandoned"]].copy().reset_index(drop=True)
    already_success = full[~full["abandoned"]].copy()

    X = abandoned[NUMERIC_FEATURES + CATEGORICAL_FEATURES + BOOLEAN_FEATURES]
    abandoned["predicted_recovery_probability"] = model.predict_proba(X)[:, 1]

    store = IdempotencyStore()
    rows = []
    for _, row in abandoned.iterrows():
        candidates = candidate_interventions(row, row["predicted_recovery_probability"])
        chosen = select_best(row, candidates)
        ranked = sorted(candidates, key=lambda c: c["expected_value"], reverse=True)
        ranked_names = [c["intervention"] for c in ranked]

        decision = evaluate_policy(
            transaction_id=row["transaction_id"],
            payment_status=row["payment_status"],
            retry_count=int(row["retry_count"]),
            amount=row["amount"],
            recovery_probability=row["predicted_recovery_probability"],
            is_fraud_flagged=bool(row["is_fraud_flagged"]),
            candidates_ranked=ranked_names,
            idempotency_store=store,
        )
        final_intervention = decision.final_intervention

        recoverai_recovered = simulate_outcome(row, final_intervention, rng)
        rb_intervention = rule_based_choice(row)
        rule_based_recovered = simulate_outcome(row, rb_intervention, rng)

        recoverai_cost = monetary_cost(final_intervention, row["amount"])
        rb_cost = monetary_cost(rb_intervention, row["amount"])

        rows.append({
            "transaction_id": row["transaction_id"],
            "amount": row["amount"],
            "scenario": scenario_type(row),
            "predicted_recovery_probability": row["predicted_recovery_probability"],
            "recoverai_intervention": final_intervention,
            "recoverai_policy_overrode": decision.overridden,
            "recoverai_policy_blocked": decision.blocked,
            "recoverai_cost": recoverai_cost,
            "recoverai_recovered": recoverai_recovered,
            "recoverai_revenue": row["amount"] if recoverai_recovered else 0.0,
            "rule_based_intervention": rb_intervention,
            "rule_based_cost": rb_cost,
            "rule_based_recovered": rule_based_recovered,
            "rule_based_revenue": row["amount"] if rule_based_recovered else 0.0,
            "control_recovered": False,
            "control_revenue": 0.0,
            "control_cost": 0.0,
        })

    result = pd.DataFrame(rows)
    result.to_csv(f"{RESULTS_DIR}/full_experiment.csv", index=False)

    # ---- aggregate summary ----
    def summarize(prefix):
        revenue = float(result[f"{prefix}_revenue"].sum())
        cost = float(result[f"{prefix}_cost"].sum())
        recovered = int(result[f"{prefix}_recovered"].sum())
        actions = int((result[f"{prefix}_intervention"] != "NO_ACTION").sum()) \
                  if f"{prefix}_intervention" in result.columns else 0
        return {
            "events": len(result),
            "recovered_count": recovered,
            "recovery_rate": round(recovered / len(result), 4),
            "revenue_recovered": round(revenue, 2),
            "intervention_cost": round(cost, 2),
            "net_revenue": round(revenue - cost, 2),
            "actions_taken": actions,
        }

    summary = {
        "control": summarize("control"),
        "rule_based": summarize("rule_based"),
        "recoverai": summarize("recoverai"),
    }
    total_events_in_full_dataset = len(full)
    revenue_at_risk = float(abandoned["amount"].sum())
    already_recovered_revenue = float(already_success["amount"].sum())

    incremental_vs_control = summary["recoverai"]["net_revenue"] - summary["control"]["net_revenue"]
    incremental_vs_rule = summary["recoverai"]["net_revenue"] - summary["rule_based"]["net_revenue"]

    policy_overrides = int(result["recoverai_policy_overrode"].sum())
    policy_blocks = int(result["recoverai_policy_blocked"].sum())
    escalations = int((result["recoverai_intervention"] == "HUMAN_ESCALATION").sum())

    # ---- recovery rate by scenario, per approach ----
    scenario_rates = result.groupby("scenario").agg(
        recoverai_rate=("recoverai_recovered", "mean"),
        rule_based_rate=("rule_based_recovered", "mean"),
        n=("recoverai_recovered", "size"),
    ).round(4)

    # ---- charts ----
    plt.style.use("default")

    fig, ax = plt.subplots(figsize=(6, 4.2))
    approaches = ["CONTROL", "RULE-BASED", "RECOVERAI"]
    revenues = [summary["control"]["revenue_recovered"], summary["rule_based"]["revenue_recovered"],
                summary["recoverai"]["revenue_recovered"]]
    bars = ax.bar(approaches, revenues, color=["#8C94AC", "#7C93FF", "#43D9A3"])
    ax.set_ylabel("Revenue recovered (INR)")
    ax.set_title(f"Revenue Recovered by Approach (n={len(result):,} abandoned events)")
    for b, v in zip(bars, revenues):
        ax.text(b.get_x() + b.get_width()/2, v, f"Rs.{v:,.0f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/chart_revenue_by_approach.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.2))
    net_revenues = [summary["control"]["net_revenue"], summary["rule_based"]["net_revenue"],
                     summary["recoverai"]["net_revenue"]]
    bars = ax.bar(approaches, net_revenues, color=["#8C94AC", "#7C93FF", "#43D9A3"])
    ax.set_ylabel("Net revenue (revenue recovered - intervention cost, INR)")
    ax.set_title("Net Revenue by Approach")
    for b, v in zip(bars, net_revenues):
        ax.text(b.get_x() + b.get_width()/2, v, f"Rs.{v:,.0f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/chart_net_revenue_by_approach.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(scenario_rates))
    width = 0.35
    ax.bar(x - width/2, scenario_rates["rule_based_rate"], width, label="Rule-based", color="#7C93FF")
    ax.bar(x + width/2, scenario_rates["recoverai_rate"], width, label="RecoverAI", color="#43D9A3")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", " ") for s in scenario_rates.index], rotation=15)
    ax.set_ylabel("Recovery rate")
    ax.set_title("Recovery Rate by Scenario Type")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/chart_recovery_rate_by_scenario.png", dpi=140)
    plt.close(fig)

    # ---- report ----
    report = f"""# RecoverAI — Full-Scale Experiment Results (Day 6)

## Methodology note (read first)

This experiment runs the trained recovery model across **all {len(abandoned):,}
abandoned/failed events** in the full {total_events_in_full_dataset:,}-event
synthetic dataset. Roughly 70% of these events are from the same period the
model was trained on (`transactions_train.csv`), so this run's numbers are
a **business-scale simulation**, not a second unbiased model evaluation --
the leakage-free performance numbers are in `models/EVALUATION.md` (test
split only). Use this report to answer "what happens at realistic volume,"
and Day 2's report to answer "does the model actually work."

## Population

- Total events in dataset: {total_events_in_full_dataset:,}
- Already successful (no recovery needed): {len(already_success):,} (₹{already_recovered_revenue:,.0f})
- Abandoned/failed (recovery-eligible): {len(abandoned):,} (₹{revenue_at_risk:,.0f} at risk)

## Headline comparison

| Approach | Recovery rate | Revenue recovered | Intervention cost | **Net revenue** | Actions taken |
|---|---|---|---|---|---|
| CONTROL (no action) | {summary['control']['recovery_rate']} | ₹{summary['control']['revenue_recovered']:,.0f} | ₹{summary['control']['intervention_cost']:,.0f} | ₹{summary['control']['net_revenue']:,.0f} | {summary['control']['actions_taken']} |
| RULE-BASED | {summary['rule_based']['recovery_rate']} | ₹{summary['rule_based']['revenue_recovered']:,.0f} | ₹{summary['rule_based']['intervention_cost']:,.0f} | ₹{summary['rule_based']['net_revenue']:,.0f} | {summary['rule_based']['actions_taken']} |
| **RECOVERAI** | {summary['recoverai']['recovery_rate']} | ₹{summary['recoverai']['revenue_recovered']:,.0f} | ₹{summary['recoverai']['intervention_cost']:,.0f} | **₹{summary['recoverai']['net_revenue']:,.0f}** | {summary['recoverai']['actions_taken']} |

**Incremental net revenue vs CONTROL: ₹{incremental_vs_control:,.0f}**
**Incremental net revenue vs RULE-BASED: ₹{incremental_vs_rule:,.0f}**

## Policy engine activity at this scale

- Overrode the optimizer's recommendation: {policy_overrides} times
- Blocked an action entirely: {policy_blocks} times
- Routed to human escalation: {escalations} times ({escalations/len(result)*100:.1f}% of all abandoned events)

## Recovery rate by scenario type

| Scenario | N | Rule-based rate | RecoverAI rate |
|---|---|---|---|
"""
    for scenario, r in scenario_rates.iterrows():
        report += f"| {scenario.replace('_',' ')} | {int(r['n'])} | {r['rule_based_rate']} | {r['recoverai_rate']} |\n"

    report += f"""
## Charts

- `chart_revenue_by_approach.png` — raw revenue recovered, three approaches
- `chart_net_revenue_by_approach.png` — net of intervention cost (the number that actually matters)
- `chart_recovery_rate_by_scenario.png` — where RecoverAI's edge over the simple rule comes from

## What this does and doesn't prove

- It demonstrates the full pipeline (model -> optimizer -> policy engine ->
  simulator) runs correctly and coherently at realistic transaction volume.
- It is a **controlled synthetic simulation**, not a production or
  real-merchant result — say this explicitly if asked, per the project's
  "no fake claims" rule.
- The comparison against rule-based is fair (same simulator, same ground
  truth, same test conditions) — the comparison against a *real* baseline
  human-tuned rule at an actual merchant would need real data, which this
  project deliberately does not claim to have.
"""

    with open(f"{RESULTS_DIR}/EXPERIMENT_RESULTS.md", "w", encoding="utf-8") as f:
        f.write(report)

    print(json.dumps(summary, indent=2))
    print(f"\nIncremental net revenue vs control: Rs.{incremental_vs_control:,.0f}")
    print(f"Incremental net revenue vs rule-based: Rs.{incremental_vs_rule:,.0f}")
    print(f"Policy overrides: {policy_overrides}, blocks: {policy_blocks}, escalations: {escalations}")
    print(f"\nWrote {RESULTS_DIR}/full_experiment.csv, EXPERIMENT_RESULTS.md, and 3 chart PNGs")


if __name__ == "__main__":
    main()
