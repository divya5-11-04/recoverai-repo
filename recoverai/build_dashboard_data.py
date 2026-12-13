"""
RecoverAI — Dashboard Data Builder
====================================

Joins Day 3's intervention_decisions.csv with Day 4's
policy_checked_decisions.csv to produce a single dashboard_data.json
containing:

  - summary metrics (per project spec section 16): total transactions,
    revenue at risk, recoverable revenue, revenue recovered, recovery
    rate, incremental revenue, active recovery events by intervention
    type, human escalations, blocked unsafe actions
  - a transaction table with a per-row "why" drill-down: what happened,
    why it was considered recoverable, what alternatives existed, what
    the optimizer recommended, what the policy engine allowed, what
    action was actually taken, and the outcome

This file is deliberately static (no backend needed to view it) so the
dashboard remains demoable even if the FastAPI backend isn't running --
matches the project's "demo reliability" priority.
"""

import json
import pandas as pd

RESULTS_DIR = "results"
OUT_PATH = f"{RESULTS_DIR}/dashboard_data.json"


def main():
    di = pd.read_csv(f"{RESULTS_DIR}/intervention_decisions.csv")
    pc = pd.read_csv(f"{RESULTS_DIR}/policy_checked_decisions.csv")

    df = di.merge(pc, on="transaction_id", how="left")

    total_transactions = len(df)
    revenue_at_risk = float(df["amount"].sum())

    # "recoverable revenue" = revenue on events RecoverAI's own pipeline
    # judged worth acting on pre-policy (i.e. optimizer didn't pick NO_ACTION)
    recoverable_mask = df["recoverai_intervention"] != "NO_ACTION"
    recoverable_revenue = float(df.loc[recoverable_mask, "amount"].sum())

    revenue_recovered = float(df["recoverai_revenue_sim"].sum())
    recovery_rate = float(df["recoverai_recovered_sim"].mean())

    control_revenue = float(df["control_revenue_sim"].sum())
    rule_based_revenue = float(df["rule_based_revenue_sim"].sum())
    incremental_vs_control = revenue_recovered - control_revenue
    incremental_vs_rule_based = revenue_recovered - rule_based_revenue

    # policy-final intervention mix (post-policy, i.e. what was ACTUALLY authorized)
    final_intervention_counts = df["final_intervention"].value_counts().to_dict()

    human_escalations = int((df["final_intervention"] == "HUMAN_ESCALATION").sum())
    blocked_unsafe_actions = int(df["blocked"].sum())
    overridden_by_policy = int(df["overridden"].sum())

    summary = {
        "total_transactions": total_transactions,
        "revenue_at_risk": round(revenue_at_risk, 2),
        "recoverable_revenue": round(recoverable_revenue, 2),
        "revenue_recovered": round(revenue_recovered, 2),
        "recovery_rate": round(recovery_rate, 4),
        "incremental_revenue_vs_control": round(incremental_vs_control, 2),
        "incremental_revenue_vs_rule_based": round(incremental_vs_rule_based, 2),
        "final_intervention_mix": final_intervention_counts,
        "human_escalations": human_escalations,
        "blocked_unsafe_actions": blocked_unsafe_actions,
        "overridden_by_policy": overridden_by_policy,
        "total_intervention_cost": round(float(df["recoverai_cost"].sum()), 2),
    }

    # ---- transaction table with drill-down ----
    transactions = []
    for _, row in df.iterrows():
        rule_trace = json.loads(row["rule_trace"]) if isinstance(row["rule_trace"], str) else []
        triggered_rules = [r["rule"] for r in rule_trace if r.get("triggered")]

        transactions.append({
            "transaction_id": row["transaction_id"],
            "amount": round(float(row["amount"]), 2),
            "what_happened": f"{row['payment_status']}"
                              + (f" ({row['failure_code']})" if pd.notna(row["failure_code"])
                                 and row["failure_code"] != "NOT_ATTEMPTED" else ""),
            "scenario": row["scenario"],
            "why_recoverable": f"predicted recovery probability {row['predicted_recovery_probability']:.2f} "
                                f"for a {row['scenario'].replace('_', ' ')} scenario",
            "optimizer_recommended": row["recoverai_intervention"],
            "optimizer_expected_value": round(float(row["recoverai_expected_value"]), 2),
            "policy_allowed": row["final_intervention"],
            "policy_overrode": bool(row["overridden"]),
            "policy_blocked": bool(row["blocked"]),
            "triggered_rules": triggered_rules,
            "action_taken": row["final_intervention"],
            "outcome_simulated": "RECOVERED" if row["recoverai_recovered_sim"] else "NOT_RECOVERED",
            "revenue_recovered": round(float(row["recoverai_revenue_sim"]), 2),
        })

    payload = {"summary": summary, "transactions": transactions}

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"\nWrote {OUT_PATH} with {len(transactions)} transaction rows")


if __name__ == "__main__":
    main()
