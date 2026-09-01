# RecoverAI — Full-Scale Experiment Results (Day 6)

## Methodology note (read first)

This experiment runs the trained recovery model across **all 5,936
abandoned/failed events** in the full 12,000-event
synthetic dataset. Roughly 70% of these events are from the same period the
model was trained on (`transactions_train.csv`), so this run's numbers are
a **business-scale simulation**, not a second unbiased model evaluation --
the leakage-free performance numbers are in `models/EVALUATION.md` (test
split only). Use this report to answer "what happens at realistic volume,"
and Day 2's report to answer "does the model actually work."

## Population

- Total events in dataset: 12,000
- Already successful (no recovery needed): 6,064 (₹11,600,149)
- Abandoned/failed (recovery-eligible): 5,936 (₹12,211,016 at risk)

## Headline comparison

| Approach | Recovery rate | Revenue recovered | Intervention cost | **Net revenue** | Actions taken |
|---|---|---|---|---|---|
| CONTROL (no action) | 0.0 | ₹0 | ₹0 | ₹0 | 0 |
| RULE-BASED | 0.2847 | ₹3,341,817 | ₹14,336 | ₹3,327,481 | 3535 |
| **RECOVERAI** | 0.3487 | ₹4,228,172 | ₹177,929 | **₹4,050,244** | 5678 |

**Incremental net revenue vs CONTROL: ₹4,050,244**
**Incremental net revenue vs RULE-BASED: ₹722,763**

## Policy engine activity at this scale

- Overrode the optimizer's recommendation: 415 times
- Blocked an action entirely: 242 times
- Routed to human escalation: 951 times (16.0% of all abandoned events)

## Recovery rate by scenario type

| Scenario | N | Rule-based rate | RecoverAI rate |
|---|---|---|---|
| abandoned checkout | 3342 | 0.2783 | 0.3345 |
| permanent failure | 1417 | 0.0 | 0.1136 |
| transient failure | 1177 | 0.6457 | 0.672 |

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
