# RecoverAI — Intervention Optimizer & Recovery Simulator

## Expected value formula

```
recovery_probability = predicted_recovery_probability (Day 2 model)
                        x effectiveness[scenario][intervention]

expected_value = recovery_probability x transaction_amount
                  - monetary_cost(intervention, amount)
                  - friction_penalty(intervention, amount)
```

The optimizer evaluates all 5 interventions for every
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

## Simulated results on the test split (865 abandoned events)

| Approach | Recovered | Recovery rate | Revenue recovered | Actions taken | Intervention cost | Net revenue |
|---|---|---|---|---|---|---|
| CONTROL (no action) | 0 | 0.0 | ₹0 | 0 | ₹0 | ₹0 |
| RULE-BASED | 232 | 0.2682 | ₹460,305 | 488 | ₹1,987 | ₹458,318 |
| **RECOVERAI** | 287 | 0.3318 | ₹561,285 | 825 | ₹23,474 | ₹537,811 |

**Incremental revenue vs CONTROL: ₹561,285**
**Incremental revenue vs RULE-BASED: ₹100,980**

## RecoverAI's intervention mix (what it actually chose)

```json
{
  "REMINDER": 484,
  "PAYMENT_RETRY_PROMPT": 182,
  "HUMAN_ESCALATION": 123,
  "NO_ACTION": 40,
  "INCENTIVE_RECOMMENDATION": 36
}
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
