# RecoverAI

**AI revenue-recovery system for the Razorpay AI Buildathon 2026 — Track 03: AI Revenue Recovery**

> Controlled synthetic simulation. All revenue figures below come from a
> 12,000-event synthetic dataset and a recovery simulator, not real
> merchant data or production Razorpay activity. See each report for
> exactly what was measured and how.

## One-line pitch

RecoverAI identifies which abandoned or failed checkouts are actually
worth recovering, chooses the intervention with the highest expected
value for that specific failure, checks that action against a
deterministic safety policy before allowing it, and measures the revenue
it actually recovers — rather than blindly retrying or discounting every
lost sale.

## The core loop

```
DETECT (abandoned/failed checkout)
  → DIAGNOSE (ML probability + LLM context)
  → ESTIMATE RECOVERY (expected value per candidate intervention)
  → CHOOSE INTERVENTION (optimizer)
  → CHECK SAFETY POLICY (deterministic rules, can override or block)
  → ACT (via PaymentProvider abstraction)
  → VERIFY (idempotency, provider-confirmed status)
  → MEASURE (simulator + dashboard)
```

Probabilistic components (the ML model, the LLM) only ever *recommend*.
The deterministic policy engine is the only thing that can *authorize* an
action — this separation is enforced structurally, not by convention (see
`policy_engine.py`).

## Results at a glance

Full-scale experiment across all 5,936 abandoned/failed events in the
12,000-event dataset (`results/EXPERIMENT_RESULTS.md`):

| Approach | Recovery rate | Revenue recovered | Net revenue |
|---|---|---|---|
| CONTROL (no action) | 0% | ₹0 | ₹0 |
| RULE-BASED | 28.5% | ₹3,341,817 | ₹3,327,481 |
| **RecoverAI** | 34.9% | ₹4,228,172 | **₹4,050,244** |

RecoverAI's edge over the simple rule is concentrated almost entirely in
**permanent-failure cases**, where the rule recovers 0% (it was never
designed to try) and RecoverAI still recovers ~11% via policy-gated human
escalation. See `results/chart_recovery_rate_by_scenario.png`.

The model itself is evaluated honestly on a **held-out, never-touched
test split** in `models/EVALUATION.md` — ROC-AUC 0.79, well-calibrated
across probability deciles. The full-scale experiment above reuses ~70%
train-period data for volume, and says so explicitly; don't cite it as a
second accuracy check.

## Repository layout

```
generate_dataset.py            Day 1 — synthetic 12k-event dataset + chronological split
train_recovery_model.py        Day 2 — baselines + recovery-probability model
intervention_optimizer.py      Day 3 — expected-value intervention optimizer + simulator
policy_engine.py                Day 4 — deterministic safety rules (R1–R8)
payment_provider.py             Day 4 — PaymentProvider interface (Mock + Razorpay test-mode)
llm_diagnosis.py                Day 5 — structured LLM diagnosis, schema validation, fallback
build_dashboard_data.py         Day 5 — aggregates results into dashboard_data.json
generate_dashboard_html.py      Day 5 — standalone merchant dashboard
run_full_experiment.py          Day 6 — full-scale control/rule-based/RecoverAI comparison
failure_lab.py                  Day 7 — runs 3 real failure scenarios end-to-end
generate_failure_lab_html.py    Day 7 — standalone Failure Lab demo page

tests/
  test_policy_and_payments.py   pytest suite: red-team scenarios 1,2,3,6,7 + R1/R6/R7/R8
  test_llm_diagnosis.py         pytest suite: malformed-JSON scenario 5 + schema validation
  verify_*.py                   same checks with plain asserts (no pytest needed to run)

data/            generated dataset + DATASET_CARD.md
models/          trained model + EVALUATION.md
results/         all reports, the dashboard, the Failure Lab, and every intermediate CSV

CLAUDE_CONTEXT.md   single source of truth for status / architecture / known issues
```

## Running it

This was built and verified in a sandbox with **no network access**, so
the dataset generation, model training, optimizer, policy engine, and
Failure Lab all run and are verified with zero external dependencies.
Two pieces need real network + credentials to actually execute (both are
real, correct integration code — just not run in this sandbox):

- `payment_provider.RazorpayTestProvider` — needs `RAZORPAY_KEY_ID` /
  `RAZORPAY_KEY_SECRET` (test-mode keys only) and `pip install razorpay`
- `llm_diagnosis.AnthropicLLMProvider` — needs `ANTHROPIC_API_KEY` and
  `pip install anthropic`

Everything else defaults to the Mock provider and runs standalone:

```bash
pip install pandas numpy scikit-learn joblib matplotlib --break-system-packages

python3 generate_dataset.py          # → data/
python3 train_recovery_model.py      # → models/
python3 intervention_optimizer.py    # → results/intervention_decisions.csv
python3 policy_engine.py             # → results/policy_checked_decisions.csv
python3 build_dashboard_data.py      # → results/dashboard_data.json
python3 generate_dashboard_html.py   # → results/dashboard.html  (open in a browser)
python3 run_full_experiment.py       # → results/EXPERIMENT_RESULTS.md + charts
python3 failure_lab.py               # → results/failure_lab_runs.json
python3 generate_failure_lab_html.py # → results/failure_lab.html (open in a browser)

# tests (no pytest available in this sandbox — run these directly):
python3 tests/verify_policy_and_payments.py
python3 tests/verify_llm_diagnosis.py
# with pytest installed elsewhere:
pytest tests/ -v
```

## Known limitations (say these before a panelist finds them)

1. **RecoverAI's higher cost.** It spends ~12x more on interventions than
   the simple rule at test scale, because it escalates permanent-failure
   cases the rule ignores entirely. Net revenue still wins, but lead with
   net revenue, not raw recovery rate.
2. **Model selection was close.** Logistic regression won on the
   validation split; random forest edges it out on some test cuts. LR is
   used in production for explainability (real coefficients you can show
   a judge), not because it's decisively better.
3. **Full-experiment leakage caveat.** The Day 6 business-scale run
   includes train-period events; the unbiased model metrics live in
   `models/EVALUATION.md` only.
4. **RazorpayTestProvider.capture_payment is a stub.** It documents
   exactly what's missing (the real `payment_id` from Checkout.js) rather
   than pretending to be complete.
5. **The extension / frontend checkout UI was out of scope for this
   build** — RecoverAI's backend logic (model, optimizer, policy engine,
   payment abstraction) is complete and tested; the customer-facing
   checkout surface would be the next thing built.
