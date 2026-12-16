# RecoverAI

**AI revenue-recovery system for the Razorpay AI Buildathon 2026 — Track 03: AI Revenue Recovery**

![Demo: merchant dashboard and the failure lab replaying three injected failures (synthetic simulation)](docs/media/demo.gif)

*Recorded from `results/dashboard.html` and `results/failure_lab.html` produced by `python -m recoverai all`.*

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

```mermaid
flowchart LR
    E[abandoned / failed checkout] --> M["recovery model<br/>P(recover)"]
    E --> D[LLM diagnosis<br/>schema-validated, mock fallback]
    M --> O["optimizer<br/>expected value per intervention"]
    D --> O
    O --> P{policy_engine<br/>rules R1-R8}
    P -- blocked / downgraded --> H[human escalation or no action]
    P -- allowed --> A[PaymentProvider<br/>idempotency key]
    A --> V[provider-confirmed status]
    V --> X[simulator + dashboard]
```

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
recoverai/                     the package; run any step with `python -m recoverai <step>`
  generate_dataset.py          synthetic 12k-event dataset + chronological split
  train_recovery_model.py      baselines + recovery-probability model
  intervention_optimizer.py    expected-value intervention optimizer + simulator
  policy_engine.py             deterministic safety rules (R1-R8)
  payment_provider.py          PaymentProvider interface (Mock + Razorpay test mode)
  llm_diagnosis.py             structured LLM diagnosis, schema validation, fallback
  build_dashboard_data.py      aggregates results into dashboard_data.json
  generate_dashboard_html.py   standalone merchant dashboard
  run_full_experiment.py       full-scale control / rule-based / RecoverAI comparison
  failure_lab.py               3 failure scenarios run end to end
  generate_failure_lab_html.py standalone Failure Lab page
  __main__.py                  step runner

tests/
  test_policy_and_payments.py   pytest suite: red-team scenarios 1,2,3,6,7 + R1/R6/R7/R8
  test_llm_diagnosis.py         pytest suite: malformed-JSON scenario 5 + schema validation
  verify_*.py                   same checks with plain asserts (no pytest needed to run)

data/            generated dataset + DATASET_CARD.md
models/          trained model + EVALUATION.md
results/         all reports, the dashboard, the Failure Lab, and every intermediate CSV

```

## Running it

Everything except two integrations runs offline with the mock providers. Those two are written against the real SDKs but have not been run against the live services:

- `RazorpayTestProvider` needs `RAZORPAY_KEY_ID` / `RAZORPAY_KEY_SECRET` (test-mode keys only) and `pip install razorpay`
- `AnthropicLLMProvider` needs `ANTHROPIC_API_KEY` and `pip install anthropic`

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest

python -m recoverai all          # dataset -> model -> optimizer -> policy -> dashboard -> experiment -> failure lab
python -m recoverai --list       # individual steps, e.g. `python -m recoverai train`
pytest -q                        # 18 tests (1 skipped without the anthropic SDK)
```

Run from the repository root; outputs go to `data/`, `models/` and `results/`.

**Reproducibility.** Data generation, logistic regression, the optimizer and the policy engine reproduce byte for byte. The random-forest rows in `models/EVALUATION.md` can move by about 0.005 between scikit-learn versions (checked with 1.10.0). The committed results come from the original run. The production model is logistic regression (ROC-AUC 0.788 on test), which is unaffected.

## Known limitations

1. **RecoverAI's higher cost.** It spends ~12x more on interventions than
   the simple rule at test scale, because it escalates permanent-failure
   cases the rule ignores entirely. Net revenue still wins, but lead with
   net revenue, not raw recovery rate.
2. **Model selection was close.** Logistic regression won on the
   validation split; random forest edges it out on some test cuts. LR is
   used in production for explainability (real coefficients you can show
   a judge), not because it's decisively better.
3. **Full-experiment leakage caveat.** The full-scale business run
   includes train-period events; the unbiased model metrics live in
   `models/EVALUATION.md` only.
4. **RazorpayTestProvider.capture_payment is a stub.** It documents
   exactly what's missing (the real `payment_id` from Checkout.js) rather
   than pretending to be complete.
5. **The extension / frontend checkout UI was out of scope for this
   build** — RecoverAI's backend logic (model, optimizer, policy engine,
   payment abstraction) is complete and tested; the customer-facing
   checkout surface would be the next thing built.
