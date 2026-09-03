# CLAUDE_CONTEXT.md

Single source of truth for RecoverAI. Read this first if picking up the
project cold — it should answer "what's built, what works, what's next"
without needing to re-derive anything from chat history.

---

## PROJECT
RecoverAI — AI revenue-recovery system for checkout abandonment / failed payments.

## DEADLINE
September 5, 2026.

## TRACK
Razorpay AI Buildathon 2026 — Track 03: AI Revenue Recovery.

## CURRENT PHASE
Day 7 of 9 complete (Failure Lab). Days 8–9 (red-team prep, final polish,
submission) remain.

## CURRENT STATUS
Backend logic is complete, tested, and internally consistent end to end:
dataset → model → optimizer → policy engine → payment provider → LLM
diagnosis → dashboard → failure lab. No frontend/extension/checkout UI
exists — out of scope for this build (see LIMITATIONS).

## WORKING FEATURES (verified, not just written)
- Synthetic dataset generator, 12,000 events, chronological train/val/test
  split, documented realistic correlations (`generate_dataset.py`, `data/`)
- Recovery-probability model: logistic regression selected on validation
  PR-AUC, ROC-AUC 0.788 on held-out test, well-calibrated by decile
  (`train_recovery_model.py`, `models/EVALUATION.md`)
- Baselines (no-action, act-on-all, simple-rule) implemented and compared
  fairly against the ML model on the same splits
- Intervention optimizer: 5 interventions, scenario-aware effectiveness
  matrix, explicit cost/friction/risk, expected-value formula
  (`intervention_optimizer.py`)
- Recovery simulator producing actual simulated revenue-recovered numbers
- Deterministic policy engine: 8 rules (R1–R8), each independently logged;
  fraud-flag and already-succeeded rules are absolute/non-overridable
  (`policy_engine.py`)
- PaymentProvider abstraction: MockPaymentProvider fully working with
  provider-level idempotency and injectable failure modes; RazorpayTestProvider
  is real integration code, untested here (no network) — see LIMITATIONS
- LLM diagnosis: structured JSON schema, validation, retry, deterministic
  fallback; MockLLMProvider lets the whole path be tested without network;
  AnthropicLLMProvider is real code, untested here — see LIMITATIONS
- Dashboard: standalone HTML, embedded data, summary metrics + searchable
  transaction table with full per-row decision drill-down (`results/dashboard.html`)
- Full-scale experiment: control vs rule-based vs RecoverAI across all
  5,936 abandoned events in the 12k dataset, with charts
  (`run_full_experiment.py`, `results/EXPERIMENT_RESULTS.md`)
- Failure Lab: 3 real (not scripted-fake) scenarios — provider timeout,
  duplicate event, malformed LLM response — each run against the actual
  modules and replayed in a standalone HTML page (`failure_lab.py`,
  `results/failure_lab.html`)
- Test coverage: 12 policy/payment scenarios + 7 LLM-diagnosis scenarios,
  all passing (see `tests/`)

## BROKEN / INCOMPLETE FEATURES
- `RazorpayTestProvider.capture_payment` raises `NotImplementedError` —
  needs the real `payment_id` from Razorpay Checkout.js, which only
  exists once a real checkout UI is built. Documented in the code, not
  silently broken.
- No browser extension / storefront / checkout frontend exists.
- Real Razorpay test-mode and real Anthropic API calls have never
  actually executed (sandbox has no network) — code is written correctly
  but unverified against the live APIs.

## NEXT TASK
Day 8: red-team the project against the panel questions in the original
spec (Section 33) and this repo's own README "Known limitations" section;
fix anything genuinely fixable in the time remaining. Then Day 9:
submission only, no new features.

## TECH STACK
Python 3, pandas, numpy, scikit-learn, joblib, matplotlib. No framework
overhead (no LangChain/vector DB/microservices) — deliberate, per spec's
"no fake sophistication" rule.

## ARCHITECTURE
See README.md "core loop" diagram. Hard separation: ML/LLM recommend,
policy engine authorizes, PaymentProvider executes. No probabilistic
component can reach payment execution without passing through
`policy_engine.evaluate_policy`.

## DATASET
12,000 synthetic events, 3,388 customers, 6 merchants. Chronological
70/15/15 train/val/test split. Full schema and encoded relationships in
`data/DATASET_CARD.md`.

## ML MODEL
Logistic regression (scikit-learn), selected over random forest on
validation PR-AUC. Trained only on pre-decision features (leakage columns
explicitly excluded — see `train_recovery_model.py`). Test-set ROC-AUC
0.788, PR-AUC 0.691.

## LLM
Provider-agnostic (`llm_diagnosis.LLMProvider`). Configured for Anthropic
by default; swappable. Structured JSON output, schema-validated, one
retry, deterministic fallback (confidence capped at 0.3) if still invalid.

## POLICY ENGINE
8 explicit rules (`policy_engine.py`, R1–R8). Two are absolute
(non-overridable): fraud-flagged customers, already-succeeded payments.
Every decision produces a full rule-by-rule trace for the audit log.

## PAYMENT INTEGRATION
`PaymentProvider` interface. `MockPaymentProvider` (default, no
credentials needed) supports injectable outcomes and provider-level
idempotency. `RazorpayTestProvider` wraps the real Razorpay SDK,
test-mode keys only, refuses to initialize with a non-test key.

## ENVIRONMENT
Built in a sandbox with no network access. `RAZORPAY_KEY_ID` /
`RAZORPAY_KEY_SECRET` / `ANTHROPIC_API_KEY` are read from environment
variables when those providers are used; never hardcoded, never logged.

## KNOWN BUGS
None currently open in the tested code paths. See BROKEN/INCOMPLETE above
for scope gaps (not bugs — undone work).

## DEMO FLOW
1. Open `results/dashboard.html` — show revenue recovered, recovery rate,
   intervention mix, click a transaction row for the full decision trail.
2. Open `results/failure_lab.html` — trigger the 3 failure scenarios live.
3. Show `results/chart_recovery_rate_by_scenario.png` — the permanent-failure
   gap is the differentiation story.
4. Reference `models/EVALUATION.md` if asked how the model was validated
   (held-out test split, not the full-experiment numbers).

## EVALUATION RESULTS
- Model (held-out test, `models/EVALUATION.md`): ROC-AUC 0.788, PR-AUC 0.691
- Test-split simulation (`results/INTERVENTION_OPTIMIZER.md`): net revenue
  ₹537,811 vs control, ₹79,493 vs rule-based (865 events)
- Full-scale simulation (`results/EXPERIMENT_RESULTS.md`): net revenue
  ₹4,050,244 vs control, ₹722,763 vs rule-based (5,936 events)

## LAST VERIFIED COMMIT
No git repository initialized yet in this environment (sandbox has no
git remote / network). Initialize with `git init` and commit this tree
as the first commit before continuing work elsewhere.
