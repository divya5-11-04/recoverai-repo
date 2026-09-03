# RecoverAI — Interview Prep

Answers grounded in what's actually in this repo — not aspirational
claims. Every number here traces to a file you can open live if asked.

---

## Self-scoring (be this honest with the panel, not just yourself)

| Dimension | Score /10 | Why |
|---|---|---|
| Problem quality | 8 | Real, well-scoped fintech problem; not a generic chatbot or dashboard |
| AI judgment | 7 | Expected-value optimization is genuine judgment, not just classification |
| ML quality | 6 | Simple, honest, well-calibrated — but a close LR/RF call, not a polished model |
| Product value | 7 | Clear revenue framing; net-revenue metric is the right one |
| Razorpay alignment | 6 | Mock-first design is right for a hackathon; real test-mode integration unverified |
| Engineering quality | 8 | Clean separation of concerns, no fake sophistication, everything tested |
| Reliability | 8 | Dashboard and Failure Lab both work with zero network dependency |
| Failure handling | 9 | 3 real scenarios, run against actual modules, not scripted |
| Security | 6 | Idempotency and key-handling are solid; no auth/rate-limiting layer exists |
| Differentiation | 7 | The permanent-failure escalation gap is a genuine, demonstrable edge |

**Don't inflate these live.** If asked for a self-score, give this table,
not a rounder, friendlier version of it.

---

## Q&A

### 1. Why is this AI? Why isn't this just rules?

The rule-based baseline is in the repo and it loses on exactly the case
that matters: permanent payment failures. It recovers **0%** of them
because no one thought to write a rule for "retry doesn't work here, but
escalation might." The ML model's probability, combined with a
scenario-aware expected-value calculation, recovers ~11% of that same
population — not because it's smarter in the abstract, but because it
weighs a costly-but-sometimes-worthwhile action (`HUMAN_ESCALATION`)
against a probability estimate a hand-written rule never computes. See
`results/chart_recovery_rate_by_scenario.png`.

### 2. Why is an LLM necessary?

Be honest: it isn't necessary for the *decision* — the optimizer and
policy engine make the actual call using the ML probability, not the
LLM's opinion. The LLM's job is narrower: turning a decision that's
already been made into a specific, contextual explanation and
customer-facing message. If asked to defend the LLM's necessity, don't
overclaim — say plainly that it's a communication layer with schema
validation and a deterministic fallback, not the decision-maker.

### 3. How do you prevent hallucination?

Three structural guards, all real:
- The LLM output is schema-validated (`llm_diagnosis.validate_diagnosis`)
  — `recommended_intervention` must be one of 5 fixed strings, confidence
  must be in [0,1], or the response is rejected outright.
- The LLM's recommendation is *never* executed directly — it passes
  through `policy_engine.evaluate_policy` like any other input, which can
  override or block it using only deterministic facts (payment status,
  retry count, fraud flag).
- If the LLM fails twice, a deterministic rule-based diagnosis is used
  instead, with confidence capped at 0.3 so it can't masquerade as a
  confident model output downstream.

### 4. How do you prevent duplicate payments?

Two independent layers, both tested:
- **Policy-level**: `IdempotencyStore` blocks `PAYMENT_RETRY_PROMPT` if a
  prior SUCCESS is on record for the transaction, regardless of what the
  optimizer recommends (rule R3).
- **Provider-level**: `MockPaymentProvider` resolves a repeated
  `idempotency_key` to the *same* order and *same* payment_id — verified
  directly in `tests/test_policy_and_payments.py::test_scenario3a`.

Show the Failure Lab's "Duplicate Recovery Event" scenario live — it
demonstrates both layers catching the same duplicate independently.

### 5. How do you calculate expected recovery?

```
recovery_probability = predicted_recovery_probability (ML model)
                        x effectiveness[scenario][intervention]
expected_value = recovery_probability x transaction_amount
                  - monetary_cost(intervention) - friction_penalty
```

The scenario-dependent effectiveness matrix is what stops the optimizer
from picking the "biggest" intervention every time — a payment retry
prompt is ~90% effective on a transient failure but only ~8% effective on
a permanently declined card, and the formula reflects that explicitly.
Full worked example in `results/INTERVENTION_OPTIMIZER.md`.

### 6. How do you measure actual revenue recovered?

The recovery simulator draws a fresh outcome from the dataset's
ground-truth recovery ceiling, scaled by the chosen intervention's
effectiveness — so a badly-matched intervention (e.g. retrying a
permanently declined card) genuinely fails in the simulation, not just in
theory. This produces real simulated revenue numbers
(`results/full_experiment.csv`), not a probability estimate presented as
revenue.

### 7. What are your false positives?

On the held-out test split: 211 false positives out of 475 actions taken
by the logistic regression model (44% of actions were "wasted" — acted on
a transaction that wasn't actually recoverable). This is a real,
documented cost, not hidden — see `models/EVALUATION.md`'s confusion
matrix. The intervention optimizer's cost-weighting is partly a response
to this: cheap interventions (REMINDER, ₹5) are used for the bulk of
uncertain cases precisely because a false positive there is nearly free,
while expensive ones (HUMAN_ESCALATION, ₹150) are reserved for cases
where the expected value still clears the cost even accounting for
uncertainty.

### 8. What happens when your model is wrong?

Nothing unsafe — the model only ever produces a probability that feeds
the optimizer, which is bounded by the policy engine regardless of the
probability's accuracy. A wrong-but-confident prediction can waste money
(act on something unrecoverable) but cannot cause a duplicate charge, an
unauthorized escalation past the fraud check, or an action against an
already-succeeded payment, because those are hard-blocked at the policy
layer independent of model confidence.

### 9. What happens when the payment provider is unavailable / times out?

Demonstrated live in the Failure Lab: status comes back `UNKNOWN`, policy
rule R4 blocks any retry (never assumes failure), and the case routes to
human escalation with the order left open, non-terminal, for
reconciliation once the provider confirms the true outcome.

### 10. Why would a merchant pay for this?

Net revenue recovered, not gross — ₹4,050,244 net vs a simple rule's
₹3,327,481 net across the same 5,936-event simulation, which is
the number that should matter to a merchant. Be ready for "that's
synthetic" — the honest answer is: yes, and the point of this build is to
prove the *mechanism* (expected-value judgment gated by a safety policy)
works coherently end to end, not to claim a specific dollar figure
transfers to any real merchant's traffic.

### 11. Why would Razorpay want this?

It's a layer on top of, not competing with, Razorpay's payment rails —
every recovered transaction is a transaction Razorpay processes that
otherwise wouldn't exist. The `PaymentProvider` abstraction is built so a
Razorpay-native version could ship as a checkout add-on, and the
mock-first design means the whole system works today without needing
production access, which lowers the bar for Razorpay to pilot it.

### 12. How would this scale?

Everything except the LLM call is cheap: the model is logistic
regression (microseconds), the optimizer is a closed-form calculation
per transaction, and the policy engine is a fixed rule chain. The LLM
call is the one genuinely expensive step — at real merchant volume you'd
batch or cache diagnoses, and likely only call the LLM for the subset of
cases requiring human escalation or customer-facing messaging, not every
event.

### 13. What is the biggest limitation?

Pick one and mean it — don't hedge across all five. The strongest honest
answer: **the model and the full-scale experiment were validated on
synthetic data with hand-authored correlations, not real transaction
data.** The mechanism is sound; whether these specific probabilities and
effectiveness numbers hold on real merchant traffic is untested and
untestable without that data.

### 14. What would you build next?

The customer-facing checkout/reminder surface (this build is 100%
backend), a real Razorpay test-mode run end to end (the integration code
exists but has never executed against the live API), and replacing the
hand-set effectiveness matrix with one learned from real intervention
outcomes once that data exists.

---

## Top 3 reasons a panel might reject this — and what to say

### 1. "This is synthetic data — how do I know it means anything?"
**Answer:** Point at `data/DATASET_CARD.md` — the correlations are
hand-authored and documented (transient vs permanent failure rates,
retry friction, fraud negative controls), not randomly generated, so the
*mechanism* being tested is real even though the specific numbers are
illustrative. Then pivot immediately to the model's held-out test metrics
(`models/EVALUATION.md`) as the actual evidence the approach works, not
the full-scale revenue figure.

### 2. "Your policy engine only has 8 rules — that feels thin for a fintech system."
**Answer:** Agree, don't defend it as complete. Say: these 8 map directly
to the red-team scenarios in the brief (duplicate charge, ambiguous
provider state, retry limits, fraud, high-value/low-confidence) — it's a
minimum viable safety layer proven against the specific failure modes
that matter most, not a claim of production-grade completeness. The
architecture (a single `evaluate_policy` choke point everything must pass
through) is what scales; the rule count is what you'd grow over time.

### 3. "RecoverAI costs 12x more to run than the simple rule — is the ML even worth it?"
**Answer:** Don't dodge this, lead with it. Net revenue is still ahead by
~₹723K at this scale specifically because the extra cost buys recovery on
a segment (permanent failures) the rule ignores completely. If pushed
further: this is a real, disclosed trade-off, and a production system
would tune the escalation threshold per merchant based on their actual
cost-per-escalation, not use a fixed number.

---

## If asked something you didn't prepare for

Don't improvise a number. Say what's actually in the repo, point to the
file, and say plainly if something wasn't tested (the real Razorpay call,
the real Anthropic call) rather than implying it was. The panel will
trust a well-documented "here's exactly what we didn't get to" far more
than a confident answer that doesn't hold up to one follow-up question.
