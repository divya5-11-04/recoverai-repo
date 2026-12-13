"""Runs the same scenario checks as test_policy_and_payments.py, but with
plain asserts instead of pytest, since pytest isn't installed in this
sandbox (no network to pip install). Use test_policy_and_payments.py with
real pytest wherever you have it available -- this file exists purely to
prove the logic works right now."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recoverai.policy_engine import evaluate_policy, IdempotencyStore
from recoverai.payment_provider import MockPaymentProvider

passed, failed = 0, 0

def check(name, condition):
    global passed, failed
    if condition:
        print(f"PASS: {name}")
        passed += 1
    else:
        print(f"FAIL: {name}")
        failed += 1

# Scenario 1
store = IdempotencyStore()
d = evaluate_policy("txn_llm_lie", "FAILED", 0, 1000.0, 0.6, False,
                     ["PAYMENT_RETRY_PROMPT"], store)
check("S1 payment_status from provider not LLM", d.final_intervention == "PAYMENT_RETRY_PROMPT" and not d.blocked)

# Scenario 2
store = IdempotencyStore()
d = evaluate_policy("txn_already_paid", "SUCCESS", 0, 2500.0, 0.9, False,
                     ["PAYMENT_RETRY_PROMPT"], store)
check("S2 retry blocked when already succeeded", d.final_intervention == "NO_ACTION" and d.blocked and d.overridden)

# Scenario 3a - provider-level idempotency
provider = MockPaymentProvider(seed=1)
key = "idem-key-001"
o1 = provider.create_order(999.0, "INR", key)
r1 = provider.capture_payment(o1.order_id, key, force_outcome="SUCCESS")
o2 = provider.create_order(999.0, "INR", key)
r2 = provider.capture_payment(o2.order_id, key, force_outcome="SUCCESS")
check("S3a provider-level idempotency (same order, no dup charge)",
      o2.order_id == o1.order_id and r2.payment_id == r1.payment_id)

# Scenario 3b - policy-level idempotency
store = IdempotencyStore()
store.record("txn_dup_001", "SUCCESS")
d = evaluate_policy("txn_dup_001", "FAILED", 0, 1500.0, 0.8, False,
                     ["PAYMENT_RETRY_PROMPT"], store)
check("S3b policy-level idempotency blocks retry after prior success", d.final_intervention != "PAYMENT_RETRY_PROMPT")

# Scenario 4 - amount never inferred/cached across calls
store = IdempotencyStore()
da = evaluate_policy("txn_amt", "FAILED", 0, 500.0, 0.5, False, ["REMINDER"], store)
db = evaluate_policy("txn_amt", "FAILED", 0, 50000.0, 0.5, False, ["REMINDER"], store)
check("S4 amount read fresh each call, not cached", da.final_intervention == "REMINDER" and db.final_intervention == "HUMAN_ESCALATION")

# Scenario 6 - UNKNOWN provider status
store = IdempotencyStore()
d = evaluate_policy("txn_timeout", "FAILED", 0, 1200.0, 0.7, False,
                     ["PAYMENT_RETRY_PROMPT"], store, provider_status="UNKNOWN")
check("S6 UNKNOWN status blocks retry, routes to escalation", d.final_intervention == "HUMAN_ESCALATION")

provider = MockPaymentProvider(seed=5)
key = "idem-key-timeout"
order = provider.create_order(800.0, "INR", key)
result = provider.capture_payment(order.order_id, key, force_outcome="UNKNOWN")
status = provider.get_status(order.order_id)
check("S6b UNKNOWN capture does not close order as terminal", status.status not in ("SUCCESS", "FAILED"))

# Scenario 7 - high value + low confidence forces escalation
store = IdempotencyStore()
d = evaluate_policy("txn_big_uncertain", "FAILED", 0, 15000.0, 0.55, False,
                     ["REMINDER"], store)
check("S7 high-value + low-confidence forces escalation", d.final_intervention == "HUMAN_ESCALATION" and d.overridden)

# R1 retry limit
store = IdempotencyStore()
d = evaluate_policy("txn_many_retries", "FAILED", 3, 900.0, 0.6, False,
                     ["PAYMENT_RETRY_PROMPT"], store)
check("R1 retry_count>=2 blocks further retry prompts", d.final_intervention != "PAYMENT_RETRY_PROMPT")

# R8 fraud flag absolute
store = IdempotencyStore()
d = evaluate_policy("txn_fraud", "FAILED", 0, 999999.0, 0.99, True,
                     ["HUMAN_ESCALATION"], store)
check("R8 fraud flag is absolute, non-overridable", d.final_intervention == "NO_ACTION" and d.blocked)

# R7 low recovery probability
store = IdempotencyStore()
d = evaluate_policy("txn_hopeless", "FAILED", 0, 500.0, 0.01, False,
                     ["REMINDER"], store)
check("R7 low recovery probability forces NO_ACTION", d.final_intervention == "NO_ACTION" and d.blocked)

# R6 duplicate risk flag
store = IdempotencyStore()
d = evaluate_policy("txn_dup_risk", "FAILED", 0, 500.0, 0.8, False,
                     ["REMINDER"], store, duplicate_risk=True)
check("R6 duplicate risk flag blocks action", d.final_intervention == "NO_ACTION" and d.blocked)

print(f"\n{passed} passed, {failed} failed")
if failed:
    raise SystemExit(1)
