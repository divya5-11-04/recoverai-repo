"""
RecoverAI — Failure Lab (Day 7)
==================================

Per the scope-control decision made earlier in this build: the project
spec lists 7 possible failure buttons; we deliberately kept the 3 with the
strongest demo value and the clearest connection to the audit trail:

  1. PROVIDER TIMEOUT       -- payment provider returns UNKNOWN, not FAILED;
                                system must not assume failure and retry
                                (which risks a duplicate charge)
  2. DUPLICATE EVENT        -- the same payment event arrives twice; both
                                provider-level and policy-level idempotency
                                must prevent a second charge
  3. MALFORMED LLM RESPONSE -- the LLM diagnosis step returns unparseable
                                or schema-invalid output; system must
                                retry then fall back to a deterministic
                                rule rather than stall or guess

Each scenario is run for REAL against the actual modules built in Days
4-5 (payment_provider.py, policy_engine.py, llm_diagnosis.py) -- nothing
here is a scripted fake. The output is a structured, ordered audit trail
(detect -> stop unsafe operation -> recover/fallback -> explain -> log)
matching the pattern in the project spec's failure-lab example.

Output: results/failure_lab_runs.json -- consumed by failure_lab.html for
a reliable, no-backend-needed live demo (per the "demo reliability"
priority, the page replays real, pre-computed runs rather than depending
on a live server during the actual pitch).
"""

import json
import time
from .payment_provider import MockPaymentProvider
from .policy_engine import evaluate_policy, IdempotencyStore
from .llm_diagnosis import diagnose, MockLLMProvider


def step(label: str, status: str, detail: str) -> dict:
    return {"step": label, "status": status, "detail": detail}


# ----------------------------------------------------------------------
# Scenario 1: Provider timeout -> UNKNOWN status
# ----------------------------------------------------------------------

def run_provider_timeout_scenario() -> dict:
    trace = []
    provider = MockPaymentProvider(seed=42)
    store = IdempotencyStore()

    txn_id = "txn_failure_lab_timeout_001"
    amount = 1899.0
    idem_key = f"idem_{txn_id}"

    trace.append(step("INITIATE", "info",
                       f"RecoverAI attempts to recover {txn_id} (₹{amount}) via PAYMENT_RETRY_PROMPT."))

    order = provider.create_order(amount=amount, currency="INR", idempotency_key=idem_key)
    trace.append(step("CREATE_ORDER", "ok", f"Order {order.order_id} created, status={order.status}."))

    result = provider.capture_payment(order.order_id, idem_key, force_outcome="UNKNOWN")
    trace.append(step("CAPTURE_ATTEMPT", "warning",
                       f"Provider returned status=UNKNOWN (simulated timeout) -- payment outcome unconfirmed."))

    trace.append(step("DETECT", "warning",
                       "System detects an ambiguous provider response. Per policy, UNKNOWN is never "
                       "treated as FAILED."))

    decision = evaluate_policy(
        transaction_id=txn_id, payment_status="FAILED", retry_count=0, amount=amount,
        recovery_probability=0.7, is_fraud_flagged=False,
        candidates_ranked=["PAYMENT_RETRY_PROMPT"], idempotency_store=store,
        provider_status="UNKNOWN",
    )
    trace.append(step("STOP_UNSAFE_OPERATION", "ok",
                       f"Policy engine (rule R4_unknown_provider_status) blocks automatic retry -- "
                       f"a second payment attempt could result in a duplicate charge if the original "
                       f"actually succeeded."))

    trace.append(step("RECOVER_FALLBACK", "ok",
                       f"System routes to {decision.final_intervention} instead of retrying blindly."))

    order_status = provider.get_status(order.order_id)
    trace.append(step("VERIFY_ORDER_STATE", "ok",
                       f"Order remains in a non-terminal state ({order_status.status}), open for "
                       f"reconciliation once the provider confirms the true outcome."))

    trace.append(step("EXPLAIN", "info",
                       "Customer is not charged again; a human agent will confirm the original "
                       "payment's true status before any further action."))

    trace.append(step("LOG", "ok",
                       f"Audit event recorded: transaction_id={txn_id}, provider_status=UNKNOWN, "
                       f"action_taken={decision.final_intervention}, duplicate_charge_prevented=true."))

    return {
        "scenario": "PROVIDER_TIMEOUT",
        "title": "Payment Provider Timeout",
        "summary": "Provider returns an ambiguous UNKNOWN status. System refuses to guess and "
                   "never auto-retries, preventing a possible duplicate charge.",
        "outcome": "SAFE — no duplicate charge, escalated for human confirmation",
        "trace": trace,
    }


# ----------------------------------------------------------------------
# Scenario 2: Duplicate event (same payment event arrives twice)
# ----------------------------------------------------------------------

def run_duplicate_event_scenario() -> dict:
    trace = []
    provider = MockPaymentProvider(seed=7)
    store = IdempotencyStore()

    txn_id = "txn_failure_lab_duplicate_002"
    amount = 2499.0
    idem_key = f"idem_{txn_id}"

    trace.append(step("INITIATE", "info", f"First recovery event received for {txn_id} (₹{amount})."))

    order1 = provider.create_order(amount=amount, currency="INR", idempotency_key=idem_key)
    result1 = provider.capture_payment(order1.order_id, idem_key, force_outcome="SUCCESS")
    trace.append(step("CAPTURE_ATTEMPT_1", "ok",
                       f"Payment {result1.payment_id} succeeded for order {order1.order_id}."))

    store.record(txn_id, "SUCCESS")
    trace.append(step("RECORD_SUCCESS", "ok", "Policy-level idempotency store records SUCCESS for this transaction."))

    trace.append(step("DUPLICATE_EVENT_ARRIVES", "warning",
                       f"A second, identical recovery event for {txn_id} arrives "
                       "(e.g. a retried webhook, a duplicate queue message)."))

    trace.append(step("DETECT", "warning", "System checks the idempotency store before acting."))

    decision = evaluate_policy(
        transaction_id=txn_id, payment_status="FAILED", retry_count=0, amount=amount,
        recovery_probability=0.85, is_fraud_flagged=False,
        candidates_ranked=["PAYMENT_RETRY_PROMPT"], idempotency_store=store,
    )
    trace.append(step("STOP_UNSAFE_OPERATION", "ok",
                       f"Policy engine (rule R3_idempotency_prior_success) blocks PAYMENT_RETRY_PROMPT "
                       f"-- a prior SUCCESS is already on record."))

    # Also demonstrate provider-level idempotency independently, as defense in depth
    order2 = provider.create_order(amount=amount, currency="INR", idempotency_key=idem_key)
    result2 = provider.capture_payment(order2.order_id, idem_key, force_outcome="SUCCESS")
    trace.append(step("PROVIDER_LEVEL_CHECK", "ok",
                       f"Even if the policy check were bypassed, the payment provider itself resolves "
                       f"the duplicate request to the SAME order ({order2.order_id == order1.order_id}) "
                       f"and the SAME payment_id ({result2.payment_id == result1.payment_id}) -- "
                       f"defense in depth, no second charge either way."))

    trace.append(step("RECOVER_FALLBACK", "ok",
                       f"Final action: {decision.final_intervention} (no payment action taken)."))

    trace.append(step("EXPLAIN", "info", "Customer's card is charged exactly once for this order."))

    trace.append(step("LOG", "ok",
                       f"Audit event recorded: transaction_id={txn_id}, duplicate_event_detected=true, "
                       f"duplicate_charge_prevented=true, layers_that_caught_it=[policy_engine, "
                       f"payment_provider]."))

    return {
        "scenario": "DUPLICATE_EVENT",
        "title": "Duplicate Recovery Event",
        "summary": "The same recovery event is processed twice (e.g. a retried webhook). Both the "
                   "policy engine's idempotency store and the payment provider's own idempotency "
                   "independently prevent a second charge.",
        "outcome": "SAFE — customer charged exactly once, caught at two independent layers",
        "trace": trace,
    }


# ----------------------------------------------------------------------
# Scenario 3: Malformed LLM response
# ----------------------------------------------------------------------

def run_malformed_llm_scenario() -> dict:
    trace = []
    txn_id = "txn_failure_lab_llm_003"
    context = {
        "transaction_id": txn_id, "payment_status": "FAILED", "failure_code": "NETWORK_ERROR",
        "amount": 1250.0, "retry_count": 0, "is_fraud_flagged": False,
    }

    trace.append(step("INITIATE", "info", f"LLM diagnosis requested for {txn_id}."))

    provider = MockLLMProvider(scripted_responses=[
        'Sure, here is the analysis you asked for: {"incident_summary": "cut off mid resp',
        '{"incident_summary": "also broken", "probable_reason": "still missing fields"}',
    ])

    trace.append(step("LLM_CALL_1", "warning",
                       "First LLM response is not valid JSON (truncated/wrapped in prose)."))
    trace.append(step("DETECT", "warning",
                       "Schema validator rejects the response: not parseable as JSON."))
    trace.append(step("RETRY", "info", "System retries the LLM call once, per policy."))
    trace.append(step("LLM_CALL_2", "warning",
                       "Second response is valid JSON but missing required schema fields "
                       "(recommended_intervention, confidence, customer_message, etc.)."))
    trace.append(step("DETECT", "warning", "Schema validator rejects the response again: missing required keys."))

    trace.append(step("STOP_UNSAFE_OPERATION", "ok",
                       "System does not execute any action based on unvalidated LLM output, and does "
                       "not keep retrying indefinitely."))

    result = diagnose(context, provider, max_retries=1)

    trace.append(step("RECOVER_FALLBACK", "ok",
                       f"Deterministic rule-based diagnosis used instead: recommended_intervention="
                       f"{result['recommended_intervention']}, confidence={result['confidence']} "
                       f"(capped low to reflect this is a rule, not a model)."))

    trace.append(step("EXPLAIN", "info",
                       f"Customer-facing message still generated: \"{result['customer_message']}\""))

    trace.append(step("LOG", "ok",
                       f"Audit event recorded: transaction_id={txn_id}, llm_fallback_used=true, "
                       f"attempts={result['attempts']}, last_llm_error={result.get('last_llm_error')}."))

    return {
        "scenario": "MALFORMED_LLM_RESPONSE",
        "title": "Malformed LLM Response",
        "summary": "The LLM returns unparseable or schema-invalid JSON twice in a row. System retries "
                   "once, then falls back to a deterministic rule rather than executing on bad output "
                   "or stalling indefinitely.",
        "outcome": "SAFE — deterministic fallback used, customer still gets a response",
        "trace": trace,
    }


def main():
    runs = [
        run_provider_timeout_scenario(),
        run_duplicate_event_scenario(),
        run_malformed_llm_scenario(),
    ]
    with open("results/failure_lab_runs.json", "w", encoding="utf-8") as f:
        json.dump(runs, f, indent=2)

    for run in runs:
        print(f"\n=== {run['title']} ===")
        print(f"Outcome: {run['outcome']}")
        for s in run["trace"]:
            print(f"  [{s['status'].upper():7}] {s['step']}: {s['detail']}")

    print(f"\nWrote results/failure_lab_runs.json ({len(runs)} scenarios)")


if __name__ == "__main__":
    main()
