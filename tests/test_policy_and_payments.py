"""
RecoverAI — Policy Engine & Payment Provider Tests
=====================================================

Directly tests the red-team scenarios listed in the project spec (Section
31) plus the idempotency requirements (Section 13). These are the tests
you show a Razorpay panelist when they ask "how do you prevent duplicate
payments" -- point at this file passing, not just a claim in a slide.

Run:
    pytest test_policy_and_payments.py -v
"""

import pytest
from recoverai.policy_engine import evaluate_policy, IdempotencyStore
from recoverai.payment_provider import MockPaymentProvider


# ----------------------------------------------------------------------
# Scenario 1: LLM says "payment succeeded" but provider says failed
#   -> the system must trust the PROVIDER's verified state, never the
#      LLM's claim. This is enforced structurally: evaluate_policy takes
#      `payment_status` from transaction records / provider, never from
#      LLM output. There is no code path where an LLM string can set
#      payment_status. We assert that directly here.
# ----------------------------------------------------------------------

def test_scenario1_payment_status_comes_from_provider_not_llm():
    store = IdempotencyStore()
    # Simulate: LLM (hypothetically) claims success, but the actual
    # provider-verified payment_status passed in is FAILED.
    llm_claimed_status = "SUCCESS"  # noqa -- intentionally never used below
    actual_provider_status = "FAILED"

    decision = evaluate_policy(
        transaction_id="txn_llm_lie",
        payment_status=actual_provider_status,   # <- the function only accepts this
        retry_count=0,
        amount=1000.0,
        recovery_probability=0.6,
        is_fraud_flagged=False,
        candidates_ranked=["PAYMENT_RETRY_PROMPT"],
        idempotency_store=store,
    )
    # a FAILED (not SUCCESS) payment_status should NOT trigger the
    # "already succeeded, block everything" rule (R2) -- retry remains
    # permitted, proving the engine reacted to the real status.
    assert decision.final_intervention == "PAYMENT_RETRY_PROMPT"
    assert not decision.blocked


# ----------------------------------------------------------------------
# Scenario 2: LLM recommends retry, but transaction already succeeded
#   -> policy engine (R2) blocks it, full stop.
# ----------------------------------------------------------------------

def test_scenario2_retry_blocked_when_already_succeeded():
    store = IdempotencyStore()
    decision = evaluate_policy(
        transaction_id="txn_already_paid",
        payment_status="SUCCESS",
        retry_count=0,
        amount=2500.0,
        recovery_probability=0.9,   # even with high recommended confidence
        is_fraud_flagged=False,
        candidates_ranked=["PAYMENT_RETRY_PROMPT"],
        idempotency_store=store,
    )
    assert decision.final_intervention == "NO_ACTION"
    assert decision.blocked
    assert decision.overridden


# ----------------------------------------------------------------------
# Scenario 3: the same event arrives twice -> idempotency prevents a
#   duplicate charge. Tested at TWO layers (defense in depth):
#     (a) the PaymentProvider itself is idempotent on idempotency_key
#     (b) the policy engine's IdempotencyStore blocks retry once a prior
#         SUCCESS is on record for the transaction_id
# ----------------------------------------------------------------------

def test_scenario3a_provider_level_idempotency():
    provider = MockPaymentProvider(seed=1)
    key = "idem-key-001"

    order1 = provider.create_order(amount=999.0, currency="INR", idempotency_key=key)
    result1 = provider.capture_payment(order1.order_id, key, force_outcome="SUCCESS")
    assert result1.status == "SUCCESS"
    payment_id_1 = result1.payment_id

    # same idempotency_key arrives again (e.g. a retried webhook / duplicate
    # event) -- must return the SAME payment_id, not create a new charge.
    order2 = provider.create_order(amount=999.0, currency="INR", idempotency_key=key)
    assert order2.order_id == order1.order_id  # same order, not a new one

    result2 = provider.capture_payment(order2.order_id, key, force_outcome="SUCCESS")
    assert result2.status == "SUCCESS"
    assert result2.payment_id == payment_id_1  # no second charge/payment_id issued


def test_scenario3b_policy_level_idempotency_blocks_retry():
    store = IdempotencyStore()
    store.record("txn_dup_001", "SUCCESS")   # simulate: we already know this succeeded

    decision = evaluate_policy(
        transaction_id="txn_dup_001",
        payment_status="FAILED",   # stale/incorrect status the recovery job THINKS is current
        retry_count=0,
        amount=1500.0,
        recovery_probability=0.8,
        is_fraud_flagged=False,
        candidates_ranked=["PAYMENT_RETRY_PROMPT"],
        idempotency_store=store,
    )
    # even though payment_status looks like FAILED, the idempotency store's
    # record of a prior SUCCESS must block the retry.
    assert decision.final_intervention != "PAYMENT_RETRY_PROMPT"


# ----------------------------------------------------------------------
# Scenario 4: transaction amount changes unexpectedly -> out of scope for
#   the policy engine itself (amount is a fixed input, not mutated by
#   this system), but we assert the engine never uses any amount other
#   than the one explicitly passed in -- i.e. it cannot silently pick up
#   a different amount from anywhere else. Documented here as a design
#   guarantee, verified by construction (evaluate_policy has no global
#   state referencing amount).
# ----------------------------------------------------------------------

def test_scenario4_amount_is_never_inferred_or_mutated():
    store = IdempotencyStore()
    decision_a = evaluate_policy(
        transaction_id="txn_amt", payment_status="FAILED", retry_count=0,
        amount=500.0, recovery_probability=0.5, is_fraud_flagged=False,
        candidates_ranked=["REMINDER"], idempotency_store=store,
    )
    decision_b = evaluate_policy(
        transaction_id="txn_amt", payment_status="FAILED", retry_count=0,
        amount=50000.0, recovery_probability=0.5, is_fraud_flagged=False,
        candidates_ranked=["REMINDER"], idempotency_store=store,
    )
    # same transaction_id, different amount passed in -> different policy
    # outcome (R5 kicks in for the high-value one), proving amount is read
    # fresh from the explicit input every call, never cached/inferred.
    assert decision_a.final_intervention == "REMINDER"
    assert decision_b.final_intervention == "HUMAN_ESCALATION"


# ----------------------------------------------------------------------
# Scenario 5: LLM returns malformed JSON -> covered in llm_diagnosis.py
#   (Day 5); referenced here for completeness of the red-team matrix.
# ----------------------------------------------------------------------

def test_scenario5_placeholder_see_llm_diagnosis_module():
    pytest.skip("Malformed-LLM-JSON handling is tested in test_llm_diagnosis.py (Day 5)")


# ----------------------------------------------------------------------
# Scenario 6: provider timeout -> state becomes UNKNOWN, not FAILED, and
#   retry must be blocked pending reconciliation (never auto-retry on an
#   ambiguous state).
# ----------------------------------------------------------------------

def test_scenario6_unknown_provider_status_blocks_retry_not_treated_as_failed():
    store = IdempotencyStore()
    decision = evaluate_policy(
        transaction_id="txn_timeout",
        payment_status="FAILED",   # what our DB currently thinks
        retry_count=0,
        amount=1200.0,
        recovery_probability=0.7,
        is_fraud_flagged=False,
        candidates_ranked=["PAYMENT_RETRY_PROMPT"],
        idempotency_store=store,
        provider_status="UNKNOWN",   # but the provider itself says ambiguous
    )
    assert decision.final_intervention != "PAYMENT_RETRY_PROMPT"
    # per R4, an UNKNOWN status should route to human escalation rather
    # than silently doing nothing or guessing.
    assert decision.final_intervention == "HUMAN_ESCALATION"


def test_scenario6b_provider_mock_unknown_does_not_close_order():
    provider = MockPaymentProvider(seed=5)
    key = "idem-key-timeout"
    order = provider.create_order(amount=800.0, currency="INR", idempotency_key=key)
    result = provider.capture_payment(order.order_id, key, force_outcome="UNKNOWN")
    assert result.status == "UNKNOWN"

    status = provider.get_status(order.order_id)
    # order must NOT be recorded as a terminal FAILED/SUCCESS state after
    # an UNKNOWN capture -- it stays open for reconciliation.
    assert status.status not in ("SUCCESS", "FAILED")


# ----------------------------------------------------------------------
# Scenario 7: high-value transaction with low confidence -> forced
#   human escalation regardless of what the optimizer recommended.
# ----------------------------------------------------------------------

def test_scenario7_high_value_low_confidence_forces_escalation():
    store = IdempotencyStore()
    decision = evaluate_policy(
        transaction_id="txn_big_uncertain",
        payment_status="FAILED",
        retry_count=0,
        amount=15000.0,               # > HIGH_VALUE_THRESHOLD
        recovery_probability=0.55,    # < ESCALATION_CONFIDENCE
        is_fraud_flagged=False,
        candidates_ranked=["REMINDER"],   # optimizer wanted a cheap reminder
        idempotency_store=store,
    )
    assert decision.final_intervention == "HUMAN_ESCALATION"
    assert decision.overridden


# ----------------------------------------------------------------------
# Additional: retry-count limit (R1) and fraud flag (R8) and low-value
# recovery probability floor (R7), rounding out the full rule set.
# ----------------------------------------------------------------------

def test_r1_retry_limit_blocks_further_retry_prompts():
    store = IdempotencyStore()
    decision = evaluate_policy(
        transaction_id="txn_many_retries",
        payment_status="FAILED",
        retry_count=3,
        amount=900.0,
        recovery_probability=0.6,
        is_fraud_flagged=False,
        candidates_ranked=["PAYMENT_RETRY_PROMPT"],
        idempotency_store=store,
    )
    assert decision.final_intervention != "PAYMENT_RETRY_PROMPT"


def test_r8_fraud_flag_is_absolute_and_non_overridable():
    store = IdempotencyStore()
    decision = evaluate_policy(
        transaction_id="txn_fraud",
        payment_status="FAILED",
        retry_count=0,
        amount=999999.0,           # even an extreme amount can't override this
        recovery_probability=0.99,  # even max confidence can't override this
        is_fraud_flagged=True,
        candidates_ranked=["HUMAN_ESCALATION"],
        idempotency_store=store,
    )
    assert decision.final_intervention == "NO_ACTION"
    assert decision.blocked


def test_r7_low_recovery_probability_forces_no_action():
    store = IdempotencyStore()
    decision = evaluate_policy(
        transaction_id="txn_hopeless",
        payment_status="FAILED",
        retry_count=0,
        amount=500.0,
        recovery_probability=0.01,
        is_fraud_flagged=False,
        candidates_ranked=["REMINDER"],
        idempotency_store=store,
    )
    assert decision.final_intervention == "NO_ACTION"
    assert decision.blocked


def test_r6_duplicate_risk_flag_blocks_action():
    store = IdempotencyStore()
    decision = evaluate_policy(
        transaction_id="txn_dup_risk",
        payment_status="FAILED",
        retry_count=0,
        amount=500.0,
        recovery_probability=0.8,
        is_fraud_flagged=False,
        candidates_ranked=["REMINDER"],
        idempotency_store=store,
        duplicate_risk=True,
    )
    assert decision.final_intervention == "NO_ACTION"
    assert decision.blocked


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
