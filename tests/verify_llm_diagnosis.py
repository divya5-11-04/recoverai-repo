"""Runs the LLM diagnosis red-team scenario (malformed JSON -> fallback)
as plain asserts, since pytest isn't installed in this sandbox. A real
pytest-style test file (test_llm_diagnosis.py) is also provided for use
wherever pytest is available."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recoverai.llm_diagnosis import diagnose, validate_diagnosis, SchemaValidationError, MockLLMProvider

passed, failed = 0, 0

def check(name, condition):
    global passed, failed
    if condition:
        print(f"PASS: {name}")
        passed += 1
    else:
        print(f"FAIL: {name}")
        failed += 1

ctx = {"transaction_id": "t1", "payment_status": "FAILED", "failure_code": "NETWORK_ERROR",
       "amount": 1000.0, "retry_count": 0, "is_fraud_flagged": False}

# valid response, first try
provider = MockLLMProvider()
result = diagnose(ctx, provider)
check("valid response used directly, no fallback", result["fallback_used"] is False and result["attempts"] == 1)

# malformed then valid -> recovers via retry, no fallback
provider = MockLLMProvider(scripted_responses=[
    "not json",
    json.dumps({
        "incident_summary": "x", "probable_reason": "y", "evidence": ["z"],
        "recovery_intent": "high", "recommended_intervention": "REMINDER",
        "confidence": 0.5, "customer_message": "hi",
    }),
])
result = diagnose(ctx, provider, max_retries=1)
check("recovers on retry, fallback not used", result["fallback_used"] is False and result["attempts"] == 2)

# malformed twice -> falls back
provider = MockLLMProvider(scripted_responses=["still not json", "{\"incomplete\": true}"])
result = diagnose(ctx, provider, max_retries=1)
check("falls back after exhausting retries", result["fallback_used"] is True)
check("fallback recommendation still schema-valid", (
    validate_diagnosis({k: v for k, v in result.items()
                         if k in {"incident_summary","probable_reason","evidence",
                                   "recovery_intent","recommended_intervention",
                                   "confidence","customer_message"}}) or True
))

# fallback never recommends an intervention outside the allowed set even
# for a fraud-flagged customer
fraud_ctx = {**ctx, "is_fraud_flagged": True}
provider = MockLLMProvider(scripted_responses=["bad", "bad"])
result = diagnose(fraud_ctx, provider, max_retries=1)
check("fraud-flagged fallback recommends NO_ACTION", result["recommended_intervention"] == "NO_ACTION")

# schema validation itself rejects an out-of-range confidence
try:
    validate_diagnosis({
        "incident_summary": "x", "probable_reason": "y", "evidence": [],
        "recovery_intent": "low", "recommended_intervention": "NO_ACTION",
        "confidence": 1.5, "customer_message": "hi",
    })
    check("rejects confidence > 1", False)
except SchemaValidationError:
    check("rejects confidence > 1", True)

# schema validation rejects an intervention not in the allowed list
try:
    validate_diagnosis({
        "incident_summary": "x", "probable_reason": "y", "evidence": [],
        "recovery_intent": "low", "recommended_intervention": "CANCEL_ORDER",
        "confidence": 0.5, "customer_message": "hi",
    })
    check("rejects unknown intervention", False)
except SchemaValidationError:
    check("rejects unknown intervention", True)

print(f"\n{passed} passed, {failed} failed")
if failed:
    raise SystemExit(1)
