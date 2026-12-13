"""
RecoverAI — LLM Diagnosis Tests

Run: pytest test_llm_diagnosis.py -v
"""

import json
import pytest
from recoverai.llm_diagnosis import diagnose, validate_diagnosis, SchemaValidationError, MockLLMProvider

CTX = {"transaction_id": "t1", "payment_status": "FAILED", "failure_code": "NETWORK_ERROR",
       "amount": 1000.0, "retry_count": 0, "is_fraud_flagged": False}


def test_valid_response_used_directly():
    provider = MockLLMProvider()
    result = diagnose(CTX, provider)
    assert result["fallback_used"] is False
    assert result["attempts"] == 1


def test_recovers_on_retry_after_malformed_first_attempt():
    provider = MockLLMProvider(scripted_responses=[
        "not json",
        json.dumps({
            "incident_summary": "x", "probable_reason": "y", "evidence": ["z"],
            "recovery_intent": "high", "recommended_intervention": "REMINDER",
            "confidence": 0.5, "customer_message": "hi",
        }),
    ])
    result = diagnose(CTX, provider, max_retries=1)
    assert result["fallback_used"] is False
    assert result["attempts"] == 2


def test_scenario5_malformed_json_falls_back_after_retries_exhausted():
    """Project spec red-team Scenario 5: LLM returns malformed JSON."""
    provider = MockLLMProvider(scripted_responses=["still not json", '{"incomplete": true}'])
    result = diagnose(CTX, provider, max_retries=1)
    assert result["fallback_used"] is True
    # fallback output must still be schema-valid on the shared fields
    validate_diagnosis({k: v for k, v in result.items() if k in {
        "incident_summary", "probable_reason", "evidence", "recovery_intent",
        "recommended_intervention", "confidence", "customer_message",
    }})


def test_fraud_flagged_fallback_never_recommends_action():
    provider = MockLLMProvider(scripted_responses=["bad", "bad"])
    result = diagnose({**CTX, "is_fraud_flagged": True}, provider, max_retries=1)
    assert result["recommended_intervention"] == "NO_ACTION"


def test_schema_rejects_out_of_range_confidence():
    with pytest.raises(SchemaValidationError):
        validate_diagnosis({
            "incident_summary": "x", "probable_reason": "y", "evidence": [],
            "recovery_intent": "low", "recommended_intervention": "NO_ACTION",
            "confidence": 1.5, "customer_message": "hi",
        })


def test_schema_rejects_unknown_intervention():
    with pytest.raises(SchemaValidationError):
        validate_diagnosis({
            "incident_summary": "x", "probable_reason": "y", "evidence": [],
            "recovery_intent": "low", "recommended_intervention": "CANCEL_ORDER",
            "confidence": 0.5, "customer_message": "hi",
        })


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
