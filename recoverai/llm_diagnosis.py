"""
RecoverAI — LLM Diagnosis
===========================

The LLM's ONLY job here is: given a transaction's context, produce a
structured, human-readable diagnosis and a *recommended* intervention with
a confidence score. It has zero authority to execute anything -- the
policy engine (Day 4) is the only thing that can authorize an action, and
it never trusts `recommended_intervention` blindly; it re-evaluates
against the deterministic rules regardless of what the LLM said.

Required JSON schema (per project spec):

    {
      "incident_summary": str,
      "probable_reason": str,
      "evidence": [str, ...],
      "recovery_intent": "low" | "medium" | "high",
      "recommended_intervention": one of INTERVENTIONS,
      "confidence": float in [0, 1],
      "customer_message": str
    }

Failure handling (mandatory, per spec section 11 and red-team scenario 5):

    1. Ask the LLM.
    2. If the response isn't valid JSON matching the schema -> retry once
       (LLMs occasionally wrap JSON in prose or markdown fences).
    3. If it still fails after the retry -> fall back to a deterministic,
       rule-based diagnosis (no LLM call at all). This fallback ALWAYS
       succeeds and is clearly marked `"fallback_used": true` in the
       output so the audit trail shows it happened.
    4. Never execute an unsafe action because of a malformed response --
       the fallback's recommended_intervention still has to pass through
       the policy engine like any other recommendation.

Provider abstraction: the LLM backend is configurable (per spec section
20, "do not hard-code the provider"). `AnthropicLLMProvider` is real,
correct integration code but requires network + `ANTHROPIC_API_KEY` to
actually run (not available in this sandbox). `MockLLMProvider` lets the
whole pipeline -- including the malformed-response fallback path -- be
fully tested without any network access, which is what `verify_llm_diagnosis.py`
and `test_llm_diagnosis.py` exercise.
"""

from __future__ import annotations
import os
import re
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


INTERVENTIONS = [
    "NO_ACTION", "REMINDER", "PAYMENT_RETRY_PROMPT",
    "INCENTIVE_RECOMMENDATION", "HUMAN_ESCALATION",
]
RECOVERY_INTENT_LEVELS = {"low", "medium", "high"}

REQUIRED_KEYS = {
    "incident_summary", "probable_reason", "evidence", "recovery_intent",
    "recommended_intervention", "confidence", "customer_message",
}


class SchemaValidationError(ValueError):
    pass


def validate_diagnosis(obj: dict) -> None:
    """Raises SchemaValidationError with a specific reason on any violation."""
    if not isinstance(obj, dict):
        raise SchemaValidationError("response is not a JSON object")

    missing = REQUIRED_KEYS - obj.keys()
    if missing:
        raise SchemaValidationError(f"missing required keys: {sorted(missing)}")

    if not isinstance(obj["incident_summary"], str) or not obj["incident_summary"].strip():
        raise SchemaValidationError("incident_summary must be a non-empty string")
    if not isinstance(obj["probable_reason"], str) or not obj["probable_reason"].strip():
        raise SchemaValidationError("probable_reason must be a non-empty string")
    if not isinstance(obj["evidence"], list) or not all(isinstance(e, str) for e in obj["evidence"]):
        raise SchemaValidationError("evidence must be a list of strings")
    if obj["recovery_intent"] not in RECOVERY_INTENT_LEVELS:
        raise SchemaValidationError(
            f"recovery_intent must be one of {RECOVERY_INTENT_LEVELS}, got {obj['recovery_intent']!r}"
        )
    if obj["recommended_intervention"] not in INTERVENTIONS:
        raise SchemaValidationError(
            f"recommended_intervention must be one of {INTERVENTIONS}, "
            f"got {obj['recommended_intervention']!r}"
        )
    conf = obj["confidence"]
    if not isinstance(conf, (int, float)) or not (0.0 <= float(conf) <= 1.0):
        raise SchemaValidationError(f"confidence must be a number in [0,1], got {conf!r}")
    if not isinstance(obj["customer_message"], str) or not obj["customer_message"].strip():
        raise SchemaValidationError("customer_message must be a non-empty string")


def try_parse_json(raw_text: str) -> dict:
    """
    LLMs frequently wrap JSON in markdown fences or add a sentence before
    it despite instructions. Try a strict parse first, then a best-effort
    extraction of the first {...} block before giving up.
    """
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError as e:
            raise SchemaValidationError(f"could not parse JSON even after extraction: {e}")
    raise SchemaValidationError("no JSON object found in response")


# ----------------------------------------------------------------------
# LLM provider abstraction
# ----------------------------------------------------------------------

class LLMProvider(ABC):
    name: str

    @abstractmethod
    def raw_diagnose(self, prompt: str) -> str:
        """Return the raw text response from the model -- NOT parsed/validated."""
        ...


class AnthropicLLMProvider(LLMProvider):
    """Real integration; requires network + ANTHROPIC_API_KEY. Not executed
    in this sandbox (no network), but this is correct, runnable code."""

    def __init__(self, model: str = "claude-sonnet-4-6"):
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY not set. Use MockLLMProvider for local "
                "development/testing without network access."
            )
        try:
            import anthropic
        except ImportError as e:
            raise RuntimeError("anthropic package not installed. Run: pip install anthropic") from e
        self.name = "anthropic"
        self.model = model
        self._client = anthropic.Anthropic(api_key=api_key)

    def raw_diagnose(self, prompt: str) -> str:
        response = self._client.messages.create(
            model=self.model,
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in response.content if block.type == "text")


class MockLLMProvider(LLMProvider):
    """
    For local development and testing without network access. Pass a list
    of canned responses via `scripted_responses`; each call to
    raw_diagnose() pops the next one. Lets tests deliberately script a
    malformed response followed by a valid one, etc.
    """

    def __init__(self, scripted_responses: Optional[list] = None):
        self.name = "mock"
        self._responses = list(scripted_responses or [])
        self._default_valid_response = json.dumps({
            "incident_summary": "Payment attempt failed with a transient network error.",
            "probable_reason": "Provider-side timeout during authorization.",
            "evidence": ["failure_code=NETWORK_ERROR", "latency_ms=4200"],
            "recovery_intent": "high",
            "recommended_intervention": "PAYMENT_RETRY_PROMPT",
            "confidence": 0.82,
            "customer_message": "Looks like a brief connection hiccup — want to try that payment again?",
        })

    def raw_diagnose(self, prompt: str) -> str:
        if self._responses:
            return self._responses.pop(0)
        return self._default_valid_response


def get_llm_provider(name: str = "mock", **kwargs) -> LLMProvider:
    if name == "mock":
        return MockLLMProvider(**kwargs)
    if name == "anthropic":
        return AnthropicLLMProvider(**kwargs)
    raise ValueError(f"unknown LLM provider {name!r}")


# ----------------------------------------------------------------------
# Prompt construction
# ----------------------------------------------------------------------

def build_prompt(transaction_context: dict) -> str:
    return f"""You are diagnosing a single abandoned/failed checkout event for a
revenue-recovery system. You may only use the facts given below -- never
invent a product, price, or payment status that isn't provided.

Transaction context:
{json.dumps(transaction_context, indent=2, default=str)}

Respond with ONLY a single JSON object (no prose, no markdown fences) with
exactly these keys:
  incident_summary: 1 sentence summary of what happened
  probable_reason: 1 sentence on the likely cause
  evidence: list of short strings citing specific fields from the context above
  recovery_intent: one of "low", "medium", "high"
  recommended_intervention: one of {INTERVENTIONS}
  confidence: number between 0 and 1
  customer_message: a short, friendly message to the customer (no discount
    promises unless recommended_intervention is INCENTIVE_RECOMMENDATION)
"""


# ----------------------------------------------------------------------
# Deterministic fallback (used when the LLM path fails entirely)
# ----------------------------------------------------------------------

def deterministic_fallback_diagnosis(transaction_context: dict) -> dict:
    """
    Mirrors the Day 3 rule-based intervention choice, but shaped as a full
    diagnosis object so downstream code (dashboard, audit trail) never
    needs to special-case "the LLM failed." Confidence is deliberately
    capped low (0.3) to reflect that this is a rule, not a model output --
    this matters because the intervention optimizer/policy engine treat
    confidence as a real signal (e.g. R5's escalation threshold).
    """
    transient = {"NETWORK_ERROR", "TIMEOUT", "PROVIDER_5XX", "OTP_TIMEOUT"}
    failure_code = transaction_context.get("failure_code")
    payment_status = transaction_context.get("payment_status")

    if transaction_context.get("is_fraud_flagged"):
        recommended = "NO_ACTION"
        reason = "Customer is fraud-flagged; no automated recovery action is appropriate."
        intent = "low"
    elif failure_code in transient:
        recommended = "PAYMENT_RETRY_PROMPT"
        reason = f"Failure code {failure_code} is typically transient."
        intent = "medium"
    elif payment_status == "ABANDONED_AT_CHECKOUT":
        recommended = "REMINDER"
        reason = "Checkout was abandoned before payment was attempted."
        intent = "medium"
    else:
        recommended = "NO_ACTION"
        reason = "No clear recoverable pattern detected by fallback rules."
        intent = "low"

    return {
        "incident_summary": f"Transaction ended in status {payment_status}.",
        "probable_reason": reason,
        "evidence": [f"payment_status={payment_status}", f"failure_code={failure_code}"],
        "recovery_intent": intent,
        "recommended_intervention": recommended,
        "confidence": 0.3,
        "customer_message": "We noticed an issue completing your order — happy to help if you'd like to try again.",
        "fallback_used": True,
        "fallback_reason": "LLM response invalid after retry; deterministic rule applied.",
    }


# ----------------------------------------------------------------------
# Main entry point: diagnose with retry + fallback
# ----------------------------------------------------------------------

def diagnose(transaction_context: dict, provider: LLMProvider, max_retries: int = 1) -> dict:
    prompt = build_prompt(transaction_context)
    last_error = None

    for attempt in range(max_retries + 1):
        try:
            raw = provider.raw_diagnose(prompt)
            parsed = try_parse_json(raw)
            validate_diagnosis(parsed)
            parsed["fallback_used"] = False
            parsed["attempts"] = attempt + 1
            return parsed
        except SchemaValidationError as e:
            last_error = str(e)
            continue

    fallback = deterministic_fallback_diagnosis(transaction_context)
    fallback["attempts"] = max_retries + 1
    fallback["last_llm_error"] = last_error
    return fallback


def main():
    # Demonstration: three cases -- a valid response, a malformed response
    # that recovers on retry, and a response that stays malformed and must
    # fall back.
    sample_context = {
        "transaction_id": "txn_demo_001",
        "payment_status": "FAILED",
        "failure_code": "NETWORK_ERROR",
        "amount": 1899.0,
        "retry_count": 0,
        "is_fraud_flagged": False,
    }

    print("=== Case 1: valid response first try ===")
    provider = MockLLMProvider()  # returns the default valid response
    result = diagnose(sample_context, provider)
    print(json.dumps(result, indent=2))

    print("\n=== Case 2: malformed first, valid on retry ===")
    provider = MockLLMProvider(scripted_responses=[
        "Sure! Here's my analysis: {incomplete json...",
        json.dumps({
            "incident_summary": "Checkout abandoned, likely price sensitivity.",
            "probable_reason": "No payment attempted within 40 minutes.",
            "evidence": ["payment_status=ABANDONED_AT_CHECKOUT"],
            "recovery_intent": "medium",
            "recommended_intervention": "INCENTIVE_RECOMMENDATION",
            "confidence": 0.61,
            "customer_message": "Still thinking it over? Here's 10% off to help you decide.",
        }),
    ])
    result = diagnose({**sample_context, "payment_status": "ABANDONED_AT_CHECKOUT",
                        "failure_code": None}, provider, max_retries=1)
    print(json.dumps(result, indent=2))

    print("\n=== Case 3: malformed twice, falls back to deterministic rule ===")
    provider = MockLLMProvider(scripted_responses=[
        "not json at all",
        json.dumps({"incident_summary": "missing most fields"}),  # still invalid: missing keys
    ])
    result = diagnose(sample_context, provider, max_retries=1)
    print(json.dumps(result, indent=2))
    assert result["fallback_used"] is True, "Case 3 should have fallen back"
    print("\nfallback correctly triggered after exhausting retries.")


if __name__ == "__main__":
    main()
