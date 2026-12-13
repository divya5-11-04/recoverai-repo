"""
RecoverAI — Deterministic Policy Engine
==========================================

This is the layer the project spec is most insistent about: the LLM/ML
side can RECOMMEND an intervention, but only this deterministic,
rule-based engine can AUTHORIZE it. No probabilistic component -- ML
model, LLM diagnosis, or intervention optimizer -- has the authority to
execute a financial action on its own.

Every rule here is:
  - explicit (a plain IF/THEN, no learned weights)
  - independently testable
  - logged with its own pass/fail result, so the audit trail can show
    exactly which rule (if any) blocked or overrode a recommendation

Rules implemented (mirrors the project's policy engine spec):

  R1  retry_count >= 2                          -> block PAYMENT_RETRY_PROMPT
  R2  payment_status == SUCCESS                 -> block ALL actions (nothing to recover)
  R3  idempotency store shows a prior SUCCESS
      for this transaction_id                   -> block PAYMENT_RETRY_PROMPT (hard duplicate-charge guard)
  R4  provider_status == UNKNOWN                -> do not assume FAILED; block retry, do not treat as recoverable failure
  R5  amount > HIGH_VALUE_THRESHOLD
      AND confidence < ESCALATION_CONFIDENCE    -> force HUMAN_ESCALATION regardless of optimizer's pick
  R6  duplicate_risk flag True                  -> block the action entirely
  R7  recovery_probability < MIN_ACTION_THRESHOLD -> force NO_ACTION (not worth the friction/cost)
  R8  is_fraud_flagged                          -> force NO_ACTION (hard, non-overridable)

Rules are evaluated in order; R8 and R2 are absolute (cannot be overridden
by anything downstream). Where a rule blocks the optimizer's chosen
intervention without a full override (e.g. R1 blocking retry), the engine
falls back to the next-best candidate from the original ranked list rather
than jumping straight to NO_ACTION -- this keeps the system from being
needlessly conservative.
"""

from __future__ import annotations
import json
from dataclasses import dataclass, field
from typing import Optional


HIGH_VALUE_THRESHOLD = 10_000.0     # rupees
ESCALATION_CONFIDENCE = 0.90        # below this, high-value cases must escalate
MIN_ACTION_THRESHOLD = 0.05         # below this recovery probability, don't bother acting


@dataclass
class PolicyRuleResult:
    rule: str
    triggered: bool
    detail: str


@dataclass
class PolicyDecision:
    transaction_id: str
    requested_intervention: str
    final_intervention: str
    overridden: bool
    blocked: bool
    rule_trace: list[PolicyRuleResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "transaction_id": self.transaction_id,
            "requested_intervention": self.requested_intervention,
            "final_intervention": self.final_intervention,
            "overridden": self.overridden,
            "blocked": self.blocked,
            "rule_trace": [r.__dict__ for r in self.rule_trace],
        }


class IdempotencyStore:
    """
    Tracks the terminal outcome of any payment action already taken for a
    transaction_id. This is consulted by R3 as a hard duplicate-charge
    guard, independent of (in addition to) whatever idempotency the
    PaymentProvider itself enforces -- defense in depth per the project's
    idempotency requirement.
    """

    def __init__(self):
        self._store: dict[str, str] = {}   # transaction_id -> terminal status

    def record(self, transaction_id: str, status: str) -> None:
        if status in ("SUCCESS", "FAILED"):
            self._store[transaction_id] = status

    def has_prior_success(self, transaction_id: str) -> bool:
        return self._store.get(transaction_id) == "SUCCESS"

    def has_any_terminal_record(self, transaction_id: str) -> bool:
        return transaction_id in self._store


def evaluate_policy(
    transaction_id: str,
    payment_status: str,
    retry_count: int,
    amount: float,
    recovery_probability: float,
    is_fraud_flagged: bool,
    candidates_ranked: list[str],       # e.g. ["HUMAN_ESCALATION", "REMINDER", "NO_ACTION", ...]
    idempotency_store: IdempotencyStore,
    provider_status: Optional[str] = None,   # "SUCCESS"/"FAILED"/"UNKNOWN"/None
    duplicate_risk: bool = False,
) -> PolicyDecision:
    requested = candidates_ranked[0] if candidates_ranked else "NO_ACTION"
    trace: list[PolicyRuleResult] = []

    def blocked_decision(final: str, overridden: bool, blocked: bool) -> PolicyDecision:
        return PolicyDecision(
            transaction_id=transaction_id, requested_intervention=requested,
            final_intervention=final, overridden=overridden, blocked=blocked,
            rule_trace=trace,
        )

    # --- R8: fraud flag, absolute, checked first ---
    r8 = is_fraud_flagged
    trace.append(PolicyRuleResult("R8_fraud_flag", r8,
                 "customer is fraud-flagged -> NO_ACTION, non-overridable"))
    if r8:
        return blocked_decision("NO_ACTION", overridden=(requested != "NO_ACTION"), blocked=True)

    # --- R2: already succeeded, absolute ---
    r2 = payment_status == "SUCCESS"
    trace.append(PolicyRuleResult("R2_already_success", r2,
                 "payment_status is already SUCCESS -> nothing to recover, block all actions"))
    if r2:
        return blocked_decision("NO_ACTION", overridden=(requested != "NO_ACTION"), blocked=True)

    # --- R6: explicit duplicate-risk flag from upstream systems ---
    r6 = duplicate_risk
    trace.append(PolicyRuleResult("R6_duplicate_risk_flag", r6,
                 "upstream duplicate-risk flag set -> block action"))
    if r6:
        return blocked_decision("NO_ACTION", overridden=(requested != "NO_ACTION"), blocked=True)

    # --- Build the working candidate list, then apply conditional rules ---
    working = list(candidates_ranked) if candidates_ranked else ["NO_ACTION"]
    if "NO_ACTION" not in working:
        working.append("NO_ACTION")   # NO_ACTION is always a valid fallback

    # --- R1: too many retries already -> retry prompt is off the table ---
    r1 = retry_count >= 2 and "PAYMENT_RETRY_PROMPT" in working
    trace.append(PolicyRuleResult("R1_retry_limit", r1,
                 f"retry_count={retry_count} >= 2 -> PAYMENT_RETRY_PROMPT not permitted"))
    if r1:
        working = [c for c in working if c != "PAYMENT_RETRY_PROMPT"]

    # --- R3: idempotency store shows this transaction already succeeded ---
    r3 = idempotency_store.has_prior_success(transaction_id) and "PAYMENT_RETRY_PROMPT" in working
    trace.append(PolicyRuleResult("R3_idempotency_prior_success", r3,
                 "idempotency store shows a prior SUCCESS for this transaction -> "
                 "PAYMENT_RETRY_PROMPT blocked to prevent duplicate charge"))
    if r3:
        working = [c for c in working if c != "PAYMENT_RETRY_PROMPT"]

    # --- R4: provider returned UNKNOWN -> never treat as a confirmed failure ---
    r4 = provider_status == "UNKNOWN" and "PAYMENT_RETRY_PROMPT" in working
    trace.append(PolicyRuleResult("R4_unknown_provider_status", r4,
                 "provider_status is UNKNOWN (e.g. timeout) -> do not assume failure, "
                 "PAYMENT_RETRY_PROMPT blocked pending reconciliation"))
    if r4:
        working = [c for c in working if c != "PAYMENT_RETRY_PROMPT"]
        if "HUMAN_ESCALATION" not in working:
            working.insert(0, "HUMAN_ESCALATION")  # ambiguous state -> prefer human review

    # --- R7: recovery probability too low to justify any action ---
    r7 = recovery_probability < MIN_ACTION_THRESHOLD
    trace.append(PolicyRuleResult("R7_below_action_threshold", r7,
                 f"recovery_probability={recovery_probability:.3f} < {MIN_ACTION_THRESHOLD} "
                 "-> not worth acting on"))
    if r7:
        return blocked_decision("NO_ACTION", overridden=(requested != "NO_ACTION"), blocked=True)

    # --- R5: high value + low confidence -> force escalation ---
    r5 = amount > HIGH_VALUE_THRESHOLD and recovery_probability < ESCALATION_CONFIDENCE
    trace.append(PolicyRuleResult("R5_high_value_low_confidence", r5,
                 f"amount={amount:.2f} > {HIGH_VALUE_THRESHOLD} and "
                 f"recovery_probability={recovery_probability:.3f} < {ESCALATION_CONFIDENCE} "
                 "-> force HUMAN_ESCALATION"))
    if r5:
        return blocked_decision("HUMAN_ESCALATION",
                                 overridden=(requested != "HUMAN_ESCALATION"), blocked=False)

    final = working[0] if working else "NO_ACTION"
    overridden = final != requested
    return blocked_decision(final, overridden=overridden, blocked=False)


# ----------------------------------------------------------------------
# Batch application over Day 3's intervention_decisions.csv
# ----------------------------------------------------------------------

def main():
    import pandas as pd

    decisions = pd.read_csv("results/intervention_decisions.csv")

    store = IdempotencyStore()
    rows_out = []
    n_overridden = 0
    n_blocked = 0

    for _, row in decisions.iterrows():
        # candidates_ranked: we only have the single chosen intervention
        # from Day 3's optimizer in this CSV; treat it as the top
        # candidate and NO_ACTION as the fallback. (In the live system,
        # the optimizer would pass its full ranked list here.)
        candidates_ranked = [row["recoverai_intervention"], "NO_ACTION"]

        decision = evaluate_policy(
            transaction_id=row["transaction_id"],
            payment_status=row["payment_status"],
            retry_count=0,   # not present in this CSV; default conservatively
            amount=row["amount"],
            recovery_probability=row["predicted_recovery_probability"],
            is_fraud_flagged=False,   # already filtered upstream in Day 3's data
            candidates_ranked=candidates_ranked,
            idempotency_store=store,
            provider_status=None,
            duplicate_risk=False,
        )

        if decision.overridden:
            n_overridden += 1
        if decision.blocked:
            n_blocked += 1

        rows_out.append({
            "transaction_id": row["transaction_id"],
            "requested_intervention": decision.requested_intervention,
            "final_intervention": decision.final_intervention,
            "overridden": decision.overridden,
            "blocked": decision.blocked,
            "rule_trace": json.dumps([r.__dict__ for r in decision.rule_trace]),
        })

    out = pd.DataFrame(rows_out)
    out.to_csv("results/policy_checked_decisions.csv", index=False)

    print(f"Processed {len(out)} decisions.")
    print(f"Overridden by policy: {n_overridden}")
    print(f"Blocked entirely: {n_blocked}")
    print("Wrote results/policy_checked_decisions.csv")


if __name__ == "__main__":
    main()
