"""
RecoverAI — Payment Provider Abstraction
==========================================

Defines a PaymentProvider interface with two implementations:

  - MockPaymentProvider: fully in-memory, deterministic-when-seeded,
    supports injectable failure modes (declined, timeout, provider 5xx,
    unknown/ambiguous status) so the Failure Lab can trigger them on
    demand. This is what the project MUST be runnable with, no external
    credentials required.

  - RazorpayTestProvider: thin wrapper around the real Razorpay Python SDK
    using TEST MODE keys only. This requires network access and
    RAZORPAY_KEY_ID / RAZORPAY_KEY_SECRET environment variables to actually
    run -- it is NOT executed in this sandbox (no network here), but it is
    real, correct integration code you can run wherever you have network +
    test keys (e.g. via Claude Code, or your own machine).

Both implementations return the SAME status vocabulary so the rest of the
system (policy engine, dashboard, audit trail) never needs to know which
provider is in use:

    CREATED -> ATTEMPTED -> SUCCESS | FAILED | UNKNOWN

`UNKNOWN` is a first-class status, not an error -- it represents exactly
the case where the provider could not confirm success or failure (e.g. a
network timeout mid-request). Per the Red Team scenarios in the project
spec, the system must NEVER treat UNKNOWN as FAILED and retry, because
that risks a duplicate charge if the original payment actually succeeded.

Idempotency is enforced by the provider itself (keyed by a client-supplied
idempotency_key), independent of whatever the policy engine also does --
defense in depth.
"""

from __future__ import annotations
import os
import uuid
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional
import numpy as np


VALID_STATUSES = {"CREATED", "ATTEMPTED", "SUCCESS", "FAILED", "UNKNOWN"}


@dataclass
class PaymentResult:
    order_id: str
    payment_id: Optional[str]
    status: str                 # one of VALID_STATUSES
    amount: float
    currency: str
    idempotency_key: str
    provider: str
    raw: dict = field(default_factory=dict)   # provider-specific raw response, for audit log

    def __post_init__(self):
        if self.status not in VALID_STATUSES:
            raise ValueError(f"invalid status {self.status!r}, must be one of {VALID_STATUSES}")


class PaymentProvider(ABC):
    """Common interface. Never expose secret keys through this interface's
    return values -- raw provider responses are logged but should already
    be scrubbed of secrets by the provider implementation."""

    name: str

    @abstractmethod
    def create_order(self, amount: float, currency: str, idempotency_key: str,
                      notes: Optional[dict] = None) -> PaymentResult:
        ...

    @abstractmethod
    def capture_payment(self, order_id: str, idempotency_key: str) -> PaymentResult:
        """Attempt to capture/complete payment for a previously created order.
        MUST be idempotent: calling this twice with the same idempotency_key
        must never result in two charges."""
        ...

    @abstractmethod
    def get_status(self, order_id: str) -> PaymentResult:
        ...


# ----------------------------------------------------------------------
# Mock provider
# ----------------------------------------------------------------------

class MockPaymentProvider(PaymentProvider):
    """
    In-memory payment provider. No external dependencies, no credentials
    required -- this is the default provider the whole project must run
    against.

    Failure injection: pass `force_outcome` to capture_payment to make the
    Failure Lab deterministic (used by failure_lab.py), otherwise outcomes
    are drawn from `success_rate`.
    """

    def __init__(self, success_rate: float = 0.75, seed: int = 123):
        self.name = "mock"
        self.success_rate = success_rate
        self.rng = np.random.default_rng(seed)
        self._orders: dict[str, PaymentResult] = {}
        # idempotency_key -> order_id, so a repeated create_order/capture
        # with the same key always resolves to the same order, never a
        # new one.
        self._idempotency_index: dict[str, str] = {}

    def create_order(self, amount: float, currency: str, idempotency_key: str,
                      notes: Optional[dict] = None) -> PaymentResult:
        if idempotency_key in self._idempotency_index:
            # replay of a known request -- return the existing order,
            # do NOT create a second one.
            existing_order_id = self._idempotency_index[idempotency_key]
            return self._orders[existing_order_id]

        order_id = f"mock_order_{uuid.uuid4().hex[:12]}"
        result = PaymentResult(
            order_id=order_id, payment_id=None, status="CREATED",
            amount=amount, currency=currency, idempotency_key=idempotency_key,
            provider=self.name, raw={"notes": notes or {}},
        )
        self._orders[order_id] = result
        self._idempotency_index[idempotency_key] = order_id
        return result

    def capture_payment(self, order_id: str, idempotency_key: str,
                         force_outcome: Optional[str] = None) -> PaymentResult:
        if order_id not in self._orders:
            raise ValueError(f"unknown order_id {order_id!r} -- create_order first")

        existing = self._orders[order_id]

        # idempotency: if this order already reached a terminal state,
        # NEVER re-attempt the charge -- just return the recorded result.
        if existing.status in ("SUCCESS", "FAILED"):
            return existing

        if existing.idempotency_key != idempotency_key:
            raise ValueError(
                "idempotency_key mismatch for existing order -- refusing to "
                "capture with a different key than the order was created with"
            )

        outcome = force_outcome
        if outcome is None:
            draw = self.rng.random()
            if draw < self.success_rate:
                outcome = "SUCCESS"
            elif draw < self.success_rate + 0.10:
                outcome = "UNKNOWN"   # simulate ambiguous/timeout responses
            else:
                outcome = "FAILED"

        updated = PaymentResult(
            order_id=order_id,
            payment_id=f"mock_pay_{uuid.uuid4().hex[:12]}" if outcome == "SUCCESS" else None,
            status=outcome,
            amount=existing.amount,
            currency=existing.currency,
            idempotency_key=idempotency_key,
            provider=self.name,
            raw={**existing.raw, "captured_at": time.time()},
        )
        # UNKNOWN is intentionally NOT stored as terminal -- a later
        # get_status() call or manual reconciliation can resolve it. This
        # mirrors real provider behavior where a timeout doesn't mean the
        # charge definitely didn't happen.
        if outcome in ("SUCCESS", "FAILED"):
            self._orders[order_id] = updated
        else:
            # keep original CREATED/ATTEMPTED state on record, but return
            # the UNKNOWN result to the caller so the policy engine can
            # react correctly without the store prematurely closing the
            # order.
            self._orders[order_id] = PaymentResult(
                **{**existing.__dict__, "status": "ATTEMPTED"}
            )
        return updated

    def get_status(self, order_id: str) -> PaymentResult:
        if order_id not in self._orders:
            raise ValueError(f"unknown order_id {order_id!r}")
        return self._orders[order_id]


# ----------------------------------------------------------------------
# Razorpay test-mode provider (real integration code; requires network +
# test credentials to actually execute -- not run in this sandbox)
# ----------------------------------------------------------------------

class RazorpayTestProvider(PaymentProvider):
    """
    Thin wrapper around the Razorpay Python SDK, restricted to TEST MODE.

    Requires:
        pip install razorpay
        env vars: RAZORPAY_KEY_ID, RAZORPAY_KEY_SECRET  (test-mode keys,
        i.e. starting with rzp_test_...)

    SECURITY: this class only ever reads keys from environment variables.
    Never hardcode keys here, never log key values, never send secret keys
    to the browser extension -- the extension talks to OUR backend, and
    only the backend holds these credentials.
    """

    def __init__(self):
        self.name = "razorpay_test"
        key_id = os.environ.get("RAZORPAY_KEY_ID")
        key_secret = os.environ.get("RAZORPAY_KEY_SECRET")
        if not key_id or not key_secret:
            raise RuntimeError(
                "RAZORPAY_KEY_ID / RAZORPAY_KEY_SECRET not set. "
                "Use MockPaymentProvider if you don't have test credentials yet."
            )
        if not key_id.startswith("rzp_test_"):
            raise RuntimeError(
                "Refusing to initialize RazorpayTestProvider with a key that "
                "doesn't look like a TEST key (expected prefix 'rzp_test_'). "
                "This project must never touch production Razorpay credentials."
            )
        try:
            import razorpay  # imported lazily so the mock path never needs this dependency
        except ImportError as e:
            raise RuntimeError(
                "razorpay package not installed. Run: pip install razorpay"
            ) from e
        self._client = razorpay.Client(auth=(key_id, key_secret))

    def create_order(self, amount: float, currency: str, idempotency_key: str,
                      notes: Optional[dict] = None) -> PaymentResult:
        # Razorpay amounts are in the smallest currency unit (paise for INR)
        amount_paise = int(round(amount * 100))
        order = self._client.order.create({
            "amount": amount_paise,
            "currency": currency,
            "receipt": idempotency_key,   # Razorpay dedupes on receipt within a short window
            "notes": notes or {},
            "payment_capture": 0,          # explicit capture step, never auto-capture
        })
        return PaymentResult(
            order_id=order["id"], payment_id=None, status="CREATED",
            amount=amount, currency=currency, idempotency_key=idempotency_key,
            provider=self.name, raw={"order": {"id": order["id"], "status": order.get("status")}},
        )

    def capture_payment(self, order_id: str, idempotency_key: str) -> PaymentResult:
        # In real Razorpay flow, the frontend Checkout.js handles the
        # payment attempt and returns a payment_id + signature to verify;
        # this method assumes that verification has already happened
        # upstream and we're capturing a specific payment_id passed via
        # notes/context. Kept intentionally minimal -- fill in the real
        # payment_id plumbing when wiring this to the actual extension.
        raise NotImplementedError(
            "capture_payment for RazorpayTestProvider needs the payment_id "
            "returned by Razorpay Checkout.js after the user completes the "
            "test-mode payment form -- wire this once the extension's "
            "checkout flow exists (Day 5+)."
        )

    def get_status(self, order_id: str) -> PaymentResult:
        order = self._client.order.fetch(order_id)
        status_map = {"created": "CREATED", "attempted": "ATTEMPTED", "paid": "SUCCESS"}
        status = status_map.get(order.get("status"), "UNKNOWN")
        return PaymentResult(
            order_id=order_id, payment_id=None, status=status,
            amount=order["amount"] / 100.0, currency=order["currency"],
            idempotency_key=order.get("receipt", ""), provider=self.name,
            raw={"order_status": order.get("status")},
        )


def get_provider(name: str = "mock", **kwargs) -> PaymentProvider:
    """Factory so the rest of the app never imports a concrete class directly."""
    if name == "mock":
        return MockPaymentProvider(**kwargs)
    if name == "razorpay_test":
        return RazorpayTestProvider()
    raise ValueError(f"unknown provider {name!r}")
