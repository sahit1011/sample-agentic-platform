"""Fakes for the billing MCP server tests.

Every invoice here is a PLACEHOLDER fake made up for the tests: no real billing API exists, so
its contract (paths, fields) is the PROPOSED one in the server, not a recorded response.
Tokens are signed in-test with a throwaway RSA key; the real CognitoTokenVerifier decodes them
with only its JWKS lookup replaced.
"""

import json
import time
from dataclasses import dataclass, field

import httpx
import jwt


USER_CLIENT_ID = "test-user-client"
M2M_CLIENT_ID = "test-m2m-client"
BILLING_BASE_URL = "https://billing.test.invalid/api"
BILLING_API_TOKEN = "billing-credential-for-tests-only"

CUSTOMER_A = "user-a-sub"
CUSTOMER_B = "user-b-sub"


def fake_invoice(invoice_id: str, customer_id: str, **overrides) -> dict:
    """A PLACEHOLDER upstream invoice body in the PROPOSED billing contract."""
    body = {
        "invoice_id": invoice_id,
        "customer_id": customer_id,
        "status": "open",
        "currency": "USD",
        "total_amount": "120.50",
        "issued_at": "2026-11-01T00:00:00Z",
        "due_at": "2026-12-01T00:00:00Z",
        "line_items": [{"description": "Plan", "quantity": "1", "amount": "120.50"}],
        "payment_method": "visa-4242",
        "internal_notes": "not for the model",
    }
    body.update(overrides)
    return body


@dataclass
class FakeBillingApi:
    """PLACEHOLDER billing API behind an httpx.MockTransport: records every request it gets."""

    invoices: dict = field(default_factory=dict)  # (customer_id, invoice_id) -> body
    requests: list = field(default_factory=list)
    responder: object = None  # optional override: request -> httpx.Response

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.responder is not None:
            return self.responder(request)
        parts = request.url.path.split("/")
        # /api/v1/customers/{customer}/invoices/{invoice}
        key = (parts[-3], parts[-1])
        if key not in self.invoices:
            return httpx.Response(404, json={"message": "not found"})
        return httpx.Response(200, content=json.dumps(self.invoices[key]).encode())


@dataclass
class TokenMinter:
    private_key: object
    other_key: object

    def mint(self, *, sub: str = CUSTOMER_A, token_use: str = "access", client_id: str | None = USER_CLIENT_ID,
             expires_in: int = 3600, signed_by_other_key: bool = False, extra: dict | None = None) -> str:
        now = int(time.time())
        claims = {"sub": sub, "token_use": token_use, "iat": now, "exp": now + expires_in,
                  "scope": "openid profile email", "username": sub}
        if client_id is not None:
            claims["client_id"] = client_id
        claims.update(extra or {})
        key = self.other_key if signed_by_other_key else self.private_key
        return jwt.encode(claims, key, algorithm="RS256", headers={"kid": "test-kid"})


class StubSigningKey:
    def __init__(self, key):
        self.key = key


class StubJwksClient:
    """Stands in for PyJWKClient (a network fetch); returns the test key's public half."""

    def __init__(self, public_key):
        self._public_key = public_key

    def get_signing_key_from_jwt(self, token):
        return StubSigningKey(self._public_key)
