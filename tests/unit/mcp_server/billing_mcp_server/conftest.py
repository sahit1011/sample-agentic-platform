"""Fixtures for the billing MCP server tests (fakes live in fakes.py)."""

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from agentic_platform.core.middleware.auth.token_verifier import CognitoTokenVerifier
from agentic_platform.mcp_server.billing_mcp_server.auth import CognitoUserTokenVerifier
from tests.unit.mcp_server.billing_mcp_server.fakes import (
    BILLING_API_TOKEN,
    BILLING_BASE_URL,
    CUSTOMER_A,
    CUSTOMER_B,
    USER_CLIENT_ID,
    FakeBillingApi,
    StubJwksClient,
    TokenMinter,
    fake_invoice,
)


@pytest.fixture
def billing_api() -> FakeBillingApi:
    api = FakeBillingApi()
    api.invoices[(CUSTOMER_A, "inv_a1")] = fake_invoice("inv_a1", CUSTOMER_A)
    api.invoices[(CUSTOMER_B, "inv_b1")] = fake_invoice("inv_b1", CUSTOMER_B)
    return api


@pytest.fixture
def billing_http_client(billing_api):
    """The billing http client the server builds, with the network swapped for the fake API."""
    from agentic_platform.mcp_server.billing_mcp_server.billing_client import build_http_client

    client = build_http_client(BILLING_BASE_URL, BILLING_API_TOKEN, transport=httpx.MockTransport(billing_api.handle))
    yield client


@pytest.fixture(scope="session")
def token_minter() -> TokenMinter:
    return TokenMinter(
        private_key=rsa.generate_private_key(public_exponent=65537, key_size=2048),
        other_key=rsa.generate_private_key(public_exponent=65537, key_size=2048),
    )


@pytest.fixture
def cognito_verifier(token_minter) -> CognitoTokenVerifier:
    verifier = CognitoTokenVerifier()
    verifier.jwks_client = StubJwksClient(token_minter.private_key.public_key())
    return verifier


@pytest.fixture
def user_token_verifier(cognito_verifier) -> CognitoUserTokenVerifier:
    return CognitoUserTokenVerifier(cognito_verifier, USER_CLIENT_ID)
