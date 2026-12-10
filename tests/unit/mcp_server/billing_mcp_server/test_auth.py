import pytest

from agentic_platform.mcp_server.billing_mcp_server.auth import CognitoUserAccessToken, resolve_customer_id
from tests.unit.mcp_server.billing_mcp_server.fakes import CUSTOMER_A, M2M_CLIENT_ID, USER_CLIENT_ID


class TestUserTokenVerifier:
    @pytest.mark.asyncio
    async def test_accepts_a_user_access_token(self, user_token_verifier, token_minter):
        token = token_minter.mint(sub=CUSTOMER_A)

        access = await user_token_verifier.verify_token(token)

        assert isinstance(access, CognitoUserAccessToken)
        assert access.subject == CUSTOMER_A
        assert access.client_id == USER_CLIENT_ID
        assert access.scopes == ["openid", "profile", "email"]
        assert access.expires_at is not None

    @pytest.mark.parametrize("case, mint_kwargs", [
        ("expired", {"expires_in": -60}),
        ("wrong signature", {"signed_by_other_key": True}),
        ("id token", {"token_use": "id", "client_id": None, "extra": {"aud": USER_CLIENT_ID}}),
        ("m2m token", {"client_id": M2M_CLIENT_ID}),
        ("unknown client", {"client_id": "someone-else"}),
        ("no client id", {"client_id": None}),
        ("empty subject", {"sub": ""}),
    ])
    @pytest.mark.asyncio
    async def test_refuses(self, user_token_verifier, token_minter, case, mint_kwargs):
        token = token_minter.mint(**mint_kwargs)

        assert await user_token_verifier.verify_token(token) is None, case

    @pytest.mark.asyncio
    async def test_refuses_garbage(self, user_token_verifier):
        assert await user_token_verifier.verify_token("not-a-jwt") is None

    @pytest.mark.asyncio
    async def test_m2m_token_is_refused_even_with_a_service_id_header_claim(self, user_token_verifier, token_minter):
        # X-Service-ID is a header the platform's AuthMiddleware honours for M2M tokens; the billing
        # verifier never reads headers, and the token itself decides.
        token = token_minter.mint(client_id=M2M_CLIENT_ID, extra={"X-Service-ID": "jira-agent"})

        assert await user_token_verifier.verify_token(token) is None


class TestResolveCustomerId:
    def test_customer_is_the_cognito_subject(self):
        access = CognitoUserAccessToken(token="t", client_id=USER_CLIENT_ID, scopes=[], subject=CUSTOMER_A)

        assert resolve_customer_id(access) == CUSTOMER_A
