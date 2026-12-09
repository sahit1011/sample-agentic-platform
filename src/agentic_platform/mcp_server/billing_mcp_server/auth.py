"""Who is calling get_invoice, decided on this server from the caller's Cognito token.

Deliberately not the platform AuthMiddleware: that middleware injects a mock user when
ENVIRONMENT=local and is left out entirely when ENVIRONMENT=agentcore
(core/middleware/auth/auth_middleware.py, core/middleware/configure_middleware.py). A mis-set
variable on this pod would then hand out every customer's invoices. This verifier ignores
ENVIRONMENT, and accepts only end-user access tokens: M2M tokens carry no customer.
"""

import logging

import anyio
from fastapi import HTTPException
from mcp.server.auth.provider import AccessToken

from agentic_platform.core.middleware.auth.token_verifier import CognitoTokenVerifier

logger = logging.getLogger(__name__)

# Cognito marks access tokens with token_use=access; ID tokens (token_use=id) are not bearer
# credentials for an API.
ACCESS_TOKEN_USE = "access"


class CognitoUserAccessToken(AccessToken):
    """The SDK's access token plus the verified Cognito subject of the end user."""

    subject: str


class CognitoUserTokenVerifier:
    """mcp TokenVerifier: returns None for anything that is not a valid end-user access token,
    which the SDK's auth middleware answers with 401."""

    def __init__(self, cognito_verifier: CognitoTokenVerifier, user_client_id: str):
        self._cognito = cognito_verifier
        self._user_client_id = user_client_id

    async def verify_token(self, token: str) -> CognitoUserAccessToken | None:
        try:
            # validate_token is synchronous and may fetch the JWKS over the network.
            claims = await anyio.to_thread.run_sync(self._cognito.validate_token, token)
        except HTTPException:
            # CognitoTokenVerifier signals every invalid token this way (and logs the reason);
            # None is how the mcp TokenVerifier protocol says "not authenticated".
            return None
        if claims.get("token_use") != ACCESS_TOKEN_USE:
            logger.warning("refused a token that is not an access token")
            return None
        if claims.get("client_id") != self._user_client_id:
            logger.warning("refused a token from a client other than the user client")
            return None
        subject = claims.get("sub")
        if not isinstance(subject, str) or not subject:
            logger.warning("refused a token without a subject")
            return None
        return CognitoUserAccessToken(
            token=token,
            client_id=claims["client_id"],
            scopes=str(claims.get("scope", "")).split(),
            expires_at=claims.get("exp"),
            subject=subject,
        )


def resolve_customer_id(access_token: CognitoUserAccessToken) -> str:
    """The billing customer of the caller.

    For now the customer is the Cognito user (sub): nothing in the platform maps users to billing
    customers yet. If several users come to share one customer account, this is the one place to
    change (a customer claim added to the access token is the proposed production answer).
    """
    return access_token.subject
