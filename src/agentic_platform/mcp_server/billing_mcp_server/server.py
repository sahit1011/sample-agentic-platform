"""MCP server exposing one read-only tool, get_invoice, over streamable HTTP.

Every request must carry the end user's Cognito access token; the SDK's bearer middleware checks
it with CognitoUserTokenVerifier and the tool reads the verified caller from the request context.
The customer whose invoice is fetched always comes from that token, never from the model.
"""

import logging
import os
import time
from urllib.parse import urlparse

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.settings import AuthSettings
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import AnyHttpUrl
from starlette.requests import Request
from starlette.responses import JSONResponse

from agentic_platform.core.middleware.auth.token_verifier import CognitoTokenVerifier
from agentic_platform.mcp_server.billing_mcp_server.auth import (
    CognitoUserAccessToken,
    CognitoUserTokenVerifier,
    resolve_customer_id,
)
from agentic_platform.mcp_server.billing_mcp_server.billing_client import BillingClient, BillingError, build_http_client
from agentic_platform.mcp_server.billing_mcp_server.models import Invoice

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# The mcp-server Helm chart's container port and probe path (k8s/helm/charts/mcp-server/values.yaml:
# service.targetPort, mcp.healthCheck.path).
MCP_HTTP_PORT = 8080
HEALTH_PATH = "/health"

REQUIRED_ENV = ("BILLING_API_BASE_URL", "BILLING_API_TOKEN", "COGNITO_USER_CLIENT_ID", "COGNITO_USER_POOL_ID",
                "AWS_DEFAULT_REGION")


class BillingMCPServer:
    """MCP server for reading the signed-in customer's invoices."""

    def __init__(self, billing: BillingClient, token_verifier: CognitoUserTokenVerifier, issuer_url: str,
                 name: str = "billing"):
        """
        Args:
            billing: the read-only billing API client.
            token_verifier: decides who the caller is from their bearer token.
            issuer_url: the Cognito user pool issuer the tokens come from.
            name: name of the MCP server.
        """
        self.billing = billing
        self.mcp = FastMCP(
            name,
            token_verifier=token_verifier,
            # resource_server_url=None: no OAuth protected-resource metadata routes; the platform's
            # clients already hold a Cognito token.
            auth=AuthSettings(issuer_url=AnyHttpUrl(issuer_url), resource_server_url=None),
            host="0.0.0.0",  # nosec B104 - binding to all interfaces within the container is intended
            port=MCP_HTTP_PORT,
            # Required for per-request identity: in stateful mode the server task of a session is
            # started by its first request and keeps that request's auth context, so a later request
            # on the same session would run as the first caller. Stateless starts one per request.
            stateless_http=True,
        )
        self._register_routes()
        self._register_tools()

    def _register_routes(self):
        @self.mcp.custom_route(HEALTH_PATH, methods=["GET"])
        async def health(request: Request) -> JSONResponse:
            return JSONResponse({"status": "healthy"})

    def _register_tools(self):
        @self.mcp.tool(
            annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True,
                                        openWorldHint=False),
            structured_output=True,
        )
        async def get_invoice(invoice_id: str) -> Invoice:
            """Get one invoice of the signed-in customer.

            Takes only an invoice id. Returns invoices that belong to the signed-in customer; any
            other id reads as not found.

            Args:
                invoice_id: the invoice id, letters, digits, '_' or '-'.
            """
            access_token = get_access_token()
            if not isinstance(access_token, CognitoUserAccessToken):
                # The route is wrapped by the SDK's RequireAuthMiddleware, so this means the auth
                # wiring is broken: refuse rather than guess a customer.
                raise ToolError("unauthenticated")
            customer_id = resolve_customer_id(access_token)
            started = time.monotonic()
            try:
                invoice = await self.billing.get_invoice(customer_id, invoice_id)
            except BillingError as e:
                _audit(access_token.subject, customer_id, e.code, started)
                raise ToolError(e.code) from e
            _audit(access_token.subject, customer_id, "ok", started)
            return invoice

    def get_server(self) -> FastMCP:
        """Return the configured MCP server."""
        return self.mcp


def _audit(subject: str, customer_id: str, outcome: str, started: float) -> None:
    # Never the token, headers or bodies.
    logger.info("get_invoice subject=%s customer=%s outcome=%s latency_ms=%d",
                subject, customer_id, outcome, (time.monotonic() - started) * 1000)


def create_server_from_env() -> BillingMCPServer:
    """Build the server from the environment, failing on the first missing or invalid setting."""
    for variable in REQUIRED_ENV:
        if not os.getenv(variable):
            raise ValueError(f"{variable} environment variable must be set")
    base_url = os.environ["BILLING_API_BASE_URL"]
    parsed = urlparse(base_url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"BILLING_API_BASE_URL must be an absolute https URL, got {base_url!r}")

    region = os.environ["AWS_DEFAULT_REGION"]
    user_pool_id = os.environ["COGNITO_USER_POOL_ID"]
    # CognitoTokenVerifier builds its JWKS URL from these same two variables.
    issuer_url = f"https://cognito-idp.{region}.amazonaws.com/{user_pool_id}"
    verifier = CognitoUserTokenVerifier(CognitoTokenVerifier(), os.environ["COGNITO_USER_CLIENT_ID"])
    billing = BillingClient(build_http_client(base_url, os.environ["BILLING_API_TOKEN"]))
    return BillingMCPServer(billing, verifier, issuer_url)


if __name__ == "__main__":
    # HTTP only: the tool needs the caller's bearer token, which stdio cannot carry.
    server = create_server_from_env()
    logger.info("Starting billing MCP server with streamable-http transport")
    server.get_server().run(transport="streamable-http")
