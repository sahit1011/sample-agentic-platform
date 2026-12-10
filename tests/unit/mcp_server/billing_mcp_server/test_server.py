"""End to end through the real MCP streamable-HTTP app: real auth middleware, real protocol,
real CognitoTokenVerifier (JWKS stubbed), PLACEHOLDER billing API behind an httpx.MockTransport."""

import asyncio
import logging
from contextlib import asynccontextmanager

import httpx
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from sse_starlette.sse import AppStatus

from agentic_platform.mcp_server.billing_mcp_server.billing_client import BillingClient
from agentic_platform.mcp_server.billing_mcp_server.server import BillingMCPServer, create_server_from_env
from tests.unit.mcp_server.billing_mcp_server.fakes import (
    BILLING_API_TOKEN,
    CUSTOMER_A,
    CUSTOMER_B,
    M2M_CLIENT_ID,
)

ISSUER_URL = "https://cognito-idp.us-east-1.amazonaws.com/test-pool-id"
MCP_BASE = "http://billing-mcp-server.test"


@pytest.fixture(autouse=True)
def fresh_sse_exit_event():
    # sse_starlette keeps one process-wide exit Event, bound to the event loop that first created
    # it; each pytest-asyncio test runs on a new loop, so let each test create its own.
    AppStatus.should_exit_event = None
    yield
    AppStatus.should_exit_event = None


@pytest.fixture
def server(billing_http_client, user_token_verifier) -> BillingMCPServer:
    return BillingMCPServer(BillingClient(billing_http_client), user_token_verifier, ISSUER_URL)


@asynccontextmanager
async def serving(server: BillingMCPServer):
    mcp = server.get_server()
    app = mcp.streamable_http_app()
    # ASGITransport does not run the app's lifespan, which is what starts the session manager.
    async with mcp.session_manager.run():
        yield app


@asynccontextmanager
async def mcp_session(app, token: str):
    headers = {"Authorization": f"Bearer {token}"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=MCP_BASE, headers=headers) as http:
        async with streamable_http_client(f"{MCP_BASE}/mcp", http_client=http) as (read, write, get_session_id):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session, get_session_id


async def call_get_invoice(app, token: str, invoice_id: str):
    async with mcp_session(app, token) as (session, _):
        return await session.call_tool("get_invoice", {"invoice_id": invoice_id})


def error_text(result) -> str:
    assert result.isError is True
    return result.content[0].text


async def raw_initialize(app, headers: dict) -> httpx.Response:
    body = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=MCP_BASE) as http:
        return await http.post("/mcp", json=body, headers={**headers, "Accept": "application/json, text/event-stream"})


class TestAuthentication:
    @pytest.mark.asyncio
    async def test_no_token_is_401_even_with_environment_local(self, server, monkeypatch):
        # The platform AuthMiddleware injects a mock user when ENVIRONMENT=local; this server must not.
        monkeypatch.setenv("ENVIRONMENT", "local")
        async with serving(server) as app:
            response = await raw_initialize(app, {})

        assert response.status_code == 401

    @pytest.mark.parametrize("mint_kwargs", [
        {"signed_by_other_key": True},
        {"client_id": M2M_CLIENT_ID},
        {"token_use": "id", "client_id": None},
        {"expires_in": -60},
    ])
    @pytest.mark.asyncio
    async def test_unacceptable_tokens_are_401(self, server, token_minter, mint_kwargs):
        async with serving(server) as app:
            response = await raw_initialize(app, {"Authorization": f"Bearer {token_minter.mint(**mint_kwargs)}"})

        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_health_needs_no_token(self, server):
        async with serving(server) as app:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=MCP_BASE) as http:
                response = await http.get("/health")

        assert response.status_code == 200
        assert response.json() == {"status": "healthy"}


class TestGetInvoice:
    @pytest.mark.asyncio
    async def test_own_invoice_is_returned_as_structured_data(self, server, token_minter, billing_api):
        async with serving(server) as app:
            result = await call_get_invoice(app, token_minter.mint(sub=CUSTOMER_A), "inv_a1")

        assert result.isError is False
        assert result.structuredContent["invoice_id"] == "inv_a1"
        assert result.structuredContent["total_amount"] == "120.50"
        assert "payment_method" not in result.structuredContent
        assert "internal_notes" not in result.content[0].text
        [request] = billing_api.requests
        assert request.url.path == f"/api/v1/customers/{CUSTOMER_A}/invoices/inv_a1"

    @pytest.mark.asyncio
    async def test_another_customers_invoice_reads_exactly_like_a_missing_one(self, server, token_minter, billing_api):
        token_a = token_minter.mint(sub=CUSTOMER_A)
        async with serving(server) as app:
            other = await call_get_invoice(app, token_a, "inv_b1")
            missing = await call_get_invoice(app, token_a, "inv_nope")

        assert "invoice_not_found" in error_text(other)
        assert error_text(other) == error_text(missing).replace("inv_nope", "inv_b1")
        assert CUSTOMER_B not in error_text(other)
        # The customer in the request came from A's token, never from the model.
        assert [r.url.path.split("/")[4] for r in billing_api.requests] == [CUSTOMER_A, CUSTOMER_A]

    @pytest.mark.asyncio
    async def test_two_users_at_once_each_see_only_their_own(self, server, token_minter, billing_api):
        async with serving(server) as app:
            result_a, result_b = await asyncio.gather(
                call_get_invoice(app, token_minter.mint(sub=CUSTOMER_A), "inv_a1"),
                call_get_invoice(app, token_minter.mint(sub=CUSTOMER_B), "inv_b1"),
            )

        assert result_a.structuredContent["invoice_id"] == "inv_a1"
        assert result_b.structuredContent["invoice_id"] == "inv_b1"
        assert sorted(r.url.path.split("/")[4] for r in billing_api.requests) == sorted([CUSTOMER_A, CUSTOMER_B])

    @pytest.mark.asyncio
    async def test_invalid_invoice_id_is_refused_without_a_billing_call(self, server, token_minter, billing_api):
        async with serving(server) as app:
            result = await call_get_invoice(app, token_minter.mint(), "../../admin")

        assert "invalid_invoice_id" in error_text(result)
        assert billing_api.requests == []

    @pytest.mark.asyncio
    async def test_billing_outage_is_a_tool_error_not_text(self, server, token_minter, billing_api):
        def down(request):
            raise httpx.ConnectError("refused", request=request)

        billing_api.responder = down
        async with serving(server) as app:
            result = await call_get_invoice(app, token_minter.mint(), "inv_a1")

        assert "billing_unavailable" in error_text(result)
        assert "refused" not in error_text(result)


class TestToolSurface:
    @pytest.mark.asyncio
    async def test_exactly_one_read_only_tool_taking_only_an_invoice_id(self, server, token_minter):
        async with serving(server) as app:
            async with mcp_session(app, token_minter.mint()) as (session, get_session_id):
                listed = await session.list_tools()
                session_id = get_session_id()

        [tool] = listed.tools
        assert tool.name == "get_invoice"
        assert set(tool.inputSchema["properties"]) == {"invoice_id"}
        assert tool.inputSchema["required"] == ["invoice_id"]
        assert tool.annotations.readOnlyHint is True
        # Stateless: no session is kept, so no session id a second caller could reuse.
        assert session_id is None


class TestLogs:
    @pytest.mark.asyncio
    async def test_no_token_or_billing_credential_in_any_log_record(self, server, token_minter, billing_api, caplog):
        caplog.set_level(logging.DEBUG)
        token = token_minter.mint(sub=CUSTOMER_A)
        async with serving(server) as app:
            await call_get_invoice(app, token, "inv_a1")
            await call_get_invoice(app, token, "inv_b1")
            await raw_initialize(app, {"Authorization": f"Bearer {token_minter.mint(signed_by_other_key=True)}"})

        messages = [record.getMessage() for record in caplog.records]
        assert messages, "expected log records to inspect"
        assert not [m for m in messages if token in m or BILLING_API_TOKEN in m]
        audit = [m for m in messages if m.startswith("get_invoice ")]
        assert len(audit) == 2
        assert f"subject={CUSTOMER_A}" in audit[0] and "outcome=ok" in audit[0]
        assert "outcome=invoice_not_found" in audit[1]


class TestConfiguration:
    REQUIRED = {
        "BILLING_API_BASE_URL": "https://billing.test.invalid/api",
        "BILLING_API_TOKEN": BILLING_API_TOKEN,
        "COGNITO_USER_CLIENT_ID": "test-user-client",
        "COGNITO_USER_POOL_ID": "test-pool-id",
        "AWS_DEFAULT_REGION": "us-east-1",
    }

    @pytest.mark.parametrize("missing", sorted(REQUIRED))
    def test_each_required_variable_fails_fast_by_name(self, monkeypatch, missing):
        for name, value in self.REQUIRED.items():
            monkeypatch.setenv(name, value)
        monkeypatch.delenv(missing)

        with pytest.raises(ValueError, match=missing):
            create_server_from_env()

    @pytest.mark.parametrize("url", ["http://billing.test.invalid/api", "billing.test.invalid", "https://"])
    def test_base_url_must_be_absolute_https(self, monkeypatch, url):
        for name, value in self.REQUIRED.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setenv("BILLING_API_BASE_URL", url)

        with pytest.raises(ValueError, match="BILLING_API_BASE_URL"):
            create_server_from_env()

    def test_builds_with_everything_set(self, monkeypatch):
        for name, value in self.REQUIRED.items():
            monkeypatch.setenv(name, value)

        assert create_server_from_env().get_server().name == "billing"
