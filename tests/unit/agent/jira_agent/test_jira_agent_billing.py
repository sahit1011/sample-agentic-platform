"""The jira agent's billing tool wiring, against the real billing MCP server on loopback.

The billing server runs for real (uvicorn, SDK auth middleware, CognitoTokenVerifier with its
JWKS stubbed) in front of the PLACEHOLDER billing API fake. The agent's own MCP client is what
connects, so these tests see the exact header the agent forwards.
"""

import threading
import time
from contextlib import ExitStack, contextmanager

import httpx
import pytest
import uvicorn
from cryptography.hazmat.primitives.asymmetric import rsa
from mcp.server.fastmcp import FastMCP
from sse_starlette.sse import AppStatus
from strands.types.exceptions import MCPClientInitializationError

from agentic_platform.agent.jira_agent.jira_agent import StrandsJiraAgent
from agentic_platform.core.context.request_context import auth_context_var, auth_token_var
from agentic_platform.core.models.auth_models import AgenticPlatformAuth, ServiceAuth, UserAuth
from agentic_platform.core.middleware.auth.token_verifier import CognitoTokenVerifier
from agentic_platform.mcp_server.billing_mcp_server.auth import CognitoUserTokenVerifier
from agentic_platform.mcp_server.billing_mcp_server.billing_client import BillingClient, build_http_client
from agentic_platform.mcp_server.billing_mcp_server.server import BillingMCPServer
from tests.unit.mcp_server.billing_mcp_server.fakes import (
    M2M_CLIENT_ID,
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

SERVER_START_DEADLINE_S = 10


@contextmanager
def serve_in_thread(app):
    """Run an ASGI app under uvicorn on a free loopback port for the duration of the block."""
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + SERVER_START_DEADLINE_S
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("billing MCP server did not start")
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(SERVER_START_DEADLINE_S)


@pytest.fixture(scope="module")
def token_minter() -> TokenMinter:
    return TokenMinter(
        private_key=rsa.generate_private_key(public_exponent=65537, key_size=2048),
        other_key=rsa.generate_private_key(public_exponent=65537, key_size=2048),
    )


@pytest.fixture
def billing_api() -> FakeBillingApi:
    api = FakeBillingApi()
    api.invoices[(CUSTOMER_A, "inv_a1")] = fake_invoice("inv_a1", CUSTOMER_A)
    api.invoices[(CUSTOMER_B, "inv_b1")] = fake_invoice("inv_b1", CUSTOMER_B)
    return api


@pytest.fixture
def billing_mcp_url(billing_api, token_minter):
    cognito = CognitoTokenVerifier()
    cognito.jwks_client = StubJwksClient(token_minter.private_key.public_key())
    billing = BillingClient(build_http_client(BILLING_BASE_URL, BILLING_API_TOKEN,
                                              transport=httpx.MockTransport(billing_api.handle)))
    server = BillingMCPServer(billing, CognitoUserTokenVerifier(cognito, USER_CLIENT_ID),
                              "https://cognito-idp.us-east-1.amazonaws.com/test-pool-id")
    AppStatus.should_exit_event = None
    with serve_in_thread(server.get_server().streamable_http_app()) as base:
        yield f"{base}/mcp"
    AppStatus.should_exit_event = None


@pytest.fixture
def signed_in():
    """Put a bearer token and its auth result in the request context, as RequestContextMiddleware does."""
    resets = []

    def _sign_in(token, as_service: bool = False):
        auth = (AgenticPlatformAuth.from_service(ServiceAuth(service_id="svc", name="svc")) if as_service
                else AgenticPlatformAuth.from_user(UserAuth(user_id="user")))
        resets.append((auth_token_var, auth_token_var.set(token)))
        resets.append((auth_context_var, auth_context_var.set(auth)))

    yield _sign_in
    for var, reset in reversed(resets):
        var.reset(reset)


def call_get_invoice(client, invoice_id: str) -> dict:
    with client:
        return client.call_tool_sync("t1", "get_invoice", {"invoice_id": invoice_id})


class TestBillingClientPerRequest:
    def test_not_offered_without_a_signed_in_user(self, monkeypatch, billing_mcp_url):
        monkeypatch.setenv("BILLING_MCP_URL", billing_mcp_url)

        assert StrandsJiraAgent()._billing_mcp_client() is None

    def test_not_offered_to_a_service_caller(self, monkeypatch, billing_mcp_url, signed_in, token_minter):
        monkeypatch.setenv("BILLING_MCP_URL", billing_mcp_url)
        signed_in(token_minter.mint(client_id=M2M_CLIENT_ID), as_service=True)

        assert StrandsJiraAgent()._billing_mcp_client() is None

    def test_not_offered_when_the_billing_server_is_not_configured(self, monkeypatch, signed_in, token_minter):
        monkeypatch.delenv("BILLING_MCP_URL", raising=False)
        signed_in(token_minter.mint())

        assert StrandsJiraAgent()._billing_mcp_client() is None

    def test_forwards_the_signed_in_users_token(self, monkeypatch, billing_mcp_url, signed_in, token_minter, billing_api):
        monkeypatch.setenv("BILLING_MCP_URL", billing_mcp_url)
        agent = StrandsJiraAgent()
        signed_in(token_minter.mint(sub=CUSTOMER_A))

        result = call_get_invoice(agent._billing_mcp_client(), "inv_a1")

        assert result["status"] == "success"
        assert result["structuredContent"]["invoice_id"] == "inv_a1"
        assert [r.url.path.split("/")[4] for r in billing_api.requests] == [CUSTOMER_A]

    def test_each_request_carries_its_own_users_token(self, monkeypatch, billing_mcp_url, signed_in, token_minter,
                                                     billing_api):
        monkeypatch.setenv("BILLING_MCP_URL", billing_mcp_url)
        agent = StrandsJiraAgent()  # one agent for the process, as jira_controller holds it

        signed_in(token_minter.mint(sub=CUSTOMER_A))
        client_a = agent._billing_mcp_client()
        signed_in(token_minter.mint(sub=CUSTOMER_B))
        client_b = agent._billing_mcp_client()

        result_b = call_get_invoice(client_b, "inv_b1")
        result_a_asks_for_b = call_get_invoice(client_a, "inv_b1")

        assert result_b["status"] == "success"
        assert result_a_asks_for_b["status"] == "error"
        assert [r.url.path.split("/")[4] for r in billing_api.requests] == [CUSTOMER_B, CUSTOMER_A]

    def test_a_bad_token_reaches_no_billing_data(self, monkeypatch, billing_mcp_url, signed_in, token_minter,
                                                billing_api):
        monkeypatch.setenv("BILLING_MCP_URL", billing_mcp_url)
        signed_in(token_minter.mint(signed_by_other_key=True))
        client = StrandsJiraAgent()._billing_mcp_client()

        # The server answers 401 to the MCP initialize, so the client never connects.
        with pytest.raises(MCPClientInitializationError):
            call_get_invoice(client, "inv_a1")

        assert billing_api.requests == []


class TestToolAssembly:
    def test_billing_tools_join_the_existing_tools_for_a_signed_in_user(self, monkeypatch, billing_mcp_url, signed_in,
                                                                       token_minter):
        monkeypatch.setenv("BILLING_MCP_URL", billing_mcp_url)
        agent = StrandsJiraAgent()
        # Stand-in for the KB client (a stdio subprocess needing AWS): one more billing server client.
        signed_in(token_minter.mint(sub=CUSTOMER_A))
        agent.mcp_client = agent._billing_mcp_client()

        with ExitStack() as stack:
            names = [tool.tool_name for tool in agent._enter_tool_clients(stack)]

        assert names == ["get_invoice", "get_invoice"]

    def test_no_billing_tool_when_the_request_carries_no_token(self, monkeypatch, billing_mcp_url, signed_in,
                                                               token_minter):
        monkeypatch.setenv("BILLING_MCP_URL", billing_mcp_url)
        agent = StrandsJiraAgent()
        signed_in(token_minter.mint(sub=CUSTOMER_A))
        agent.mcp_client = agent._billing_mcp_client()
        signed_in(None)

        with ExitStack() as stack:
            names = [tool.tool_name for tool in agent._enter_tool_clients(stack)]

        assert names == ["get_invoice"]


# Nothing listens on port 1 of the loopback interface: a connection there is refused at once.
UNREACHABLE_BILLING_MCP_URL = "http://127.0.0.1:1/mcp"


class ToolListingFails(FastMCP):
    """An MCP server that accepts the session and then answers tools/list with an error."""

    async def list_tools(self):
        raise RuntimeError("tool listing is broken")


@pytest.fixture
def listing_fails_mcp_url():
    # JSON responses, not SSE: sse_starlette's exit event is a global bound to the event loop that
    # first streams, so a second SSE server in the same test (beside billing_mcp_url) would hang.
    server = ToolListingFails("billing", stateless_http=True, json_response=True)
    with serve_in_thread(server.streamable_http_app()) as base:
        yield f"{base}/mcp"


class TestBillingServerIsOptional:
    """Billing is one more tool server for the agent: when it cannot be reached, a request still
    gets the knowledge base tools, and the next request tries billing again."""

    @staticmethod
    def _agent_with_kb_stand_in(monkeypatch, billing_mcp_url, signed_in, token_minter) -> StrandsJiraAgent:
        monkeypatch.setenv("BILLING_MCP_URL", billing_mcp_url)
        agent = StrandsJiraAgent()
        # Stand-in for the KB client (a stdio subprocess needing AWS): a client of the billing server.
        signed_in(token_minter.mint(sub=CUSTOMER_A))
        agent.mcp_client = agent._billing_mcp_client()
        return agent

    def test_unreachable_billing_server_leaves_the_existing_tools(self, monkeypatch, billing_mcp_url, signed_in,
                                                                 token_minter):
        agent = self._agent_with_kb_stand_in(monkeypatch, billing_mcp_url, signed_in, token_minter)
        agent.billing_mcp_url = UNREACHABLE_BILLING_MCP_URL

        with ExitStack() as stack:
            names = [tool.tool_name for tool in agent._enter_tool_clients(stack)]

        assert names == ["get_invoice"]

    def test_billing_server_that_fails_tool_listing_leaves_the_existing_tools(self, monkeypatch, billing_mcp_url,
                                                                             signed_in, token_minter,
                                                                             listing_fails_mcp_url):
        agent = self._agent_with_kb_stand_in(monkeypatch, billing_mcp_url, signed_in, token_minter)
        agent.billing_mcp_url = listing_fails_mcp_url

        with ExitStack() as stack:
            names = [tool.tool_name for tool in agent._enter_tool_clients(stack)]

        assert names == ["get_invoice"]

    def test_next_request_gets_billing_once_the_server_is_back(self, monkeypatch, billing_mcp_url, signed_in,
                                                              token_minter):
        agent = self._agent_with_kb_stand_in(monkeypatch, billing_mcp_url, signed_in, token_minter)
        agent.billing_mcp_url = UNREACHABLE_BILLING_MCP_URL
        with ExitStack() as stack:
            agent._enter_tool_clients(stack)

        agent.billing_mcp_url = billing_mcp_url
        with ExitStack() as stack:
            names = [tool.tool_name for tool in agent._enter_tool_clients(stack)]

        assert names == ["get_invoice", "get_invoice"]

    def test_a_failing_knowledge_base_client_still_fails_the_request(self, monkeypatch, billing_mcp_url, signed_in,
                                                                    token_minter):
        agent = self._agent_with_kb_stand_in(monkeypatch, billing_mcp_url, signed_in, token_minter)
        agent.billing_mcp_url = UNREACHABLE_BILLING_MCP_URL
        agent.mcp_client = agent._billing_mcp_client()

        with pytest.raises(MCPClientInitializationError), ExitStack() as stack:
            agent._enter_tool_clients(stack)
