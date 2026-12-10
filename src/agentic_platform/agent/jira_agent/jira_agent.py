"""Jira Agent implementation using Strands with MCP Knowledge Base integration."""

import logging
import os
from contextlib import ExitStack, asynccontextmanager
from typing import AsyncGenerator, Optional

import httpx
from mcp import stdio_client, StdioServerParameters
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import McpError
from strands import Agent
from strands.models import BedrockModel
from strands.tools.mcp import MCPClient
from strands.types.exceptions import MCPClientInitializationError

from agentic_platform.core.context.request_context import get_auth_context, get_auth_token
from agentic_platform.core.models.api_models import AgenticRequest, AgenticResponse
from agentic_platform.core.models.memory_models import Message, TextContent
from agentic_platform.core.models.streaming_models import StreamEvent
from agentic_platform.core.converter.strands_converters import StrandsStreamingConverter
from agentic_platform.core.models.model_config import SONNET_MODEL_ID
from agentic_platform.agent.jira_agent.jira_prompt import JiraPrompt

logger = logging.getLogger(__name__)

# The mcp SDK's default connect/write timeout for MCP HTTP calls (MCP_DEFAULT_TIMEOUT,
# mcp/shared/_httpx_utils.py), used here for reads too (the SDK reads SSE for up to 300 s; this
# server answers each call in one response). It sits above the billing server's 7 s deadline.
BILLING_MCP_TIMEOUT_S = 30.0


@asynccontextmanager
async def billing_mcp_transport(url: str, token: str):
    """Streamable-HTTP transport to the billing MCP server, authenticated as the end user."""
    async with httpx.AsyncClient(
        headers={"Authorization": f"Bearer {token}"},
        timeout=BILLING_MCP_TIMEOUT_S,
        # A redirect must not carry the user's token anywhere else.
        follow_redirects=False,
    ) as http_client:
        async with streamable_http_client(url, http_client=http_client) as streams:
            yield streams


class StrandsJiraAgent:
    """Jira Agent implementation using Strands framework with MCP KB integration."""

    def __init__(self):
        """Initialize the agent with Strands framework and MCP client."""

        # Use Bedrock directly for local testing
        self.model = BedrockModel(
            model_id=SONNET_MODEL_ID,
            region_name=os.getenv("AWS_REGION", "us-east-1")
        )

        self.prompt = JiraPrompt()

        # Initialize MCP client for Bedrock KB using stdio
        self.mcp_client = MCPClient(lambda: stdio_client(
            StdioServerParameters(
                command="uv",
                args=["run", "python", "-m", "agentic_platform.mcp_server.bedrock_kb_mcp_server.server"],
                env={
                    "KNOWLEDGE_BASE_ID": os.getenv("KNOWLEDGE_BASE_ID", ""),
                    "AWS_REGION": os.getenv("AWS_REGION", "us-east-1"),
                    **os.environ
                }
            )
        ))

        # Optional: without it the agent runs with the knowledge base tools only.
        self.billing_mcp_url = os.getenv("BILLING_MCP_URL")
        if not self.billing_mcp_url:
            logger.info("BILLING_MCP_URL not set; billing tools are not offered")

    def _billing_mcp_client(self) -> Optional[MCPClient]:
        """An MCP client for the billing server bound to this request's user, or None.

        Built per request and never stored on the agent: the agent is shared by every request
        (jira_controller), so a stored client would keep the first user's token. Without a signed-in
        user there is no customer to scope invoices to, so the tool is not offered; that includes
        service (M2M) callers, whose token the billing server refuses.
        """
        token = get_auth_token()
        auth = get_auth_context()
        if not self.billing_mcp_url or not token or auth is None or auth.type != "user":
            return None
        url = self.billing_mcp_url
        return MCPClient(lambda: billing_mcp_transport(url, token))

    def _enter_tool_clients(self, stack: ExitStack) -> list:
        """Start this request's MCP clients on stack and return their tools."""
        stack.enter_context(self.mcp_client)
        tools = self.mcp_client.list_tools_sync()
        billing_client = self._billing_mcp_client()
        if billing_client is None:
            return tools
        try:
            stack.enter_context(billing_client)
            billing_tools = billing_client.list_tools_sync()
        except (MCPClientInitializationError, McpError):
            # Billing is an extra for this agent: a billing server that is down, refuses the token or
            # fails to list its tools must not fail the Jira request. The client is built again on the
            # next request.
            logger.warning("billing MCP server unavailable; continuing without billing tools", exc_info=True)
            return tools
        return [*tools, *billing_tools]

    def invoke(self, request: AgenticRequest) -> AgenticResponse:
        """Invoke the Strands Jira agent synchronously."""

        text_content = request.message.get_text_content()
        
        with ExitStack() as stack:
            tools = self._enter_tool_clients(stack)
            agent = Agent(
                model=self.model,
                system_prompt=self.prompt.system_prompt,
                tools=tools
            )
            result = agent(text_content.text)

        response_message = Message(
            role="assistant",
            content=[TextContent(text=str(result))]
        )

        return AgenticResponse(
            message=response_message,
            session_id=request.session_id,
            metadata={"agent_type": "strands_jira_agent"}
        )

    async def invoke_stream(self, request: AgenticRequest) -> AsyncGenerator[StreamEvent, None]:
        """Invoke the Strands Jira agent with streaming support."""
        converter = StrandsStreamingConverter(request.session_id)
        text_content = request.message.get_text_content()

        try:
            with ExitStack() as stack:
                tools = self._enter_tool_clients(stack)
                agent = Agent(
                    model=self.model,
                    system_prompt=self.prompt.system_prompt,
                    tools=tools
                )
                async for event in agent.stream_async(text_content.text):
                    platform_events = converter.convert_chunks_to_events(event)
                    for platform_event in platform_events:
                        yield platform_event

        except Exception as e:
            logger.error(f"Error in streaming: {e}")
            from agentic_platform.core.models.streaming_models import ErrorEvent
            yield ErrorEvent(session_id=request.session_id, error=str(e))
