"""Read-only client for the internal billing API.

PLACEHOLDER contract: GET {base}/v1/customers/{customer_id}/invoices/{invoice_id} returning one
invoice as JSON with a customer_id field. No billing API exists in this repository; the path,
the bearer scheme and the fields are PROPOSED.

The only method issues a GET. The base URL is fixed configuration and both path segments are
validated or percent-encoded here, so nothing the model supplies can change the host or the path.
"""

import json
import logging
import re
from urllib.parse import quote

import anyio
import httpx
from pydantic import ValidationError

from agentic_platform.mcp_server.billing_mcp_server.models import Invoice, project_invoice

logger = logging.getLogger(__name__)

# Same as the platform's other HTTP clients (DEFAULT_TIMEOUT in memory_gateway_client.py and
# retrieval_gateway_client.py). The billing API's own SLO is not known. It bounds the whole call:
# httpx's own timeout applies to each connect, write and read separately, so a server that sends a
# little at a time could otherwise hold the call far longer.
BILLING_TIMEOUT_S = 7

# PLACEHOLDER: no source; bounds what one call reads into memory before projection.
MAX_BILLING_RESPONSE_BYTES = 1_048_576

# PLACEHOLDER: the real invoice id format is unknown. Letters, digits, '_' and '-' only, so an id
# can never carry '/', '?', '#', '%', '.' or whitespace into the request path.
INVOICE_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")

INVALID_INVOICE_ID = "invalid_invoice_id"
INVOICE_NOT_FOUND = "invoice_not_found"
BILLING_UNAVAILABLE = "billing_unavailable"
BILLING_BAD_RESPONSE = "billing_bad_response"
BILLING_RESPONSE_TOO_LARGE = "billing_response_too_large"


class BillingError(Exception):
    """A get_invoice failure. The message is only the code: no upstream body, URL or header."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def build_http_client(base_url: str, api_token: str, transport: httpx.AsyncBaseTransport | None = None) -> httpx.AsyncClient:
    """The billing HTTP client: fixed base URL, service credential, timeout, no redirects.

    Args:
        base_url: absolute https URL of the billing API (validated by the caller at startup).
        api_token: the read-only billing credential.
        transport: passed to httpx; None means the real network.
    """
    return httpx.AsyncClient(
        base_url=base_url,
        headers={"Authorization": f"Bearer {api_token}", "Accept": "application/json"},
        timeout=BILLING_TIMEOUT_S,
        # A redirect could point the credential at another host; billing answers directly or fails.
        follow_redirects=False,
        transport=transport,
    )


class BillingClient:
    def __init__(self, http_client: httpx.AsyncClient):
        self._http = http_client

    async def get_invoice(self, customer_id: str, invoice_id: str) -> Invoice:
        """Fetch one invoice of customer_id.

        Raises:
            BillingError: invalid_invoice_id, invoice_not_found (also when the invoice belongs to
                another customer), billing_unavailable, billing_bad_response or
                billing_response_too_large.
        """
        if not INVOICE_ID_PATTERN.fullmatch(invoice_id):
            raise BillingError(INVALID_INVOICE_ID)
        path = f"v1/customers/{quote(customer_id, safe='')}/invoices/{quote(invoice_id, safe='')}"

        try:
            with anyio.fail_after(BILLING_TIMEOUT_S):
                async with self._http.stream("GET", path) as response:
                    if response.status_code == 404:
                        raise BillingError(INVOICE_NOT_FOUND)
                    if response.status_code != 200:
                        # 401/403 mean our credential is wrong, not the user's request; either way the
                        # caller only learns billing is unavailable.
                        logger.error("billing API returned status %s", response.status_code)
                        raise BillingError(BILLING_UNAVAILABLE)
                    body = await _read_capped(response)
        except TimeoutError as e:
            logger.error("billing API request exceeded %ss", BILLING_TIMEOUT_S)
            raise BillingError(BILLING_UNAVAILABLE) from e
        except httpx.HTTPError as e:
            logger.error("billing API request failed: %s", type(e).__name__)
            raise BillingError(BILLING_UNAVAILABLE) from e

        try:
            raw = json.loads(body)
        # ValueError covers JSONDecodeError (not JSON), UnicodeDecodeError (not text: json.loads
        # decodes bytes itself) and an integer longer than Python's int-parsing digit limit.
        # RecursionError: nested deeper than the parser allows.
        except (ValueError, RecursionError) as e:
            raise BillingError(BILLING_BAD_RESPONSE) from e
        if not isinstance(raw, dict):
            raise BillingError(BILLING_BAD_RESPONSE)
        # Second ownership check, in case the billing API ignores the customer in the path.
        if raw.get("customer_id") != customer_id or raw.get("invoice_id") != invoice_id:
            raise BillingError(INVOICE_NOT_FOUND)
        try:
            return project_invoice(raw)
        except (ValidationError, ValueError) as e:
            raise BillingError(BILLING_BAD_RESPONSE) from e


async def _read_capped(response: httpx.Response) -> bytes:
    declared = response.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > MAX_BILLING_RESPONSE_BYTES:
        raise BillingError(BILLING_RESPONSE_TOO_LARGE)
    body = bytearray()
    async for chunk in response.aiter_bytes():
        body.extend(chunk)
        if len(body) > MAX_BILLING_RESPONSE_BYTES:
            raise BillingError(BILLING_RESPONSE_TOO_LARGE)
    return bytes(body)
