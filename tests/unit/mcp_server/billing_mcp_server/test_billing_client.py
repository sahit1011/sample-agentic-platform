import time

import anyio
import httpx
import pytest

from agentic_platform.mcp_server.billing_mcp_server import billing_client as billing_client_module

from agentic_platform.mcp_server.billing_mcp_server.billing_client import (
    BILLING_TIMEOUT_S,
    MAX_BILLING_RESPONSE_BYTES,
    BillingClient,
    BillingError,
)
from tests.unit.mcp_server.billing_mcp_server.fakes import (
    BILLING_API_TOKEN,
    CUSTOMER_A,
    CUSTOMER_B,
    fake_invoice,
)


@pytest.fixture
def client(billing_http_client) -> BillingClient:
    return BillingClient(billing_http_client)


class TestRequestShape:
    @pytest.mark.asyncio
    async def test_builds_fixed_url_and_sends_the_service_credential(self, client, billing_api):
        invoice = await client.get_invoice(CUSTOMER_A, "inv_a1")

        assert invoice.invoice_id == "inv_a1"
        [request] = billing_api.requests
        assert str(request.url) == f"https://billing.test.invalid/api/v1/customers/{CUSTOMER_A}/invoices/inv_a1"
        assert request.headers["authorization"] == f"Bearer {BILLING_API_TOKEN}"

    @pytest.mark.asyncio
    async def test_customer_id_is_encoded_as_one_path_segment(self, client, billing_api):
        billing_api.responder = lambda request: httpx.Response(404)

        with pytest.raises(BillingError) as exc:
            await client.get_invoice("a/../../admin", "inv_a1")

        assert exc.value.code == "invoice_not_found"
        [request] = billing_api.requests
        assert request.url.host == "billing.test.invalid"
        assert request.url.raw_path.decode() == "/api/v1/customers/a%2F..%2F..%2Fadmin/invoices/inv_a1"

    @pytest.mark.asyncio
    async def test_only_get_requests_are_sent(self, client, billing_api):
        await client.get_invoice(CUSTOMER_A, "inv_a1")
        with pytest.raises(BillingError):
            await client.get_invoice(CUSTOMER_A, "missing")

        assert [request.method for request in billing_api.requests] == ["GET", "GET"]

    def test_timeout_is_the_platform_client_timeout(self, billing_http_client):
        assert BILLING_TIMEOUT_S == 7
        assert billing_http_client.timeout == httpx.Timeout(BILLING_TIMEOUT_S)

    @pytest.mark.asyncio
    async def test_redirects_are_not_followed(self, client, billing_api):
        billing_api.responder = lambda request: httpx.Response(302, headers={"location": "https://elsewhere.invalid/x"})

        with pytest.raises(BillingError) as exc:
            await client.get_invoice(CUSTOMER_A, "inv_a1")

        assert exc.value.code == "billing_unavailable"
        assert len(billing_api.requests) == 1


class TestInvoiceIdValidation:
    @pytest.mark.parametrize("invoice_id", ["../x", "a/b", "x?y", "x#y", "http://evil.invalid", "", "a" * 65, "inv\n", "inv a"])
    @pytest.mark.asyncio
    async def test_rejected_before_any_request(self, client, billing_api, invoice_id):
        with pytest.raises(BillingError) as exc:
            await client.get_invoice(CUSTOMER_A, invoice_id)

        assert exc.value.code == "invalid_invoice_id"
        assert billing_api.requests == []

    @pytest.mark.asyncio
    async def test_longest_allowed_id_is_sent(self, client, billing_api):
        billing_api.responder = lambda request: httpx.Response(404)

        with pytest.raises(BillingError):
            await client.get_invoice(CUSTOMER_A, "a" * 64)

        assert len(billing_api.requests) == 1


class TestFailures:
    @pytest.mark.asyncio
    async def test_timeout_maps_to_unavailable_without_retry(self, client, billing_api):
        def slow(request):
            raise httpx.ReadTimeout("timed out", request=request)

        billing_api.responder = slow

        with pytest.raises(BillingError) as exc:
            await client.get_invoice(CUSTOMER_A, "inv_a1")

        assert exc.value.code == "billing_unavailable"
        assert len(billing_api.requests) == 1

    @pytest.mark.asyncio
    async def test_a_body_sent_slowly_is_cut_off_at_the_total_deadline(self, client, billing_api, monkeypatch):
        # Each piece arrives well inside any per-read timeout; only a deadline on the whole call stops it.
        deadline_s, piece_gap_s, pieces = 0.2, 0.05, 20
        monkeypatch.setattr(billing_client_module, "BILLING_TIMEOUT_S", deadline_s)

        async def drip():
            for _ in range(pieces):
                await anyio.sleep(piece_gap_s)
                yield b" "

        billing_api.responder = lambda request: httpx.Response(200, content=drip())

        started = time.monotonic()
        with pytest.raises(BillingError) as exc:
            await client.get_invoice(CUSTOMER_A, "inv_a1")

        assert exc.value.code == "billing_unavailable"
        assert time.monotonic() - started < piece_gap_s * pieces / 2

    @pytest.mark.asyncio
    async def test_connection_error_maps_to_unavailable(self, client, billing_api):
        def refused(request):
            raise httpx.ConnectError("refused", request=request)

        billing_api.responder = refused

        with pytest.raises(BillingError) as exc:
            await client.get_invoice(CUSTOMER_A, "inv_a1")

        assert exc.value.code == "billing_unavailable"

    @pytest.mark.parametrize("status, code", [
        (404, "invoice_not_found"),
        (401, "billing_unavailable"),
        (403, "billing_unavailable"),
        (500, "billing_unavailable"),
        (503, "billing_unavailable"),
    ])
    @pytest.mark.asyncio
    async def test_status_mapping(self, client, billing_api, status, code):
        billing_api.responder = lambda request: httpx.Response(status, json={"message": "upstream detail"})

        with pytest.raises(BillingError) as exc:
            await client.get_invoice(CUSTOMER_A, "inv_a1")

        assert exc.value.code == code
        assert str(exc.value) == code

    @pytest.mark.asyncio
    async def test_malformed_json_is_a_bad_response(self, client, billing_api):
        billing_api.responder = lambda request: httpx.Response(200, content=b"{not json")

        with pytest.raises(BillingError) as exc:
            await client.get_invoice(CUSTOMER_A, "inv_a1")

        assert exc.value.code == "billing_bad_response"

    @pytest.mark.parametrize("body", [
        b"\xff\xfe\x00\xd8",  # not decodable text
        b"[" * 100_000 + b"]" * 100_000,  # nested deeper than the JSON parser recurses
        b'{"customer_id": "c", "invoice_id": "i", "n": ' + b"1" * 5_000 + b"}",  # past int's digit limit
    ])
    @pytest.mark.asyncio
    async def test_undecodable_or_too_deep_body_is_a_bad_response(self, client, billing_api, body):
        billing_api.responder = lambda request: httpx.Response(200, content=body)

        with pytest.raises(BillingError) as exc:
            await client.get_invoice(CUSTOMER_A, "inv_a1")

        assert exc.value.code == "billing_bad_response"

    @pytest.mark.asyncio
    async def test_missing_required_field_is_a_bad_response(self, client, billing_api):
        body = fake_invoice("inv_a1", CUSTOMER_A)
        del body["total_amount"]
        billing_api.invoices[(CUSTOMER_A, "inv_a1")] = body

        with pytest.raises(BillingError) as exc:
            await client.get_invoice(CUSTOMER_A, "inv_a1")

        assert exc.value.code == "billing_bad_response"


class TestOwnership:
    @pytest.mark.asyncio
    async def test_invoice_of_another_customer_reads_as_not_found(self, client, billing_api):
        # A billing API that ignores the customer in the path and returns B's invoice to A.
        billing_api.responder = lambda request: httpx.Response(200, json=fake_invoice("inv_b1", CUSTOMER_B))

        with pytest.raises(BillingError) as exc:
            await client.get_invoice(CUSTOMER_A, "inv_b1")

        assert exc.value.code == "invoice_not_found"

    @pytest.mark.asyncio
    async def test_a_body_for_a_different_invoice_reads_as_not_found(self, client, billing_api):
        billing_api.responder = lambda request: httpx.Response(200, json=fake_invoice("inv_other", CUSTOMER_A))

        with pytest.raises(BillingError) as exc:
            await client.get_invoice(CUSTOMER_A, "inv_a1")

        assert exc.value.code == "invoice_not_found"


class TestSizeCap:
    @pytest.mark.asyncio
    async def test_declared_length_over_the_cap_is_rejected_unread(self, client, billing_api):
        consumed = []

        async def stream():
            consumed.append(True)
            yield b"{}"

        billing_api.responder = lambda request: httpx.Response(
            200, headers={"content-length": str(MAX_BILLING_RESPONSE_BYTES + 1)}, content=stream())

        with pytest.raises(BillingError) as exc:
            await client.get_invoice(CUSTOMER_A, "inv_a1")

        assert exc.value.code == "billing_response_too_large"
        assert consumed == []

    @pytest.mark.asyncio
    async def test_undeclared_body_over_the_cap_is_rejected(self, client, billing_api):
        chunk = b"x" * 65536
        chunks_needed = MAX_BILLING_RESPONSE_BYTES // len(chunk) + 2

        async def stream():
            for _ in range(chunks_needed):
                yield chunk

        billing_api.responder = lambda request: httpx.Response(200, content=stream())

        with pytest.raises(BillingError) as exc:
            await client.get_invoice(CUSTOMER_A, "inv_a1")

        assert exc.value.code == "billing_response_too_large"
