import pytest
from pydantic import ValidationError

from agentic_platform.mcp_server.billing_mcp_server.models import (
    MAX_DESCRIPTION_CHARS,
    MAX_FIELD_CHARS,
    MAX_LINE_ITEMS,
    project_invoice,
)
from tests.unit.mcp_server.billing_mcp_server.fakes import CUSTOMER_A, fake_invoice


class TestProjection:
    def test_keeps_only_the_allow_listed_fields(self):
        invoice = project_invoice(fake_invoice("inv_a1", CUSTOMER_A))

        dumped = invoice.model_dump()
        assert set(dumped) == {"invoice_id", "status", "currency", "total_amount", "issued_at", "due_at",
                               "line_items", "line_items_truncated"}
        assert "payment_method" not in dumped and "internal_notes" not in dumped and "customer_id" not in dumped
        assert dumped["line_items"] == [{"description": "Plan", "description_truncated": False, "quantity": "1",
                                         "amount": "120.50"}]
        assert dumped["line_items_truncated"] is False

    def test_line_items_are_capped_and_flagged(self):
        items = [{"description": f"item {i}", "quantity": "1", "amount": "1.00", "sku_cost": "0.10"}
                 for i in range(MAX_LINE_ITEMS + 5)]

        invoice = project_invoice(fake_invoice("inv_a1", CUSTOMER_A, line_items=items))

        assert len(invoice.line_items) == MAX_LINE_ITEMS
        assert invoice.line_items[-1].description == f"item {MAX_LINE_ITEMS - 1}"
        assert invoice.line_items_truncated is True
        assert "sku_cost" not in invoice.line_items[0].model_dump()

    def test_descriptions_are_capped_and_flagged(self):
        long_text = "x" * (MAX_DESCRIPTION_CHARS + 100)
        exact = "y" * MAX_DESCRIPTION_CHARS
        items = [{"description": long_text, "quantity": "1", "amount": "1.00"},
                 {"description": exact, "quantity": "1", "amount": "1.00"}]

        invoice = project_invoice(fake_invoice("inv_a1", CUSTOMER_A, line_items=items))

        assert invoice.line_items[0].description == "x" * MAX_DESCRIPTION_CHARS
        assert invoice.line_items[0].description_truncated is True
        assert invoice.line_items[1].description == exact
        assert invoice.line_items[1].description_truncated is False

    @pytest.mark.parametrize("field", ["status", "currency", "total_amount", "issued_at", "due_at"])
    def test_an_oversized_field_is_refused_not_cut(self, field):
        project_invoice(fake_invoice("inv_a1", CUSTOMER_A, **{field: "z" * MAX_FIELD_CHARS}))

        with pytest.raises(ValidationError):
            project_invoice(fake_invoice("inv_a1", CUSTOMER_A, **{field: "z" * (MAX_FIELD_CHARS + 1)}))

    @pytest.mark.parametrize("field", ["quantity", "amount"])
    def test_an_oversized_line_item_field_is_refused_not_cut(self, field):
        item = {"description": "Plan", "quantity": "1", "amount": "1.00", field: "9" * (MAX_FIELD_CHARS + 1)}

        with pytest.raises(ValidationError):
            project_invoice(fake_invoice("inv_a1", CUSTOMER_A, line_items=[item]))

    def test_due_at_may_be_null(self):
        invoice = project_invoice(fake_invoice("inv_a1", CUSTOMER_A, due_at=None))

        assert invoice.due_at is None

    @pytest.mark.parametrize("raw", [
        [],
        "invoice",
        fake_invoice("inv_a1", CUSTOMER_A, total_amount=None),
        fake_invoice("inv_a1", CUSTOMER_A, line_items="many"),
        fake_invoice("inv_a1", CUSTOMER_A, line_items=[{"description": "no amount", "quantity": "1"}]),
    ])
    def test_malformed_bodies_are_refused(self, raw):
        with pytest.raises((ValidationError, ValueError)):
            project_invoice(raw)
