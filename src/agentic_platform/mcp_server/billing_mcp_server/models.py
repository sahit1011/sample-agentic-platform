"""What get_invoice returns to the model: an allow-list projection of the billing API's invoice.

Only the fields named here reach the model, so anything else the billing API returns (payment
instrument, internal notes, other references) is dropped rather than leaked by accident.
PLACEHOLDER: the field names follow a PROPOSED billing contract; no billing API schema exists in
this repository.
"""

from typing import Annotated, Optional

from pydantic import BaseModel, ConfigDict, StringConstraints

# PLACEHOLDER caps: no source in the repository or the assignment; bound what one call can put in
# the model's context. Replace with numbers agreed with the billing owners.
MAX_LINE_ITEMS = 100
MAX_DESCRIPTION_CHARS = 500
# PLACEHOLDER: ids, statuses, currencies, amounts and timestamps are short. A longer value is
# refused as a bad response (pydantic ValidationError), not cut, so no field is silently wrong.
MAX_FIELD_CHARS = 64

ShortStr = Annotated[str, StringConstraints(max_length=MAX_FIELD_CHARS)]


class LineItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    description: str
    description_truncated: bool
    quantity: ShortStr
    amount: ShortStr


class Invoice(BaseModel):
    """Amounts are decimal strings, as the billing API sends them, so no float rounding happens here."""

    model_config = ConfigDict(extra="ignore")

    invoice_id: ShortStr
    status: ShortStr
    currency: ShortStr
    total_amount: ShortStr
    issued_at: ShortStr
    due_at: Optional[ShortStr]
    line_items: list[LineItem]
    line_items_truncated: bool


def project_invoice(raw: object) -> Invoice:
    """Project an upstream invoice body onto Invoice, capping line items and descriptions (each cut
    is flagged: line_items_truncated, description_truncated).

    Raises:
        ValueError: the body is not a JSON object or its line_items is not a list.
        pydantic.ValidationError: a required field is missing or has the wrong type.
    """
    if not isinstance(raw, dict):
        raise ValueError("invoice body is not an object")
    items = raw.get("line_items")
    if not isinstance(items, list):
        raise ValueError("invoice line_items is not a list")
    capped = [
        {
            **item,
            "description": item["description"][:MAX_DESCRIPTION_CHARS],
            "description_truncated": len(item["description"]) > MAX_DESCRIPTION_CHARS,
        }
        if isinstance(item, dict) and isinstance(item.get("description"), str) else item
        for item in items[:MAX_LINE_ITEMS]
    ]
    return Invoice.model_validate({**raw, "line_items": capped, "line_items_truncated": len(items) > MAX_LINE_ITEMS})
