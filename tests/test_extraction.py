import pytest

from idp.extraction import extract_structured_fields


VALID_INVOICE_TEXT = """ACME Office Supplies
INVOICE
Invoice Number: INV-2026-0042
Invoice Date: 12/01/2026
Due Date: 12/31/2026
Subtotal: $100.00
Tax: $8.25
Total: $108.25
"""


def test_extracts_common_invoice_fields_and_normalizes_dates():
    result = extract_structured_fields(VALID_INVOICE_TEXT)

    assert result["fields"] == {
        "vendor_name": "ACME Office Supplies",
        "document_number": "INV-2026-0042",
        "document_date": "2026-12-01",
        "due_date": "2026-12-31",
        "subtotal": 100.0,
        "tax": 8.25,
        "total": 108.25,
        "currency": "USD",
    }
    assert result["validation"] == {
        "is_valid": True,
        "missing_fields": [],
        "issues": [],
    }


def test_labeled_vendor_name_takes_precedence_over_first_line():
    text = """INVOICE
Vendor: Northwind Traders
Invoice Number: INV-88
Invoice Date: 2026-05-10
Total: EUR 240.00
"""
    result = extract_structured_fields(text)

    assert result["fields"]["vendor_name"] == "Northwind Traders"
    assert result["fields"]["currency"] == "EUR"
    assert result["validation"]["is_valid"] is True


def test_missing_fields_are_returned_without_guessing():
    result = extract_structured_fields("ACME Office Supplies\nINVOICE")

    assert result["fields"]["document_number"] is None
    assert result["fields"]["document_date"] is None
    assert result["fields"]["total"] is None
    assert result["validation"]["missing_fields"] == [
        "document_number",
        "document_date",
        "total",
    ]
    assert result["validation"]["is_valid"] is False


def test_inconsistent_totals_create_validation_issue():
    text = VALID_INVOICE_TEXT.replace("Total: $108.25", "Total: $118.25")

    result = extract_structured_fields(text)

    assert "Subtotal plus tax does not match total." in result["validation"]["issues"]
    assert result["validation"]["is_valid"] is False


def test_due_date_before_document_date_creates_validation_issue():
    text = VALID_INVOICE_TEXT.replace("Due Date: 12/31/2026", "Due Date: 11/30/2026")

    result = extract_structured_fields(text)

    assert "Due date is earlier than the document date." in result["validation"]["issues"]


def test_invalid_date_format_is_flagged_for_review():
    text = VALID_INVOICE_TEXT.replace("Invoice Date: 12/01/2026", "Invoice Date: 2026-99-99")

    result = extract_structured_fields(text)

    assert "Document date could not be normalized." in result["validation"]["issues"]


def test_non_string_ocr_input_is_rejected():
    with pytest.raises(TypeError, match="OCR text must be a string"):
        extract_structured_fields(None)
