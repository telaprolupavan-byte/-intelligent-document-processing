import re
from datetime import datetime
from typing import Any


_DATE_FORMATS = ("%Y-%m-%d", "%m/%d/%Y", "%m-%d-%Y", "%m/%d/%y")
_CURRENCY_SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP"}


def _first_match(patterns: tuple[str, ...], text: str) -> str | None:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
        if match:
            return match.group(1).strip()
    return None


def _normalize_date(value: str | None) -> tuple[str | None, bool]:
    if not value:
        return None, True

    candidate = value.strip()
    for date_format in _DATE_FORMATS:
        try:
            return datetime.strptime(candidate, date_format).date().isoformat(), True
        except ValueError:
            continue
    return candidate, False


def _extract_amount(text: str, labels: tuple[str, ...]) -> tuple[float | None, str | None]:
    label_pattern = "|".join(labels)
    pattern = (
        rf"^\s*(?:{label_pattern})\s*[:#-]?\s*"
        r"(?P<currency>USD|EUR|GBP|INR|CAD|AUD|[$€£])?\s*"
        r"(?P<amount>\(?-?\d[\d,]*(?:\.\d{1,2})?\)?)\s*$"
    )
    match = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
    if not match:
        return None, None

    raw_amount = match.group("amount").replace(",", "")
    if raw_amount.startswith("(") and raw_amount.endswith(")"):
        raw_amount = f"-{raw_amount[1:-1]}"

    try:
        amount = round(float(raw_amount), 2)
    except ValueError:
        return None, None

    raw_currency = (match.group("currency") or "").upper()
    currency = _CURRENCY_SYMBOLS.get(raw_currency, raw_currency or None)
    return amount, currency


def _extract_vendor(text: str) -> str | None:
    labeled = _first_match(
        (
            r"^\s*(?:vendor|supplier|sold\s+by|from)\s*[:#-]\s*(.+?)\s*$",
        ),
        text,
    )
    if labeled:
        return labeled

    ignored_headings = {
        "invoice",
        "receipt",
        "purchase order",
        "purchaseorder",
        "tax invoice",
    }
    for line in text.splitlines():
        candidate = line.strip(" \t:|")
        if not candidate or candidate.lower() in ignored_headings:
            continue
        if re.match(
            r"^(invoice|receipt|purchase\s+order|date|due\s+date|"
            r"invoice\s+number|receipt\s+number|po\s+number)\b",
            candidate,
            flags=re.IGNORECASE,
        ):
            continue
        if re.search(r"[A-Za-z]", candidate):
            return candidate[:160]
    return None


def extract_structured_fields(text: str) -> dict[str, Any]:
    """Extract common invoice, receipt, and purchase-order fields from OCR text.

    This is a deterministic baseline parser. It deliberately returns missing
    values as None instead of guessing when the OCR text does not support them.
    """
    if not isinstance(text, str):
        raise TypeError("OCR text must be a string.")

    document_number = _first_match(
        (
            r"^\s*(?:invoice|receipt|purchase\s*order|po)\s*"
            r"(?:number|no\.?|#|id)\s*[:#-]?\s*"
            r"([A-Z0-9][A-Z0-9/_-]*)\s*$",
            r"^\s*(?:invoice|receipt|purchase\s*order|po)\s*"
            r"[#:]\s*([A-Z0-9][A-Z0-9/_-]*)\s*$",
        ),
        text,
    )

    raw_document_date = _first_match(
        (
            r"^\s*(?:invoice\s+date|receipt\s+date|document\s+date|"
            r"date\s+issued|date)\s*[:#-]?\s*"
            r"(\d{4}-\d{1,2}-\d{1,2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\s*$",
        ),
        text,
    )
    raw_due_date = _first_match(
        (
            r"^\s*due\s+date\s*[:#-]?\s*"
            r"(\d{4}-\d{1,2}-\d{1,2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\s*$",
        ),
        text,
    )

    document_date, document_date_valid = _normalize_date(raw_document_date)
    due_date, due_date_valid = _normalize_date(raw_due_date)

    subtotal, subtotal_currency = _extract_amount(
        text, (r"sub\s*total", r"subtotal", r"net\s+amount")
    )
    tax, tax_currency = _extract_amount(
        text, (r"sales\s+tax", r"tax", r"vat", r"gst")
    )
    total, total_currency = _extract_amount(
        text,
        (
            r"grand\s+total",
            r"invoice\s+total",
            r"total\s+amount",
            r"total\s+due",
            r"amount\s+due",
            r"balance\s+due",
            r"total",
        ),
    )

    currency = subtotal_currency or tax_currency or total_currency
    if currency is None:
        for symbol, code in _CURRENCY_SYMBOLS.items():
            if symbol in text:
                currency = code
                break
        if currency is None:
            code_match = re.search(
                r"\b(USD|EUR|GBP|INR|CAD|AUD)\b", text, re.IGNORECASE
            )
            if code_match:
                currency = code_match.group(1).upper()

    fields = {
        "vendor_name": _extract_vendor(text),
        "document_number": document_number,
        "document_date": document_date,
        "due_date": due_date,
        "subtotal": subtotal,
        "tax": tax,
        "total": total,
        "currency": currency,
    }

    required_fields = ("vendor_name", "document_number", "document_date", "total")
    missing_fields = [name for name in required_fields if fields[name] is None]
    issues: list[str] = []

    if not document_date_valid:
        issues.append("Document date could not be normalized.")
    if not due_date_valid:
        issues.append("Due date could not be normalized.")

    for amount_name in ("subtotal", "tax", "total"):
        amount = fields[amount_name]
        if amount is not None and amount < 0:
            issues.append(f"{amount_name.capitalize()} cannot be negative.")

    if subtotal is not None and tax is not None and total is not None:
        if abs((subtotal + tax) - total) > 0.02:
            issues.append("Subtotal plus tax does not match total.")

    explicit_currencies = {
        value
        for value in (subtotal_currency, tax_currency, total_currency)
        if value is not None
    }
    if len(explicit_currencies) > 1:
        issues.append("Currency markers are inconsistent across monetary fields.")

    if (\n        document_date_valid\n        and due_date_valid\n        and document_date\n        and due_date\n        and due_date < document_date\n    ):
        issues.append("Due date is earlier than the document date.")

    if missing_fields:
        issues.insert(0, "Missing required fields: " + ", ".join(missing_fields))

    return {
        "fields": fields,
        "validation": {
            "is_valid": not issues,
            "missing_fields": missing_fields,
            "issues": issues,
        },
    }
