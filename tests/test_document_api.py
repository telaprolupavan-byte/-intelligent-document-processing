
import pytest
from fastapi.testclient import TestClient

from idp import main


client = TestClient(main.app)


def test_low_confidence_requires_human_review(monkeypatch):
    monkeypatch.setattr(
        main,
        "classify_pdf_first_page",
        lambda file_bytes: {
            "predicted_document_class": "purchase_order",
            "confidence": 0.5034,
            "probabilities": {
                "invoice": 0.3258,
                "purchase_order": 0.5034,
                "receipt": 0.1709,
            },
        },
    )

    monkeypatch.setattr(
        main,
        "extract_pdf_text",
        lambda file_bytes: ("Sample receipt text", 1),
    )

    response = client.post(
        "/documents/extract",
        files={
            "file": (
                "sample.pdf",
                b"%PDF-test",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()
    assert data["needs_human_review"] is True
    assert data["review_reason"] == "Low classification confidence"


def test_high_confidence_does_not_require_human_review(monkeypatch):
    monkeypatch.setattr(
        main,
        "classify_pdf_first_page",
        lambda file_bytes: {
            "predicted_document_class": "invoice",
            "confidence": 0.95,
            "probabilities": {
                "invoice": 0.95,
                "purchase_order": 0.03,
                "receipt": 0.02,
            },
        },
    )

    monkeypatch.setattr(
        main,
        "extract_pdf_text",
        lambda file_bytes: ("Sample invoice text", 1),
    )

    response = client.post(
        "/documents/extract",
        files={
            "file": (
                "sample.pdf",
                b"%PDF-test",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()
    assert data["needs_human_review"] is False
    assert data["review_reason"] is None


def test_empty_file_returns_400():
    response = client.post(
        "/documents/extract",
        files={
            "file": (
                "empty.pdf",
                b"",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "The uploaded file is empty."
