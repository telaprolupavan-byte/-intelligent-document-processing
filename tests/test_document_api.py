from io import BytesIO

import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from idp import main


client = TestClient(main.app)


@pytest.fixture(autouse=True)
def isolate_review_database(tmp_path, monkeypatch):
    monkeypatch.setattr(
        main.review_queue,
        "DB_PATH",
        tmp_path / "reviews.sqlite3",
    )


def make_pdf_upload():
    document = pymupdf.open()
    document.new_page()
    pdf_bytes = document.tobytes()
    document.close()
    return {"file": ("sample.pdf", pdf_bytes, "application/pdf")}


def classification_result(confidence, document_class="invoice"):
    probabilities = {
        "invoice": confidence,
        "purchase_order": round((1 - confidence) / 2, 4),
        "receipt": round((1 - confidence) / 2, 4),
    }
    return {
        "predicted_document_class": document_class,
        "confidence": confidence,
        "probabilities": probabilities,
    }


SAMPLE_INVOICE_TEXT = """ACME Office Supplies
INVOICE
Invoice Number: INV-2026-0042
Invoice Date: 12/01/2026
Due Date: 12/31/2026
Subtotal: $100.00
Tax: $8.25
Total: $108.25
"""


def stub_pdf_pipeline(monkeypatch, confidence):
    monkeypatch.setattr(
        main,
        "classify_pdf_first_page",
        lambda file_bytes: classification_result(confidence),
    )
    monkeypatch.setattr(
        main,
        "extract_pdf_text",
        lambda file_bytes: (SAMPLE_INVOICE_TEXT, 1),
    )


def test_health_check_does_not_load_classifier(monkeypatch):
    def fail_if_model_loads():
        raise AssertionError("The health endpoint must not load the classifier.")

    monkeypatch.setattr(main, "load_model", fail_if_model_loads)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "service": "idp-api"}


@pytest.mark.parametrize(
    ("confidence", "expected_review"),
    [(0.7999, True), (0.80, False), (0.8001, False)],
)
def test_human_review_threshold_boundary(monkeypatch, confidence, expected_review):
    stub_pdf_pipeline(monkeypatch, confidence)
    response = client.post("/documents/extract", files=make_pdf_upload())

    assert response.status_code == 200
    data = response.json()
    assert data["needs_human_review"] is expected_review
    assert data["review_reason"] == (
        "Low classification confidence" if expected_review else None
    )


def test_pdf_response_contains_extraction_and_classification_fields(monkeypatch):
    stub_pdf_pipeline(monkeypatch, 0.95)
    response = client.post("/documents/extract", files=make_pdf_upload())

    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "sample.pdf"
    assert data["document_type"] == "pdf"
    assert data["predicted_document_class"] == "invoice"
    assert data["classification_confidence"] == 0.95
    assert data["page_count"] == 1
    assert data["extracted_text"] == SAMPLE_INVOICE_TEXT
    assert data["character_count"] == len(SAMPLE_INVOICE_TEXT)
    assert data["extraction"]["vendor_name"] == "ACME Office Supplies"
    assert data["extraction"]["document_number"] == "INV-2026-0042"
    assert data["extraction"]["document_date"] == "2026-12-01"
    assert data["extraction"]["due_date"] == "2026-12-31"
    assert data["extraction"]["subtotal"] == 100.0
    assert data["extraction"]["tax"] == 8.25
    assert data["extraction"]["total"] == 108.25
    assert data["extraction"]["currency"] == "USD"
    assert data["validation"]["is_valid"] is True


def test_empty_file_returns_400():
    response = client.post(
        "/documents/extract",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "The uploaded file is empty."


def test_upload_over_size_limit_returns_413():
    response = client.post(
        "/documents/extract",
        files={
            "file": (
                "large.pdf",
                b"x" * (main.MAX_FILE_SIZE + 1),
                "application/pdf",
            )
        },
    )
    assert response.status_code == 413
    assert response.json()["detail"] == "File exceeds the 10 MB upload limit."


def test_invalid_image_returns_400():
    response = client.post(
        "/documents/extract",
        files={"file": ("broken.png", b"not-an-image", "image/png")},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "The uploaded file is not a valid image."


def test_png_upload_uses_classifier_and_image_ocr(monkeypatch):
    image_buffer = BytesIO()
    Image.new("RGB", (32, 32), color="white").save(image_buffer, format="PNG")
    expected = classification_result(0.93)

    monkeypatch.setattr(
        main,
        "get_classifier",
        lambda: (object(), ["invoice", "purchase_order", "receipt"]),
    )
    monkeypatch.setattr(
        main,
        "predict_pil_image",
        lambda image, model, class_names: expected,
    )
    monkeypatch.setattr(
        main,
        "extract_image_text",
        lambda file_bytes: SAMPLE_INVOICE_TEXT,
    )

    response = client.post(
        "/documents/extract",
        files={"file": ("invoice.png", image_buffer.getvalue(), "image/png")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["document_type"] == "image"
    assert data["predicted_document_class"] == "invoice"
    assert data["classification_confidence"] == 0.93
    assert data["extracted_text"] == SAMPLE_INVOICE_TEXT
    assert data["page_count"] == 1
    assert data["needs_human_review"] is False
    assert data["validation"]["is_valid"] is True


def test_missing_classifier_checkpoint_returns_503(monkeypatch):
    def missing_checkpoint():
        raise FileNotFoundError("checkpoint missing")

    image_buffer = BytesIO()
    Image.new("RGB", (32, 32), color="white").save(image_buffer, format="PNG")
    monkeypatch.setattr(main, "load_model", missing_checkpoint)

    response = client.post(
        "/documents/extract",
        files={"file": ("invoice.png", image_buffer.getvalue(), "image/png")},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Classifier checkpoint is unavailable. Configure "
        "IDP_CLASSIFIER_CHECKPOINT or train the classifier first."
    )


def test_missing_required_fields_trigger_human_review(monkeypatch):
    monkeypatch.setattr(
        main,
        "classify_pdf_first_page",
        lambda file_bytes: classification_result(0.99),
    )
    monkeypatch.setattr(
        main,
        "extract_pdf_text",
        lambda file_bytes: ("ACME Office Supplies\nINVOICE", 1),
    )

    response = client.post("/documents/extract", files=make_pdf_upload())

    assert response.status_code == 200
    data = response.json()
    assert data["needs_human_review"] is True
    assert data["validation"]["is_valid"] is False
    assert data["validation"]["missing_fields"] == [
        "document_number",
        "document_date",
        "total",
    ]
    assert "Missing required fields" in data["review_reason"]


def test_invalid_total_calculation_triggers_human_review(monkeypatch):
    inconsistent_invoice = SAMPLE_INVOICE_TEXT.replace(
        "Total: $108.25", "Total: $118.25"
    )
    monkeypatch.setattr(
        main,
        "classify_pdf_first_page",
        lambda file_bytes: classification_result(0.99),
    )
    monkeypatch.setattr(
        main,
        "extract_pdf_text",
        lambda file_bytes: (inconsistent_invoice, 1),
    )

    response = client.post("/documents/extract", files=make_pdf_upload())

    assert response.status_code == 200
    data = response.json()
    assert data["needs_human_review"] is True
    assert "Subtotal plus tax does not match total." in data["review_reasons"]


def test_flagged_document_is_persisted_and_can_be_approved(monkeypatch):
    stub_pdf_pipeline(monkeypatch, 0.70)

    response = client.post("/documents/extract", files=make_pdf_upload())

    assert response.status_code == 200
    data = response.json()
    assert data["needs_human_review"] is True
    assert isinstance(data["review_id"], int)

    pending_response = client.get("/reviews/pending")
    assert pending_response.status_code == 200
    pending = pending_response.json()
    assert pending["count"] == 1
    assert pending["items"][0]["id"] == data["review_id"]
    assert pending["items"][0]["status"] == "pending"
    assert "extracted_text" not in pending["items"][0]

    detail_response = client.get(f"/reviews/{data['review_id']}")
    assert detail_response.status_code == 200
    assert detail_response.json()["extraction"]["total"] == 108.25

    decision_response = client.patch(
        f"/reviews/{data['review_id']}",
        json={
            "status": "approved",
            "reviewer_notes": "Verified against the source document.",
            "corrected_fields": {"total": 108.25},
        },
    )
    assert decision_response.status_code == 200
    reviewed = decision_response.json()
    assert reviewed["status"] == "approved"
    assert reviewed["reviewer_notes"] == "Verified against the source document."
    assert reviewed["corrected_fields"] == {"total": 108.25}
    assert reviewed["reviewed_at"] is not None

    assert client.get("/reviews/pending").json()["count"] == 0

    second_decision = client.patch(
        f"/reviews/{data['review_id']}",
        json={"status": "rejected"},
    )
    assert second_decision.status_code == 409


def test_review_queue_returns_404_for_unknown_item():
    response = client.get("/reviews/999999")
    assert response.status_code == 404
    assert response.json()["detail"] == "Review item not found."


def test_auto_processed_document_is_not_added_to_review_queue(monkeypatch):
    stub_pdf_pipeline(monkeypatch, 0.99)

    response = client.post("/documents/extract", files=make_pdf_upload())

    assert response.status_code == 200
    assert response.json()["needs_human_review"] is False
    assert response.json()["review_id"] is None
    assert client.get("/reviews/pending").json()["count"] == 0


def test_corrupted_pdf_is_rejected_before_classifier(monkeypatch):
    def classifier_must_not_run(file_bytes):
        pytest.fail("Classifier should not run for a corrupted PDF.")

    monkeypatch.setattr(main, "classify_pdf_first_page", classifier_must_not_run)

    response = client.post(
        "/documents/extract",
        files={"file": ("corrupted.pdf", b"%PDF-not-a-valid-pdf", "application/pdf")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "The uploaded PDF is invalid or corrupted."


def test_pdf_over_page_limit_is_rejected_before_classifier(monkeypatch):
    document = pymupdf.open()
    for _ in range(main.MAX_PDF_PAGES + 1):
        document.new_page()
    pdf_bytes = document.tobytes()
    document.close()

    def classifier_must_not_run(file_bytes):
        pytest.fail("Classifier should not run for a PDF over the page limit.")

    monkeypatch.setattr(main, "classify_pdf_first_page", classifier_must_not_run)

    response = client.post(
        "/documents/extract",
        files={"file": ("too-many-pages.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        f"PDFs are limited to {main.MAX_PDF_PAGES} pages."
    )


def test_encrypted_pdf_is_rejected_before_classifier(monkeypatch):
    document = pymupdf.open()
    document.new_page()
    pdf_bytes = document.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner-password",
        user_pw="user-password",
    )
    document.close()

    def classifier_must_not_run(file_bytes):
        pytest.fail("Classifier should not run for a password-protected PDF.")

    monkeypatch.setattr(main, "classify_pdf_first_page", classifier_must_not_run)

    response = client.post(
        "/documents/extract",
        files={"file": ("encrypted.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Password-protected PDFs are not supported."
    )
