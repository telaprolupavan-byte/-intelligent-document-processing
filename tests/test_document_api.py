from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from idp import main


client = TestClient(main.app)


def make_pdf_upload():
    return {"file": ("sample.pdf", b"%PDF-test", "application/pdf")}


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


def stub_pdf_pipeline(monkeypatch, confidence):
    monkeypatch.setattr(
        main,
        "classify_pdf_first_page",
        lambda file_bytes: classification_result(confidence),
    )
    monkeypatch.setattr(
        main,
        "extract_pdf_text",
        lambda file_bytes: ("Sample invoice text", 1),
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
    assert data["extracted_text"] == "Sample invoice text"
    assert data["character_count"] == len("Sample invoice text")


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
        lambda file_bytes: "Invoice number 123",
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
    assert data["extracted_text"] == "Invoice number 123"
    assert data["page_count"] == 1
    assert data["needs_human_review"] is False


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
