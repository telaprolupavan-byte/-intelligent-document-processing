import os
import sqlite3
from io import BytesIO
from typing import Any, Literal

import pymupdf
import pytesseract
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from PIL import Image, UnidentifiedImageError

from idp.classifier.predict import load_model, predict_pil_image
from idp.extraction import extract_structured_fields
from idp import review_queue


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
MAX_PDF_PAGES = 10
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG"}
CLASSIFICATION_REVIEW_THRESHOLD = float(
    os.getenv("IDP_CLASSIFICATION_REVIEW_THRESHOLD", "0.80")
)

# Tesseract is normally discovered through PATH. Set TESSERACT_CMD only
# when the executable is installed in a non-standard location.
TESSERACT_CMD = os.getenv("TESSERACT_CMD")
if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD


# --------------------------------------------------
# FastAPI application and lazy model loading
# --------------------------------------------------

app = FastAPI(
    title="Intelligent Document Processing API",
    description=(
        "Classify invoices, receipts, and purchase orders, "
        "then extract document text using OCR."
    ),
    version="0.2.0",
)

# Loading the model at import time makes health checks and tests depend on
# a local checkpoint. Load it only when a document needs classification.
classifier_model = None
classifier_class_names = None


def get_classifier():
    """Load the classifier once per application process."""
    global classifier_model, classifier_class_names

    if classifier_model is None or classifier_class_names is None:
        try:
            classifier_model, classifier_class_names = load_model()
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Classifier checkpoint is unavailable. Configure "
                    "IDP_CLASSIFIER_CHECKPOINT or train the classifier first."
                ),
            ) from exc

    return classifier_model, classifier_class_names


# --------------------------------------------------
# Health check
# --------------------------------------------------

@app.get("/health")
def health_check():
    """Liveness endpoint; does not require the model artifact."""
    return {
        "status": "healthy",
        "service": "idp-api",
    }




class ReviewDecision(BaseModel):
    status: Literal["approved", "rejected"]
    reviewer_notes: str | None = Field(default=None, max_length=2000)
    corrected_fields: dict[str, Any] | None = None


def _review_store_unavailable(exc: Exception) -> HTTPException:
    return HTTPException(
        status_code=503,
        detail="The human-review queue is temporarily unavailable.",
    )


# --------------------------------------------------
# Human-review queue
# --------------------------------------------------

@app.get("/reviews/pending")
def list_pending_reviews(limit: int = Query(default=100, ge=1, le=500)):
    try:
        items = review_queue.list_pending_reviews(limit=limit)
    except (sqlite3.Error, OSError) as exc:
        raise _review_store_unavailable(exc) from exc

    return {"count": len(items), "items": items}


@app.get("/reviews/{review_id}")
def get_review(review_id: int):
    try:
        item = review_queue.get_review(review_id)
    except (sqlite3.Error, OSError) as exc:
        raise _review_store_unavailable(exc) from exc

    if item is None:
        raise HTTPException(status_code=404, detail="Review item not found.")
    return item


@app.patch("/reviews/{review_id}")
def resolve_review(review_id: int, decision: ReviewDecision):
    try:
        existing = review_queue.get_review(review_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="Review item not found.")
        if existing["status"] != "pending":
            raise HTTPException(
                status_code=409,
                detail="Review item has already been resolved.",
            )

        updated = review_queue.resolve_review(
            review_id,
            status=decision.status,
            reviewer_notes=decision.reviewer_notes,
            corrected_fields=decision.corrected_fields,
        )
    except (sqlite3.Error, OSError) as exc:
        raise _review_store_unavailable(exc) from exc

    if updated is None:
        raise HTTPException(
            status_code=409,
            detail="Review item has already been resolved.",
        )
    return updated


# --------------------------------------------------
# Image OCR
# --------------------------------------------------

def extract_image_text(file_bytes: bytes) -> str:
    try:
        image = Image.open(BytesIO(file_bytes))
        image.verify()

        # verify() invalidates the image object, so reopen the bytes.
        image = Image.open(BytesIO(file_bytes))

        if image.format not in ALLOWED_IMAGE_FORMATS:
            raise HTTPException(
                status_code=400,
                detail="Only PNG and JPEG images are supported.",
            )

        image = image.convert("RGB")
        return pytesseract.image_to_string(image, lang="eng")

    except UnidentifiedImageError:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid image.",
        )

    except pytesseract.TesseractNotFoundError:
        raise HTTPException(
            status_code=500,
            detail="Tesseract OCR executable was not found.",
        )

    except pytesseract.TesseractError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Tesseract OCR failed: {exc}",
        )


# --------------------------------------------------
# PDF validation, classification, and OCR
# --------------------------------------------------

def validate_pdf(file_bytes: bytes) -> int:
    """Reject unsupported PDFs before loading the classifier or running OCR."""
    try:
        with pymupdf.open(stream=file_bytes, filetype="pdf") as document:
            if document.is_encrypted:
                raise HTTPException(
                    status_code=400,
                    detail="Password-protected PDFs are not supported.",
                )

            page_count = len(document)
            if page_count == 0:
                raise HTTPException(
                    status_code=400,
                    detail="The PDF contains no pages.",
                )

            if page_count > MAX_PDF_PAGES:
                raise HTTPException(
                    status_code=400,
                    detail=f"PDFs are limited to {MAX_PDF_PAGES} pages.",
                )

            return page_count

    except pymupdf.FileDataError as exc:
        raise HTTPException(
            status_code=400,
            detail="The uploaded PDF is invalid or corrupted.",
        ) from exc


def classify_pdf_first_page(file_bytes: bytes) -> dict:
    try:
        with pymupdf.open(stream=file_bytes, filetype="pdf") as document:
            if len(document) == 0:
                raise HTTPException(
                    status_code=400,
                    detail="The PDF contains no pages.",
                )

            pixmap = document[0].get_pixmap(dpi=200, alpha=False)
            image = Image.open(BytesIO(pixmap.tobytes("png"))).convert("RGB")

            model, class_names = get_classifier()
            return predict_pil_image(image, model, class_names)

    except pymupdf.FileDataError:
        raise HTTPException(
            status_code=400,
            detail="The uploaded PDF is invalid or corrupted.",
        )


def extract_pdf_text(file_bytes: bytes) -> tuple[str, int]:
    try:
        with pymupdf.open(stream=file_bytes, filetype="pdf") as document:
            if document.is_encrypted:
                raise HTTPException(
                    status_code=400,
                    detail="Password-protected PDFs are not supported.",
                )

            page_count = len(document)
            if page_count == 0:
                raise HTTPException(
                    status_code=400,
                    detail="The PDF contains no pages.",
                )

            if page_count > MAX_PDF_PAGES:
                raise HTTPException(
                    status_code=400,
                    detail=f"PDFs are limited to {MAX_PDF_PAGES} pages.",
                )

            extracted_pages = []
            for page in document:
                pixmap = page.get_pixmap(dpi=200, alpha=False)
                image = Image.open(BytesIO(pixmap.tobytes("png"))).convert("RGB")
                extracted_pages.append(
                    pytesseract.image_to_string(image, lang="eng")
                )

            return "\n\n".join(extracted_pages), page_count

    except pymupdf.FileDataError:
        raise HTTPException(
            status_code=400,
            detail="The uploaded PDF is invalid or corrupted.",
        )

    except pytesseract.TesseractNotFoundError:
        raise HTTPException(
            status_code=500,
            detail="Tesseract OCR executable was not found.",
        )

    except pytesseract.TesseractError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Tesseract OCR failed: {exc}",
        )


# --------------------------------------------------
# Document upload and extraction API
# --------------------------------------------------

@app.post("/documents/extract")
async def extract_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="A filename is required.",
        )

    file_bytes = await file.read(MAX_FILE_SIZE + 1)

    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File exceeds the 10 MB upload limit.",
        )

    if not file_bytes:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    if file_bytes.startswith(b"%PDF-"):
        document_type = "pdf"
        validate_pdf(file_bytes)
        classification = classify_pdf_first_page(file_bytes)
        extracted_text, page_count = extract_pdf_text(file_bytes)

    else:
        document_type = "image"

        try:
            image = Image.open(BytesIO(file_bytes))
            image.verify()
            image = Image.open(BytesIO(file_bytes))

            if image.format not in ALLOWED_IMAGE_FORMATS:
                raise HTTPException(
                    status_code=400,
                    detail="Only PNG and JPEG images are supported.",
                )

            image = image.convert("RGB")

        except UnidentifiedImageError:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is not a valid image.",
            )

        model, class_names = get_classifier()
        classification = predict_pil_image(image, model, class_names)
        extracted_text = extract_image_text(file_bytes)
        page_count = 1

    confidence = classification["confidence"]
    structured_extraction = extract_structured_fields(extracted_text)
    extraction_validation = structured_extraction["validation"]

    review_reasons = []
    if confidence < CLASSIFICATION_REVIEW_THRESHOLD:
        review_reasons.append("Low classification confidence")
    review_reasons.extend(extraction_validation["issues"])

    needs_human_review = bool(review_reasons)
    review_id = None

    if needs_human_review:
        try:
            review_item = review_queue.create_review(
                filename=file.filename,
                document_type=document_type,
                predicted_document_class=classification["predicted_document_class"],
                classification_confidence=confidence,
                review_reasons=review_reasons,
                extraction=structured_extraction["fields"],
                validation=extraction_validation,
            )
            review_id = review_item["id"]
        except (sqlite3.Error, OSError) as exc:
            raise _review_store_unavailable(exc) from exc

    return {
        "filename": file.filename,
        "document_type": document_type,
        "predicted_document_class": classification["predicted_document_class"],
        "classification_confidence": confidence,
        "classification_probabilities": classification["probabilities"],
        "extraction": structured_extraction["fields"],
        "validation": extraction_validation,
        "needs_human_review": needs_human_review,
        "review_reason": "; ".join(review_reasons) if review_reasons else None,
        "review_reasons": review_reasons,
        "review_id": review_id,
        "page_count": page_count,
        "extracted_text": extracted_text,
        "character_count": len(extracted_text),
    }
