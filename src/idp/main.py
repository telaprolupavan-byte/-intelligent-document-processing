

from io import BytesIO
from idp.classifier.predict import load_model, predict_pil_image

import pymupdf
import pytesseract

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

# Configure the Tesseract executable installed through MacPorts.
pytesseract.pytesseract.tesseract_cmd = "/opt/local/bin/tesseract"


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------
app = FastAPI(
    title="Intelligent Document Processing API",
    description="Extract text from invoices and receipts.",
    version="0.1.0",
)

# Load the trained document classifier once.
classifier_model, classifier_class_names = load_model()
# --------------------------------------------------
# Configuration
# --------------------------------------------------

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
MAX_PDF_PAGES = 10
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG"}


# --------------------------------------------------
# Health check
# --------------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "idp-api",
    }


# --------------------------------------------------
# Image OCR
# --------------------------------------------------

def extract_image_text(file_bytes: bytes) -> str:
    try:
        image = Image.open(BytesIO(file_bytes))
        image.verify()

        # Reopen because verify() invalidates the image object.
        image = Image.open(BytesIO(file_bytes))

        if image.format not in ALLOWED_IMAGE_FORMATS:
            raise HTTPException(
                status_code=400,
                detail="Only PNG and JPEG images are supported.",
            )

        image = image.convert("RGB")

        extracted_text = pytesseract.image_to_string(
            image,
            lang="eng",
        )

        return extracted_text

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

def classify_pdf_first_page(file_bytes: bytes) -> dict:
    try:
        with pymupdf.open(
            stream=file_bytes,
            filetype="pdf"
        ) as document:

            if len(document) == 0:
                raise HTTPException(
                    status_code=400,
                    detail="The PDF contains no pages."
                )

            first_page = document[0]

            pixmap = first_page.get_pixmap(
                dpi=200,
                alpha=False
            )

            image_bytes = pixmap.tobytes("png")

            image = Image.open(
                BytesIO(image_bytes)
            ).convert("RGB")

            return predict_pil_image(
                image,
                classifier_model,
                classifier_class_names
            )

    except pymupdf.FileDataError:
        raise HTTPException(
            status_code=400,
            detail="The uploaded PDF is invalid or corrupted."
        )



# --------------------------------------------------
# PDF text extraction using OCR
# --------------------------------------------------

def extract_pdf_text(file_bytes: bytes) -> tuple[str, int]:

    try:
        with pymupdf.open(
            stream=file_bytes,
            filetype="pdf",
        ) as document:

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

                # Render each PDF page into an image.
                pixmap = page.get_pixmap(
                    dpi=200,
                    alpha=False,
                )

                image_bytes = pixmap.tobytes("png")

                image = Image.open(
                    BytesIO(image_bytes)
                ).convert("RGB")

                # Run OCR on the rendered page.
                text = pytesseract.image_to_string(
                    image,
                    lang="eng",
                )

                extracted_pages.append(text)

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
            detail="A filename is required."
        )

    file_bytes = await file.read(MAX_FILE_SIZE + 1)

    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File exceeds the 10 MB upload limit."
        )

    if not file_bytes:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    if file_bytes.startswith(b"%PDF-"):
        document_type = "pdf"

        # Classify the first PDF page.
        classification = classify_pdf_first_page(file_bytes)

        # Extract text from all PDF pages.
        extracted_text, page_count = extract_pdf_text(file_bytes)

    else:
        document_type = "image"

        # Validate the image before classification.
        try:
            image = Image.open(BytesIO(file_bytes))
            image.verify()

            image = Image.open(BytesIO(file_bytes))

            if image.format not in ALLOWED_IMAGE_FORMATS:
                raise HTTPException(
                    status_code=400,
                    detail="Only PNG and JPEG images are supported."
                )

            image = image.convert("RGB")

        except UnidentifiedImageError:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is not a valid image."
            )

        # Classify the uploaded image.
        classification = predict_pil_image(
            image,
            classifier_model,
            classifier_class_names
        )

        # Extract text using OCR.
        extracted_text = extract_image_text(file_bytes)

        page_count = 1

    return {
        "filename": file.filename,
        "document_type": document_type,
        "predicted_document_class": classification["predicted_document_class"],
        "classification_confidence": classification["confidence"],
        "classification_probabilities": classification["probabilities"],
        "needs_human_review": classification["confidence"] < 0.80,
        "review_reason": (
            "Low classification confidence"
            if classification["confidence"] < 0.80
            else None
        ),
        "page_count": page_count,
        "extracted_text": extracted_text,
        "character_count": len(extracted_text)
    }
