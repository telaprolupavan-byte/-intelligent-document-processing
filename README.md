# Intelligent Document Processing (IDP)

A FastAPI service that accepts PDF, PNG, and JPEG documents, classifies them as invoices, receipts, or purchase orders, and extracts text using Tesseract OCR.

## Features

- ResNet18-based document image classification.
- PDF first-page classification and OCR across all PDF pages.
- PNG and JPEG classification and OCR.
- Upload size and PDF page-count limits.
- Deterministic baseline extraction of vendor, document number, dates, subtotal, tax, total, and currency from OCR text.
- Validation of required fields, date order, monetary totals, and currency consistency.
- Human-review reasons combining classifier confidence and extraction validation.
- Health endpoint that does not require loading the model checkpoint.
- Automated API tests.

## Architecture

```text
Client
  |
  | POST /documents/extract (PDF, PNG, JPEG)
  v
FastAPI upload validation
  |
  +--> PDF: render first page --> ResNet18 classifier
  |          |
  |          +--> render each page --> Tesseract OCR
  |
  +--> Image: validate and normalize --> ResNet18 classifier
             |
             +--> Tesseract OCR
  |
  v
Confidence review policy
  |
  v
JSON response (class, probabilities, structured fields, validation, review flag)
```

The PDF classifier currently classifies only the first page. OCR runs across every page. OCR text is passed through a deterministic, label-based parser. It extracts common fields when recognizable labels are present and returns null for fields it cannot identify. This is a baseline parser, not an LLM or a general-purpose document understanding model. The review decision is returned to the caller; this project does not yet persist review tasks or provide a human-review UI.

## Requirements

- Python 3.11 (Python 3.12 may also work with the pinned PyTorch stack).
- Tesseract OCR installed on the host.
- A trained classifier checkpoint at `artifacts/best_document_classifier_finetuned.pth`, or a path supplied through `IDP_CLASSIFIER_CHECKPOINT`.

Install Tesseract:

**macOS (Homebrew)**

```bash
brew install tesseract
```

**Ubuntu / Debian**

```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr
```

Tesseract is an operating-system dependency and is not installed by pip. It is normally discovered through `PATH`. Set `TESSERACT_CMD` if it is installed in a non-standard location.

## Setup

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The training and evaluation scripts expect this dataset layout:

```text
data/documents/
├── train/
│   ├── invoice/
│   ├── purchase_order/
│   └── receipt/
├── val/
│   ├── invoice/
│   ├── purchase_order/
│   └── receipt/
└── test/
    ├── invoice/
    ├── purchase_order/
    └── receipt/
```

Dataset files and model checkpoints are intentionally excluded from Git. After placing the dataset locally, train the model:

```bash
PYTHONPATH=src python -m idp.classifier.train
```

The training script writes the best checkpoint to `artifacts/best_document_classifier_finetuned.pth`. To use a checkpoint elsewhere:

```bash
export IDP_CLASSIFIER_CHECKPOINT="/absolute/path/to/model.pth"
```

## Run the API

```bash
PYTHONPATH=src uvicorn idp.main:app --reload
```

Useful endpoints:

- Health: `GET http://127.0.0.1:8000/health`
- Interactive API docs: `http://127.0.0.1:8000/docs`
- Extraction: `POST http://127.0.0.1:8000/documents/extract` using multipart form field `file`.

Example:

```bash
curl -X POST "http://127.0.0.1:8000/documents/extract" \
  -F "file=@/path/to/invoice.pdf"
```

## Human-review policy

The default threshold is 0.80. Documents with classification confidence strictly below the threshold receive:

```json
{
  "needs_human_review": true,
  "review_reason": "Low classification confidence"
}
```

A confidence equal to 0.80 does not trigger review. A document is also sent for review when required extracted fields (vendor, document number, document date, total) are missing, dates are invalid or out of order, the subtotal plus tax does not match the total, or explicit currency markers conflict. The API returns the extracted fields and validation issues so a downstream reviewer can understand why the document was flagged.

Configure the classification threshold with:

```bash
export IDP_CLASSIFICATION_REVIEW_THRESHOLD=0.85
```

The classifier's softmax score is a model confidence score, not a calibrated probability that the prediction is correct. The default threshold is a provisional workflow setting and should be tuned using representative, labeled production-like documents. The synthetic dataset is not evidence of production accuracy.

## Tests

The API tests do not require the model checkpoint because model loading is lazy and inference is stubbed where appropriate.

```bash
pytest -v
```

## Current limitations

- PDF classification uses only the first page; mixed-document or multi-document PDFs need page-level classification.
- Structured extraction is deterministic and label-based; real-world OCR layout variation may require additional parsing rules or a model-based extraction component.
- Low-confidence results are flagged but not stored in a review queue.
- Confidence is not calibrated, and the synthetic dataset is small. Evaluate with diverse real documents before production use.
- No authentication, authorization, durable storage, or production deployment configuration is included yet.
