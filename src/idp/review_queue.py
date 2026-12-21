import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "artifacts" / "idp_reviews.sqlite3"
DB_PATH = Path(
    os.getenv("IDP_REVIEW_DB_PATH", str(DEFAULT_DB_PATH))
).expanduser()


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS document_reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            document_type TEXT NOT NULL,
            predicted_document_class TEXT NOT NULL,
            classification_confidence REAL NOT NULL,
            review_reasons_json TEXT NOT NULL,
            extraction_json TEXT NOT NULL,
            validation_json TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'approved', 'rejected')),
            reviewer_notes TEXT,
            corrected_fields_json TEXT,
            created_at TEXT NOT NULL,
            reviewed_at TEXT
        )
        """
    )
    connection.commit()
    return connection


def _serialize(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None

    return {
        "id": row["id"],
        "filename": row["filename"],
        "document_type": row["document_type"],
        "predicted_document_class": row["predicted_document_class"],
        "classification_confidence": row["classification_confidence"],
        "review_reasons": json.loads(row["review_reasons_json"]),
        "extraction": json.loads(row["extraction_json"]),
        "validation": json.loads(row["validation_json"]),
        "status": row["status"],
        "reviewer_notes": row["reviewer_notes"],
        "corrected_fields": (
            json.loads(row["corrected_fields_json"])
            if row["corrected_fields_json"] is not None
            else None
        ),
        "created_at": row["created_at"],
        "reviewed_at": row["reviewed_at"],
    }


def create_review(
    *,
    filename: str,
    document_type: str,
    predicted_document_class: str,
    classification_confidence: float,
    review_reasons: list[str],
    extraction: dict[str, Any],
    validation: dict[str, Any],
) -> dict[str, Any]:
    """Persist the minimum review metadata; original files and OCR text are not stored."""
    connection = _connect()
    try:
        cursor = connection.execute(
            """
            INSERT INTO document_reviews (
                filename,
                document_type,
                predicted_document_class,
                classification_confidence,
                review_reasons_json,
                extraction_json,
                validation_json,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                filename,
                document_type,
                predicted_document_class,
                classification_confidence,
                json.dumps(review_reasons),
                json.dumps(extraction),
                json.dumps(validation),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        connection.commit()
        row = connection.execute(
            "SELECT * FROM document_reviews WHERE id = ?",
            (cursor.lastrowid,),
        ).fetchone()
        result = _serialize(row)
        if result is None:
            raise RuntimeError("Review record could not be read after creation.")
        return result
    finally:
        connection.close()


def list_pending_reviews(limit: int = 100) -> list[dict[str, Any]]:
    connection = _connect()
    try:
        rows = connection.execute(
            """
            SELECT * FROM document_reviews
            WHERE status = 'pending'
            ORDER BY created_at ASC, id ASC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [item for row in rows if (item := _serialize(row)) is not None]
    finally:
        connection.close()


def get_review(review_id: int) -> dict[str, Any] | None:
    connection = _connect()
    try:
        row = connection.execute(
            "SELECT * FROM document_reviews WHERE id = ?",
            (review_id,),
        ).fetchone()
        return _serialize(row)
    finally:
        connection.close()


def resolve_review(
    review_id: int,
    *,
    status: str,
    reviewer_notes: str | None = None,
    corrected_fields: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Resolve a pending review as approved or rejected."""
    connection = _connect()
    try:
        cursor = connection.execute(
            """
            UPDATE document_reviews
            SET status = ?,
                reviewer_notes = ?,
                corrected_fields_json = ?,
                reviewed_at = ?
            WHERE id = ? AND status = 'pending'
            """,
            (
                status,
                reviewer_notes,
                (
                    json.dumps(corrected_fields)
                    if corrected_fields is not None
                    else None
                ),
                datetime.now(timezone.utc).isoformat(),
                review_id,
            ),
        )
        connection.commit()
        if cursor.rowcount == 0:
            return None

        row = connection.execute(
            "SELECT * FROM document_reviews WHERE id = ?",
            (review_id,),
        ).fetchone()
        return _serialize(row)
    finally:
        connection.close()
