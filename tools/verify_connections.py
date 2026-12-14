"""Minimal Phase 2 connectivity and dependency handshake script."""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np
import pymupdf
from google import genai
from google.genai import types
from pydantic_settings import BaseSettings, SettingsConfigDict
from rank_bm25 import BM25Okapi


class HandshakeSettings(BaseSettings):
    """Settings loaded strictly from environment or .env without exposing secrets."""

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"
    pdf_path: str = "data/raw/Machine_Learning_Essentials.pdf"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


def check_pdf(pdf_path: Path) -> pymupdf.Document:
    """Verify the reference textbook PDF opens and has 48 pages."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at {pdf_path}")
    doc = pymupdf.open(pdf_path)
    if len(doc) != 48:
        raise ValueError(f"Expected 48 pages, found {len(doc)}")
    print(f"PDF: OK ({len(doc)} pages)")
    return doc


def check_faiss_bm25() -> None:
    """Verify FAISS and BM25 in-memory indexing and top-1 retrieval."""
    vectors = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype="float32")
    index = faiss.IndexFlatIP(4)
    index.add(vectors)
    _, indices = index.search(np.array([[0.9, 0.1, 0.0, 0.0]], dtype="float32"), 1)
    assert int(indices[0][0]) == 0

    bm25 = BM25Okapi([["lasso", "regression", "zero"], ["ridge", "regression", "shrink"]])
    scores = bm25.get_scores(["lasso"])
    assert int(np.argmax(scores)) == 0
    print("FAISS+BM25: OK")


def check_gemini(settings: HandshakeSettings, doc: pymupdf.Document) -> None:
    """Verify Gemini text, vision, and embedding calls if GEMINI_API_KEY is set."""
    if not settings.gemini_api_key.strip():
        print("GEMINI: SKIPPED (GEMINI_API_KEY not set in .env)")
        return

    client = genai.Client(api_key=settings.gemini_api_key)

    text_resp = client.models.generate_content(
        model=settings.gemini_model,
        contents="Reply with exactly: OK",
    )
    print(f"GEMINI_TEXT ({settings.gemini_model}): OK ({(text_resp.text or '').strip()})")

    pix = doc[32].get_pixmap(clip=pymupdf.Rect(72, 72, 160, 160), dpi=72)
    png_bytes = pix.tobytes("png")
    vision_resp = client.models.generate_content(
        model=settings.gemini_model,
        contents=[
            types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
            "Describe what is in this small image in 5 words or fewer.",
        ],
    )
    print(f"GEMINI_VISION ({settings.gemini_model}): OK ({(vision_resp.text or '').strip()})")

    emb_resp = client.models.embed_content(
        model=settings.gemini_embedding_model,
        contents="machine learning",
    )
    dim = len(emb_resp.embeddings[0].values)
    print(f"GEMINI_EMBED ({settings.gemini_embedding_model}): OK (dim={dim})")


def main() -> None:
    """Run all connectivity checks."""
    settings = HandshakeSettings()
    doc = check_pdf(Path(settings.pdf_path))
    try:
        check_faiss_bm25()
        check_gemini(settings, doc)
    finally:
        doc.close()


if __name__ == "__main__":
    main()
