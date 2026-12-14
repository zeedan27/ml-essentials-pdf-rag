"""CLI to extract the PDF, transcribe figures via Gemini Vision, and build the hybrid index."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from src.config import Settings, get_settings
from src.ingest.chunker import build_chunks
from src.ingest.pdf_extractor import PDFUnreadableError, extract_pdf
from src.llm.gemini_client import GeminiClient
from src.retrieval.hybrid_store import HybridStore


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_figure_cache(cache_path: Path) -> dict[str, dict[str, object]]:
    """Load saved figure descriptions from JSON if present."""
    if not cache_path.exists():
        return {}
    data = json.loads(cache_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return {}
    return {str(k): v for k, v in data.items() if isinstance(v, dict)}


def ensure_index(
    settings: Settings | None = None,
    refresh_figures: bool = False,
    rebuild_index: bool = False,
) -> HybridStore:
    """Build or load the HybridStore, transcribing missing figures when needed."""
    cfg = settings or get_settings()
    pdf_path = cfg.resolve_pdf_path()
    if not pdf_path.exists() or not pdf_path.is_file():
        raise PDFUnreadableError(f"PDF file not found: {pdf_path}")
    figures_cache_path = Path(cfg.figures_cache_path)
    figures_dir = Path(cfg.figures_image_dir)
    tables_dir = Path(cfg.tables_image_dir)
    index_dir = Path(cfg.index_dir)

    pdf_sha = _sha256_file(pdf_path)
    fig_sha = _sha256_file(figures_cache_path) if figures_cache_path.exists() else "none"

    if not rebuild_index and not refresh_figures and (index_dir / "manifest.json").exists():
        try:
            store = HybridStore.load(index_dir)
            if (
                store.manifest.get("pdf_sha256") == pdf_sha
                and store.manifest.get("figures_sha256") == fig_sha
                and store.manifest.get("embedding_model") == cfg.gemini_embedding_model
            ):
                return store
        except (FileNotFoundError, ValueError, json.JSONDecodeError):
            pass

    extracted = extract_pdf(pdf_path, figures_dir=figures_dir, tables_dir=tables_dir)
    fig_cache = {} if refresh_figures else load_figure_cache(figures_cache_path)

    client = GeminiClient(
        api_key=cfg.gemini_api_key,
        model=cfg.gemini_model,
        embedding_model=cfg.gemini_embedding_model,
    )

    missing_figs = [f for f in extracted.figures if f.figure_id not in fig_cache]
    if missing_figs:
        figures_cache_path.parent.mkdir(parents=True, exist_ok=True)
        for idx, fig in enumerate(missing_figs, start=1):
            print(f"[{idx}/{len(missing_figs)}] Transcribing {fig.label} (PDF p. {fig.page})...")
            img_bytes = Path(fig.image_path).read_bytes()
            fig_entry = client.describe_figure(
                image_bytes=img_bytes,
                label=fig.label,
                caption=fig.caption,
                section=fig.section,
                page=fig.page,
            )
            fig_entry["figure_id"] = fig.figure_id
            fig_entry["image_path"] = fig.image_path
            fig_cache[fig.figure_id] = fig_entry
            figures_cache_path.write_text(
                json.dumps(fig_cache, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            if idx < len(missing_figs):
                time.sleep(1.0)
        fig_sha = _sha256_file(figures_cache_path)

    chunks = build_chunks(extracted, figure_descriptions=fig_cache)
    print(f"Embedding {len(chunks)} chunks via {cfg.gemini_embedding_model}...")
    embeddings = client.embed_texts([c.content for c in chunks], batch_size=50)

    store = HybridStore.build(
        chunks=chunks,
        embeddings=embeddings,
        embedding_model=cfg.gemini_embedding_model,
        pdf_sha256=pdf_sha,
        figures_sha256=fig_sha,
    )
    store.save(index_dir)
    print(f"Index saved to {index_dir} ({len(chunks)} chunks).")
    return store


def main() -> None:
    """CLI entrypoint for building figure cache and vector index."""
    parser = argparse.ArgumentParser(description="Build PDF RAG figure cache and hybrid index.")
    parser.add_argument(
        "--refresh-figures", action="store_true", help="Re-transcribe all figures."
    )
    parser.add_argument(
        "--rebuild-index", action="store_true", help="Force rebuild of FAISS index."
    )
    args = parser.parse_args()
    ensure_index(refresh_figures=args.refresh_figures, rebuild_index=args.rebuild_index)


if __name__ == "__main__":
    main()
