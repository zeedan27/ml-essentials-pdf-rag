"""Seam tests for structure-aware chunking."""

from __future__ import annotations

from pathlib import Path

from src.ingest.chunker import _split_sentences_with_overlap, build_chunks
from src.ingest.pdf_extractor import extract_pdf

PDF_PATH = Path("data/raw/Machine_Learning_Essentials.pdf")


def test_build_chunks_preserves_atomic_units_and_metadata(tmp_path: Path) -> None:
    """Tables, figures, and worked examples stay intact with valid 1..48 PDF pages."""
    extracted = extract_pdf(
        PDF_PATH,
        figures_dir=tmp_path / "figs",
        tables_dir=tmp_path / "tabs",
    )
    fig_desc = {
        "figure_7_1_1": {
            "description": (
                "Two-level loan decision tree: Income > 40k then Debt ratio > 0.4 -> Reject."
            ),
            "extracted_facts": ["Income > 40k and debt ratio 0.5 -> Reject"],
        },
        "figure_1_5_1": None,
    }
    chunks = build_chunks(extracted, figure_descriptions=fig_desc)

    table_chunks = [c for c in chunks if c.type == "table"]
    figure_chunks = [c for c in chunks if c.type == "figure"]
    assert len(table_chunks) == 15
    assert len(figure_chunks) == 18

    for tc in table_chunks:
        assert tc.markdown_preview and "|" in tc.markdown_preview
        assert tc.image_path and Path(tc.image_path).exists()

    assert any(c.label.startswith("Definition ") for c in chunks)
    assert any(c.label == "Key Idea" for c in chunks)

    # Figure description merged into figure chunk
    f711 = next(c for c in figure_chunks if c.label == "Figure 7.1.1")
    assert "Debt ratio > 0.4 -> Reject" in f711.content
    assert f711.page == 33
    assert f711.section == "7.1 Decision Trees"

    # Worked Example on p. 16 stays in a single chunk
    worked_chunks = [c for c in chunks if "Worked Example: Reading a fitted model" in c.content]
    assert len(worked_chunks) == 1
    assert worked_chunks[0].page == 16
    assert worked_chunks[0].type == "formula"
    assert "intercept of 40" in worked_chunks[0].content
    assert "−1.5" in worked_chunks[0].content or "-1.5" in worked_chunks[0].content

    # All chunks have valid invariants
    seen_ids = set()
    for c in chunks:
        assert 1 <= c.page <= 48
        assert c.section.strip()
        assert c.content.strip()
        assert c.chunk_id not in seen_ids
        seen_ids.add(c.chunk_id)


def test_split_sentences_with_overlap_preserves_context() -> None:
    """Long prose splits along sentence boundaries with overlap tail."""
    sentences = [f"Sentence number {i} explains gradient descent step size." for i in range(12)]
    text = " ".join(sentences)
    parts = _split_sentences_with_overlap(text, max_chars=220, overlap_chars=80)
    assert len(parts) >= 3
    assert all(len(p) <= 220 for p in parts)
    # Last sentence of part 0 overlaps into start of part 1
    last_sent_p0 = parts[0].split(". ")[-1].rstrip(".")
    assert last_sent_p0 in parts[1]
