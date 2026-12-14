"""Seam tests for PDF extraction against Machine_Learning_Essentials.pdf."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import Settings
from src.ingest.pdf_extractor import PDFUnreadableError, extract_pdf

PDF_PATH = Path("data/raw/Machine_Learning_Essentials.pdf")


def test_resolve_pdf_path_respects_explicit_override(tmp_path: Path) -> None:
    """Explicit nonexistent PDF_PATH must not silently fall back to CWD textbook."""
    missing = tmp_path / "custom_missing.pdf"
    settings = Settings(pdf_path=str(missing))
    assert settings.resolve_pdf_path() == missing


def test_extract_pdf_missing_file_raises_loudly(tmp_path: Path) -> None:
    """Missing PDF must fail loudly with PDFUnreadableError."""
    missing = tmp_path / "does_not_exist.pdf"
    with pytest.raises(PDFUnreadableError):
        extract_pdf(missing, figures_dir=tmp_path / "figs", tables_dir=tmp_path / "tabs")


def test_extract_pdf_counts_and_provenance(tmp_path: Path) -> None:
    """Extracts 48 pages, 15 intact tables, 18 figures, and accurate page/section metadata."""
    extracted = extract_pdf(
        PDF_PATH,
        figures_dir=tmp_path / "figs",
        tables_dir=tmp_path / "tabs",
    )

    assert extracted.total_pages == 48
    assert len(extracted.tables) == 15
    assert len(extracted.figures) == 18

    tables_by_label = {t.label: t for t in extracted.tables}
    figures_by_label = {f.label: f for f in extracted.figures}

    # Table A.1.1 (p. 47)
    t_a11 = tables_by_label["Table A.1.1"]
    assert t_a11.page == 47
    assert t_a11.section == "A.1 Algorithm Selection Guide"
    assert "Algorithm" in t_a11.headers
    assert "Scales to big data" in t_a11.headers
    big_data_idx = t_a11.headers.index("Scales to big data")
    row_map_a11 = {row[0].lower(): row for row in t_a11.rows}
    knn_key = next(k for k in row_map_a11 if "nearest" in k)
    svm_key = next(k for k in row_map_a11 if "kernel svm" in k)
    assert row_map_a11[knn_key][big_data_idx].lower() == "slow"
    assert row_map_a11[svm_key][big_data_idx].lower() == "slow"
    assert any("linear / logistic regression" in k for k in row_map_a11)
    assert Path(t_a11.image_path).exists()
    assert Path(t_a11.image_path).stat().st_size > 0

    # Table 3.5.1 (p. 18) has 4 columns including unlabelled Criterion column
    t_351 = tables_by_label["Table 3.5.1"]
    assert t_351.page == 18
    assert t_351.section == "3.5 Regularisation"
    assert len(t_351.headers) == 4
    row_map_351 = {row[0].lower(): row for row in t_351.rows}
    zero_key = next(k for k in row_map_351 if "exactly to zero" in k)
    ridge_idx = next(i for i, h in enumerate(t_351.headers) if "ridge" in h.lower())
    lasso_idx = next(i for i, h in enumerate(t_351.headers) if "lasso" in h.lower())
    assert row_map_351[zero_key][ridge_idx].lower() == "no"
    assert row_map_351[zero_key][lasso_idx].lower() == "yes"

    # Chapter 6 section attribution (lowercase k & unicode ï)
    assert figures_by_label["Figure 6.1.1"].section == "6.1 k-Nearest Neighbours"
    assert tables_by_label["Table 6.1.1"].section == "6.1 k-Nearest Neighbours"
    assert tables_by_label["Table 6.2.1"].section == "6.2 Naïve Bayes"

    # Figure 7.1.1 (p. 33)
    f_711 = figures_by_label["Figure 7.1.1"]
    assert f_711.page == 33
    assert f_711.section == "7.1 Decision Trees"
    assert "loan approval" in f_711.caption.lower()
    assert Path(f_711.image_path).exists()
    assert Path(f_711.image_path).stat().st_size > 0

    # Page 16 prose (not printed p. 12) and header exclusion
    p16_text = "\n".join(b.text for b in extracted.text_blocks if b.page == 16)
    assert "Worked Example: Reading a fitted model" in p16_text
    assert "intercept of 40" in p16_text
    assert "CHAPTER 3 LINEAR MODELS FOR REGRESSION" not in p16_text
