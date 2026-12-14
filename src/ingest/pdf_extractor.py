"""Deterministic PyMuPDF extractor for prose, booktabs tables, and vector figures."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from src.schemas import (
    ExtractedDocument,
    FigureArtifact,
    PageTextBlock,
    TableArtifact,
)

TABLE_CAPTION_RE = re.compile(r"^Table\s+([A-Z0-9]+\.[0-9]+\.[0-9]+)\.\s*(.*)", re.DOTALL)
FIGURE_CAPTION_RE = re.compile(r"^Figure\s+([A-Z0-9]+\.[0-9]+\.[0-9]+)\.\s*(.*)", re.DOTALL)
SECTION_HEADING_RE = re.compile(r"^((?:\d+\.[1-9]\d*|[A-Z]\.\d+))\s+(.+)$")


@dataclass
class _HeaderCluster:
    x0: float
    x1: float
    items: list[tuple[float, float, str]] = field(default_factory=list)


class PDFUnreadableError(RuntimeError):
    """Raised when the target PDF cannot be opened or parsed."""


def _dehyphenate(lines: list[str]) -> str:
    """Join wrapped lines while removing soft line-break hyphens."""
    out = ""
    for line in lines:
        part = line.strip()
        if not part:
            continue
        if not out:
            out = part
        elif out.endswith("-") and not out.endswith(" -") and part[0].islower():
            out = out[:-1] + part
        else:
            out = f"{out} {part}"
    return re.sub(r"\s+", " ", out).strip()


def _sanitize_id(label: str) -> str:
    """Convert 'Table A.1.1' or 'Figure 7.1.1' into a safe filename stem."""
    return re.sub(r"[^A-Za-z0-9]+", "_", label.strip()).strip("_").lower()


def _build_section_map(doc: pymupdf.Document) -> dict[int, list[tuple[float, str]]]:
    """Build per-page (y0, section_title) anchors from TOC bookmarks and headings."""
    toc = doc.get_toc()
    toc_titles_by_page: dict[int, list[str]] = {}
    for level, title, page_num in toc:
        if level == 2 and 1 <= page_num <= len(doc):
            clean = title.strip()
            if clean.lower() == "exercises":
                continue
            toc_titles_by_page.setdefault(page_num, []).append(clean)

    # Map TOC level-2 titles to numbered section headings found on each page
    anchors_by_page: dict[int, list[tuple[float, str]]] = {}
    current_section = "Front Matter"
    for page_idx in range(len(doc)):
        page_num = page_idx + 1
        page = doc[page_idx]
        page_anchors: list[tuple[float, str]] = []
        blocks = page.get_text("dict").get("blocks", [])
        toc_candidates = toc_titles_by_page.get(page_num, [])

        for block in blocks:
            if block.get("type") != 0:
                continue
            y0 = float(block["bbox"][1])
            if y0 < 40.0 or y0 > page.rect.height - 45.0:
                continue
            lines_text = []
            max_size = 0.0
            is_bold = False
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                line_str = "".join(s.get("text", "") for s in spans).strip()
                if line_str:
                    lines_text.append(line_str)
                for span in spans:
                    max_size = max(max_size, float(span.get("size", 0.0)))
                    if "Bold" in str(span.get("font", "")):
                        is_bold = True
            full_line = " ".join(lines_text).strip()
            match = SECTION_HEADING_RE.match(full_line)
            if match and is_bold and max_size >= 12.0:
                sec_num, sec_name = match.group(1), match.group(2).strip()
                canonical = f"{sec_num} {sec_name}"
                # Prefer exact TOC title suffix if available
                for cand in toc_candidates:
                    if cand.lower() == sec_name.lower():
                        canonical = f"{sec_num} {cand}"
                        break
                page_anchors.append((y0, canonical))
                current_section = canonical

        if not page_anchors:
            anchors_by_page[page_num] = [(0.0, current_section)]
        else:
            # Before first heading on page, use first heading if this is a chapter-start page
            first_y = page_anchors[0][0]
            if first_y > 80.0 and page_num > 1:
                has_chapter_title = any(
                    float(s.get("size", 0.0)) >= 20.0
                    for b in blocks
                    if b.get("type") == 0
                    for ln in b.get("lines", [])
                    for s in ln.get("spans", [])
                )
                intro_sec = (
                    page_anchors[0][1]
                    if has_chapter_title
                    else anchors_by_page[page_num - 1][-1][1]
                )
                anchors_by_page[page_num] = [(0.0, intro_sec)] + page_anchors
            else:
                anchors_by_page[page_num] = page_anchors

    return anchors_by_page


def _section_at_y(anchors: list[tuple[float, str]], y: float) -> str:
    """Return the active section title at vertical coordinate y on a page."""
    active = anchors[0][1]
    for anchor_y, title in anchors:
        if anchor_y <= y + 6.0:
            active = title
        else:
            break
    return active


def _horizontal_rules(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Return horizontal booktabs-style rules on the page sorted top-to-bottom."""
    rules: list[pymupdf.Rect] = []
    for drawing in page.get_drawings():
        rect = drawing.get("rect")
        if rect is None:
            continue
        if abs(rect.y1 - rect.y0) < 3.0 and (rect.x1 - rect.x0) > 100.0:
            # Deduplicate nearly identical y rules
            if not any(abs(r.y0 - rect.y0) < 2.0 and abs(r.x0 - rect.x0) < 5.0 for r in rules):
                rules.append(rect)
    rules.sort(key=lambda r: r.y0)
    return rules


def _cluster_header_columns(
    header_words: list[tuple[float, float, float, float, str]],
) -> list[tuple[float, float, str]]:
    """Cluster multi-line header words into (col_x0, col_x1, header_text) columns."""
    if not header_words:
        return []

    # Step 1: group into visual lines and merge adjacent words with small gaps
    sorted_by_y = sorted(header_words, key=lambda w: (w[1], w[0]))
    lines: list[list[tuple[float, float, float, float, str]]] = []
    for word in sorted_by_y:
        if not lines or abs(word[1] - lines[-1][0][1]) > 4.5:
            lines.append([word])
        else:
            lines[-1].append(word)

    phrases: list[tuple[float, float, float, str]] = []
    for line in lines:
        line.sort(key=lambda w: w[0])
        cur_x0, cur_y0, cur_x1, _, cur_txt = line[0]
        for w in line[1:]:
            if w[0] - cur_x1 <= 7.5:
                cur_x1 = max(cur_x1, w[2])
                cur_txt = f"{cur_txt} {w[4]}"
            else:
                phrases.append((cur_x0, cur_x1, cur_y0, cur_txt))
                cur_x0, cur_y0, cur_x1, _, cur_txt = w
        phrases.append((cur_x0, cur_x1, cur_y0, cur_txt))

    # Step 2: cluster phrases with overlapping horizontal intervals
    phrases.sort(key=lambda p: p[0])
    clusters: list[_HeaderCluster] = []
    for px0, px1, py0, ptxt in phrases:
        placed = False
        for cl in clusters:
            if px0 <= cl.x1 + 3.0 and px1 >= cl.x0 - 3.0:
                cl.x0 = min(cl.x0, px0)
                cl.x1 = max(cl.x1, px1)
                cl.items.append((py0, px0, ptxt))
                placed = True
                break
        if not placed:
            clusters.append(_HeaderCluster(x0=px0, x1=px1, items=[(py0, px0, ptxt)]))

    clusters.sort(key=lambda c: c.x0)
    columns: list[tuple[float, float, str]] = []
    for cl in clusters:
        items = sorted(cl.items, key=lambda it: (it[0], it[1]))
        text = _dehyphenate([it[2] for it in items])
        columns.append((cl.x0, cl.x1, text))
    return columns


def _assign_column(
    wx0: float, wx1: float, columns: list[tuple[float, float, str]]
) -> int:
    """Assign a body word to the best-matching header column index."""
    best_idx = 0
    best_overlap = -1.0
    for idx, (cx0, cx1, _) in enumerate(columns):
        overlap = min(wx1, cx1) - max(wx0, cx0)
        if overlap > best_overlap:
            best_overlap = overlap
            best_idx = idx
    if best_overlap > -2.0:
        return best_idx

    # Fallback: nearest column center
    w_mid = (wx0 + wx1) / 2.0
    return min(
        range(len(columns)),
        key=lambda i: abs(w_mid - (columns[i][0] + columns[i][1]) / 2.0),
    )


def _extract_booktabs_table(
    page: pymupdf.Page,
    caption_bbox: tuple[float, float, float, float],
    caption_text: str,
    label: str,
    section: str,
    page_num: int,
    tables_dir: Path,
) -> tuple[TableArtifact, pymupdf.Rect] | None:
    """Parse a booktabs table immediately below its caption using horizontal rules."""
    rules = [r for r in _horizontal_rules(page) if r.y0 >= caption_bbox[1] + 4.0]
    if not rules:
        return None

    single_rule_matrix = len(rules) == 1
    if single_rule_matrix:
        mid_rule = rules[0]
        table_rect = pymupdf.Rect(
            mid_rule.x0 - 18.0,
            caption_bbox[1] - 4.0,
            mid_rule.x1 + 6.0,
            mid_rule.y0 + 38.0,
        )
        words = [
            (float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4]))
            for w in page.get_text("words")
            if (mid_rule.x0 + 2.0) <= w[0] <= (mid_rule.x1 + 10.0)
            and (caption_bbox[3] - 1.0) <= w[1] <= (mid_rule.y0 + 36.0)
        ]
        header_words = [w for w in words if (mid_rule.y0 - 16.0) <= w[1] < mid_rule.y0 - 1.0]
        body_words = [w for w in words if w[1] >= mid_rule.y0 - 1.0]
        columns = [(mid_rule.x0 + 2.0, mid_rule.x0 + 52.0, "Actual")] + _cluster_header_columns(
            header_words
        )
        top_rule = mid_rule
    else:
        top_rule = rules[0]
        if len(rules) >= 3 and (rules[2].y0 - rules[1].y0) > 10.0:
            mid_rule = rules[1]
            bottom_rule = rules[2]
        else:
            mid_rule = rules[0]
            bottom_rule = rules[1]

        table_rect = pymupdf.Rect(
            min(top_rule.x0, bottom_rule.x0) - 6.0,
            caption_bbox[1] - 4.0,
            max(top_rule.x1, bottom_rule.x1) + 6.0,
            bottom_rule.y1 + 6.0,
        )

        words = [
            (float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4]))
            for w in page.get_text("words")
            if (top_rule.x0 - 10.0) <= w[0] <= (top_rule.x1 + 10.0)
            and (top_rule.y0 - 2.0) <= w[1] <= (bottom_rule.y0 + 2.0)
        ]

        if mid_rule.y0 > top_rule.y0 + 3.0:
            header_words = [w for w in words if w[1] < mid_rule.y0 - 1.0]
            body_words = [w for w in words if w[1] >= mid_rule.y0 - 1.0]
        else:
            # Fallback if only 2 rules exist: first visual line is header
            words.sort(key=lambda w: w[1])
            first_y = words[0][1] if words else top_rule.y0
            header_words = [w for w in words if abs(w[1] - first_y) <= 12.0]
            body_words = [w for w in words if abs(w[1] - first_y) > 12.0]

        columns = _cluster_header_columns(header_words)

    if not columns:
        return None

    # Merge any split header fragment (e.g. justified 'to' in 'Scales to') that has no body words
    if len(columns) > 1 and body_words:
        merged_cols: list[tuple[float, float, str]] = []
        for cx0, cx1, htxt in columns:
            has_body = any(w[0] <= cx1 + 3.0 and w[2] >= cx0 - 3.0 for w in body_words)
            if not has_body and merged_cols:
                px0, px1, ptxt = merged_cols[-1]
                # Re-sort all header words belonging to this merged interval by (y0, x0)
                new_x0, new_x1 = min(px0, cx0), max(px1, cx1)
                col_words = sorted(
                    [w for w in header_words if w[0] <= new_x1 + 2.0 and w[2] >= new_x0 - 2.0],
                    key=lambda w: (round(w[1] / 4.5), w[0]),
                )
                merged_cols[-1] = (new_x0, new_x1, _dehyphenate([w[4] for w in col_words]))
            else:
                merged_cols.append((cx0, cx1, htxt))
        columns = merged_cols

    # Detect unlabelled first column (e.g. Table 3.5.1, 4.4.1, 6.2.1, 7.2.1)
    if body_words and columns:
        first_hdr_x0 = columns[0][0]
        left_body = [w for w in body_words if w[2] < first_hdr_x0 - 8.0]
        if left_body:
            left_x0 = min(w[0] for w in left_body)
            left_x1 = max(w[2] for w in left_body)
            columns = [(left_x0, left_x1, "Criterion"), *columns]

    # Find true whitespace gutters between adjacent columns using body-word x-intervals
    col_bounds: list[tuple[float, float, str]] = []
    splits: list[float] = [top_rule.x0 - 8.0]
    for idx in range(len(columns) - 1):
        c_left_center = (columns[idx][0] + columns[idx][1]) / 2.0
        c_right_center = (columns[idx + 1][0] + columns[idx + 1][1]) / 2.0
        lo = min(c_left_center, columns[idx][1]) - 2.0
        hi = max(c_right_center, columns[idx + 1][0]) + 2.0
        # Sample candidate x positions and pick the one with zero (or fewest) crossing body words
        best_x = (columns[idx][1] + columns[idx + 1][0]) / 2.0
        best_hits = 10**9
        step = 1.0
        x = lo
        candidates: list[tuple[int, float]] = []
        while x <= hi:
            hits = sum(1 for w in body_words if w[0] - 0.5 <= x <= w[2] + 0.5)
            candidates.append((hits, x))
            if hits < best_hits:
                best_hits = hits
            x += step
        min_pts = [cx for hits, cx in candidates if hits == best_hits]
        if min_pts:
            # Pick center of the widest contiguous zero/min-hit gutter
            best_x = (min_pts[0] + min_pts[-1]) / 2.0
        splits.append(best_x)
    splits.append(top_rule.x1 + 8.0)

    for idx, (_cx0, _cx1, htxt) in enumerate(columns):
        col_bounds.append((splits[idx], splits[idx + 1], htxt))

    # Group body words into visual lines
    body_words.sort(key=lambda w: (w[1], w[0]))
    visual_lines: list[tuple[float, list[list[str]]]] = []
    for w in body_words:
        col_idx = _assign_column(w[0], w[2], col_bounds)
        if not visual_lines or abs(w[1] - visual_lines[-1][0]) > 4.2:
            cells: list[list[str]] = [[] for _ in col_bounds]
            cells[col_idx].append(w[4])
            visual_lines.append((w[1], cells))
        else:
            visual_lines[-1][1][col_idx].append(w[4])

    # Merge wrapped visual lines into logical rows
    logical_rows: list[list[list[str]]] = []
    prev_y: float | None = None
    for line_y, cells in visual_lines:
        has_col0 = bool(cells[0])
        non_empty_cols = sum(1 for c in cells if c)
        is_new_row = False
        if not logical_rows:
            is_new_row = True
        elif has_col0:
            prev_row = logical_rows[-1]
            prev_col0_text = " ".join(prev_row[0]).strip()
            prev_non_empty = sum(1 for c in prev_row if c)
            gap = line_y - (prev_y or line_y)
            # Merge wrapped col-0 lines (e.g. "Linear / logistic" + "regression")
            if prev_col0_text.endswith("-") and gap < 14.0:
                is_new_row = False
            elif non_empty_cols <= 2 and prev_non_empty >= 3 and gap < 11.5:
                is_new_row = False
            elif prev_non_empty >= 2 and non_empty_cols >= 2:
                is_new_row = True
            elif gap >= 13.0:
                is_new_row = True
        if is_new_row:
            logical_rows.append([[ " ".join(c) ] if c else [] for c in cells])
        else:
            for c_idx, c_words in enumerate(cells):
                if c_words:
                    logical_rows[-1][c_idx].append(" ".join(c_words))
        prev_y = line_y

    headers = [c[2] for c in col_bounds]
    rows: list[list[str]] = [
        [_dehyphenate(cell_lines) for cell_lines in row_cells]
        for row_cells in logical_rows
    ]

    # Build GitHub-Flavored Markdown table & natural-language row summaries
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"
    body_lines = ["| " + " | ".join(r) + " |" for r in rows]
    markdown = "\n".join([header_line, sep_line, *body_lines])

    row_summaries: list[str] = []
    for r in rows:
        pairs = [f"{h}={v}" for h, v in zip(headers[1:], r[1:], strict=False) if v]
        row_summaries.append(f"{r[0]}: {', '.join(pairs)}" if pairs else r[0])

    # Render 200-DPI cropped table PNG
    tables_dir.mkdir(parents=True, exist_ok=True)
    table_id = _sanitize_id(label)
    image_path = tables_dir / f"{table_id}.png"
    clip = table_rect & page.rect
    page.get_pixmap(clip=clip, dpi=200).save(str(image_path))

    artifact = TableArtifact(
        table_id=table_id,
        label=label,
        caption=caption_text,
        section=section,
        page=page_num,
        headers=headers,
        rows=rows,
        markdown=markdown,
        row_summaries=row_summaries,
        image_path=image_path.as_posix(),
    )
    return artifact, table_rect


def extract_pdf(
    pdf_path: Path,
    figures_dir: Path = Path("data/processed/figures"),
    tables_dir: Path = Path("data/processed/tables"),
) -> ExtractedDocument:
    """Extract all prose, intact booktabs tables, and vector figures from the PDF."""
    if not pdf_path.exists() or not pdf_path.is_file():
        raise PDFUnreadableError(f"PDF file not found: {pdf_path}")

    try:
        doc = pymupdf.open(str(pdf_path))
    except Exception as exc:
        raise PDFUnreadableError(f"Failed to open PDF '{pdf_path}': {exc}") from exc

    try:
        total_pages = len(doc)
        if total_pages == 0:
            raise PDFUnreadableError(f"PDF '{pdf_path}' has 0 pages.")

        section_map = _build_section_map(doc)
        tables: list[TableArtifact] = []
        figures: list[FigureArtifact] = []
        text_blocks: list[PageTextBlock] = []

        for page_idx in range(total_pages):
            page_num = page_idx + 1
            page = doc[page_idx]
            anchors = section_map[page_num]
            raw_blocks = page.get_text("blocks")
            excluded_rects: list[pymupdf.Rect] = []

            # 1. Extract tables on page
            for blk in raw_blocks:
                bx0, by0, bx1, by1, btext, *_ = blk
                clean_blk = " ".join(str(btext).split())
                t_match = TABLE_CAPTION_RE.match(clean_blk)
                if not t_match:
                    continue
                label = f"Table {t_match.group(1)}"
                section = _section_at_y(anchors, float(by0))
                parsed = _extract_booktabs_table(
                    page=page,
                    caption_bbox=(float(bx0), float(by0), float(bx1), float(by1)),
                    caption_text=clean_blk,
                    label=label,
                    section=section,
                    page_num=page_num,
                    tables_dir=tables_dir,
                )
                if parsed is not None:
                    artifact, table_rect = parsed
                    tables.append(artifact)
                    excluded_rects.append(table_rect)

            # 2. Extract vector figures on page
            # Sort raw blocks top-to-bottom to find nearest non-figure block above each caption
            sorted_blocks = sorted(raw_blocks, key=lambda b: float(b[1]))
            fig_captions: list[tuple[pymupdf.Rect, str, str]] = []
            for blk in sorted_blocks:
                bx0, by0, bx1, by1, btext, *_ = blk
                clean_blk = " ".join(str(btext).split())
                f_match = FIGURE_CAPTION_RE.match(clean_blk)
                if f_match:
                    fig_captions.append(
                        (
                            pymupdf.Rect(float(bx0), float(by0), float(bx1), float(by1)),
                            f"Figure {f_match.group(1)}",
                            clean_blk,
                        )
                    )

            # Use dict blocks so we can inspect span font sizes above figures
            dict_blocks = page.get_text("dict").get("blocks", [])
            figures_dir.mkdir(parents=True, exist_ok=True)
            for cap_rect, label, cap_text in fig_captions:
                # Upper bound: bottom of nearest prose/table/heading block above figure
                top_y = 44.0
                for dblk in dict_blocks:
                    if dblk.get("type") != 0:
                        continue
                    bx0, by0, bx1, by1 = [float(v) for v in dblk["bbox"]]
                    if by1 >= cap_rect.y0 - 4.0 or by0 < 42.0:
                        continue
                    spans = [s for ln in dblk.get("lines", []) for s in ln.get("spans", [])]
                    b_clean = " ".join(str(s.get("text", "")) for s in spans).strip()
                    max_sz = max((float(s.get("size", 0.0)) for s in spans), default=0.0)
                    # Skip small figure axis ticks/labels (font size < 9.5pt)
                    is_prose = (
                        (max_sz >= 9.5 and len(b_clean) > 25)
                        or len(b_clean) > 75
                        or TABLE_CAPTION_RE.match(b_clean)
                        or FIGURE_CAPTION_RE.match(b_clean)
                        or SECTION_HEADING_RE.match(b_clean)
                    )
                    if is_prose:
                        top_y = max(top_y, by1 + 4.0)

                fig_rect = pymupdf.Rect(
                    36.0,
                    max(42.0, top_y),
                    page.rect.width - 36.0,
                    min(page.rect.height - 42.0, cap_rect.y1 + 4.0),
                )
                fig_id = _sanitize_id(label)
                img_path = figures_dir / f"{fig_id}.png"
                page.get_pixmap(clip=fig_rect & page.rect, dpi=200).save(str(img_path))

                figures.append(
                    FigureArtifact(
                        figure_id=fig_id,
                        label=label,
                        caption=cap_text,
                        section=_section_at_y(anchors, cap_rect.y0),
                        page=page_num,
                        image_path=img_path.as_posix(),
                    )
                )
                excluded_rects.append(fig_rect)

            # 3. Extract clean prose & formula blocks outside headers/footers/tables/figures
            for blk in sorted_blocks:
                bx0, by0, bx1, by1, btext, *_ = blk
                y0_f, y1_f = float(by0), float(by1)
                if y0_f < 42.0 or y1_f > page.rect.height - 42.0:
                    continue
                blk_rect = pymupdf.Rect(float(bx0), y0_f, float(bx1), y1_f)
                if any(blk_rect.intersects(ex) for ex in excluded_rects):
                    continue
                raw_lines = [ln.rstrip() for ln in str(btext).splitlines() if ln.strip()]
                cleaned = _dehyphenate(raw_lines)
                if not cleaned:
                    continue
                text_blocks.append(
                    PageTextBlock(
                        page=page_num,
                        section=_section_at_y(anchors, y0_f),
                        text=cleaned,
                        y0=y0_f,
                    )
                )

        return ExtractedDocument(
            total_pages=total_pages,
            tables=tables,
            figures=figures,
            text_blocks=text_blocks,
        )
    finally:
        doc.close()
