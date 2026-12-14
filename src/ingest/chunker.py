"""Structure-aware chunker that keeps tables, figures, formulas, and worked examples intact."""

from __future__ import annotations

import re
import zlib

from src.schemas import ChunkRecord, ExtractedDocument, SourceType

WORKED_EXAMPLE_RE = re.compile(r"^Worked Example:\s*([^\n.]+)", re.IGNORECASE)
DEFINITION_RE = re.compile(r"^(Definition\s+[0-9]+\.[0-9]+\.[0-9]+)\b")
KEY_IDEA_RE = re.compile(r"^Key Idea\b")
FORMULA_HINT_RE = re.compile(r"(=|∑|σ\(|P\(|ˆy|argmin|log\s*\(|exp\s*\()")

MAX_PROSE_CHARS = 1800
OVERLAP_CHARS = 320


def _split_sentences_with_overlap(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split long prose along sentence boundaries while preserving overlap."""
    if len(text) <= max_chars:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) > max_chars:
            if current:
                chunks.append(" ".join(current))
                current = []
                current_len = 0
            for start in range(0, len(sent), max_chars - overlap_chars):
                chunks.append(sent[start : start + max_chars])
            continue

        added_len = len(sent) + (1 if current else 0)
        if current_len + added_len > max_chars and current:
            chunks.append(" ".join(current))
            # Build overlap tail from trailing sentences
            overlap: list[str] = []
            ov_len = 0
            for prev_sent in reversed(current):
                if ov_len + len(prev_sent) + 1 <= overlap_chars:
                    overlap.insert(0, prev_sent)
                    ov_len += len(prev_sent) + 1
                else:
                    break
            current = overlap + [sent]
            current_len = sum(len(s) for s in current) + max(0, len(current) - 1)
        else:
            current.append(sent)
            current_len += added_len

    if current:
        chunks.append(" ".join(current))
    return chunks


def build_chunks(
    extracted: ExtractedDocument,
    figure_descriptions: dict[str, dict[str, object] | None] | None = None,
) -> list[ChunkRecord]:
    """Build atomic and structure-aware chunks from an ExtractedDocument."""
    chunks: list[ChunkRecord] = []
    fig_map = figure_descriptions or {}

    # 1. Atomic Table Chunks (never split)
    for tbl in extracted.tables:
        summary_block = "\n".join(f"- {row_s}" for row_s in tbl.row_summaries)
        content = (
            f"{tbl.caption}\n"
            f"Section: {tbl.section} (PDF Page {tbl.page})\n\n"
            f"{tbl.markdown}\n\n"
            f"Row summaries:\n{summary_block}"
        ).strip()
        chunks.append(
            ChunkRecord(
                chunk_id=f"table_{tbl.table_id}_p{tbl.page}",
                content=content,
                section=tbl.section,
                page=tbl.page,
                type="table",
                label=tbl.label,
                image_path=tbl.image_path,
                markdown_preview=tbl.markdown,
            )
        )

    # 2. Atomic Figure Chunks (never split)
    for fig in extracted.figures:
        saved = fig_map.get(fig.figure_id) or {}
        description = str(saved.get("description") or fig.description or "").strip()
        raw_facts = saved.get("extracted_facts") or fig.extracted_facts or []
        facts = [str(item).strip() for item in raw_facts if str(item).strip()] if isinstance(
            raw_facts, list
        ) else []

        parts = [f"{fig.caption}\nSection: {fig.section} (PDF Page {fig.page})"]
        if description:
            parts.append(f"Visual description: {description}")
        if facts:
            parts.append("Key facts from figure:\n" + "\n".join(f"- {f}" for f in facts))

        chunks.append(
            ChunkRecord(
                chunk_id=f"figure_{fig.figure_id}_p{fig.page}",
                content="\n\n".join(parts),
                section=fig.section,
                page=fig.page,
                type="figure",
                label=fig.label,
                image_path=fig.image_path,
            )
        )

    # 3. Group prose & atomic special blocks strictly within (page, section)
    grouped: dict[tuple[int, str], list[str]] = {}
    for blk in extracted.text_blocks:
        grouped.setdefault((blk.page, blk.section), []).append(blk.text)

    for (page_num, section), texts in grouped.items():
        sec_hash = zlib.crc32(section.encode("utf-8")) % 100000
        prose_buffer: list[str] = []
        unit_idx = 0

        def _flush_prose(
            buf: list[str],
            pno: int,
            sec: str,
            shash: int,
            start_idx: int,
        ) -> int:
            if not buf:
                return start_idx
            combined = "\n\n".join(buf)
            idx = start_idx
            for part in _split_sentences_with_overlap(combined, MAX_PROSE_CHARS, OVERLAP_CHARS):
                idx += 1
                chunks.append(
                    ChunkRecord(
                        chunk_id=f"p{pno}_{shash}_{idx}",
                        content=f"Section: {sec} (PDF Page {pno})\n{part}",
                        section=sec,
                        page=pno,
                        type="text",
                        label="",
                    )
                )
            return idx

        idx_t = 0
        while idx_t < len(texts):
            text = texts[idx_t]
            worked_m = WORKED_EXAMPLE_RE.match(text)
            def_m = DEFINITION_RE.match(text)
            key_m = KEY_IDEA_RE.match(text)
            is_standalone_formula = bool(
                FORMULA_HINT_RE.search(text) and len(text) <= 240
            )

            if worked_m:
                parts = [text]
                while idx_t + 1 < len(texts):
                    nxt = texts[idx_t + 1]
                    if (
                        WORKED_EXAMPLE_RE.match(nxt)
                        or DEFINITION_RE.match(nxt)
                        or KEY_IDEA_RE.match(nxt)
                    ):
                        break
                    # Consume body paragraph right after short title, or trailing formula lines
                    if (len(parts) == 1 and len(text) < 120) or (
                        FORMULA_HINT_RE.search(nxt) and len(nxt) <= 240
                    ):
                        parts.append(nxt)
                        idx_t += 1
                    else:
                        break
                text = "\n".join(parts)

            if worked_m or def_m or key_m or is_standalone_formula:
                unit_idx = _flush_prose(prose_buffer, page_num, section, sec_hash, unit_idx)
                prose_buffer = []
                unit_idx += 1
                if worked_m:
                    label = f"Worked Example: {worked_m.group(1).strip()}"
                    ctype: SourceType = "formula"
                elif def_m:
                    label = def_m.group(1).strip()
                    ctype = "text"
                elif key_m:
                    label = "Key Idea"
                    ctype = "text"
                else:
                    label = ""
                    ctype = "formula"
                chunks.append(
                    ChunkRecord(
                        chunk_id=f"p{page_num}_{sec_hash}_atomic_{unit_idx}",
                        content=f"Section: {section} (PDF Page {page_num})\n{text}",
                        section=section,
                        page=page_num,
                        type=ctype,
                        label=label,
                    )
                )
            else:
                prose_buffer.append(text)
            idx_t += 1

        unit_idx = _flush_prose(prose_buffer, page_num, section, sec_hash, unit_idx)

    return chunks
