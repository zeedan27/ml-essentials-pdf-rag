"""Hybrid FAISS (dense cosine) + BM25Okapi (lexical) store with RRF fusion."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from src.schemas import ChunkRecord

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
RRF_K = 60


def tokenize(text: str) -> list[str]:
    """Tokenize text while preserving dotted labels (a.1.1, 7.1.1) and hyphenated terms."""
    return TOKEN_RE.findall(text.lower())


@dataclass
class SearchResult:
    """Single retrieved chunk with hybrid and component scores."""

    chunk: ChunkRecord
    rrf_score: float
    dense_score: float
    bm25_score: float


class HybridStore:
    """Persisted FAISS + BM25 index over ChunkRecord items."""

    def __init__(
        self,
        chunks: list[ChunkRecord],
        index: faiss.Index,
        manifest: dict[str, str],
    ) -> None:
        self.chunks = chunks
        self.index = index
        self.manifest = manifest
        tokenized = [tokenize(f"{c.label} {c.section} {c.content}") for c in chunks]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None

    @classmethod
    def build(
        cls,
        chunks: list[ChunkRecord],
        embeddings: list[list[float]],
        embedding_model: str,
        pdf_sha256: str,
        figures_sha256: str,
    ) -> HybridStore:
        """Build an in-memory HybridStore from chunks and normalized embeddings."""
        if not chunks:
            raise ValueError("Cannot build HybridStore with 0 chunks.")
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings length mismatch.")
        if any(not vec for vec in embeddings):
            raise ValueError("Embeddings must be non-empty vectors.")
        dims = {len(vec) for vec in embeddings}
        if len(dims) != 1:
            raise ValueError("All embeddings must have identical dimension.")

        matrix = np.asarray(embeddings, dtype="float32")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        matrix = matrix / norms

        dim = int(matrix.shape[1])
        index = faiss.IndexFlatIP(dim)
        index.add(matrix)

        indexed_chunks = [
            chunk.model_copy(update={"vector_id": idx}) for idx, chunk in enumerate(chunks)
        ]
        manifest = {
            "embedding_model": embedding_model,
            "pdf_sha256": pdf_sha256,
            "figures_sha256": figures_sha256,
            "chunk_count": str(len(indexed_chunks)),
            "dim": str(dim),
        }
        return cls(chunks=indexed_chunks, index=index, manifest=manifest)

    def save(self, index_dir: Path) -> None:
        """Persist FAISS index, chunk metadata, and manifest to disk."""
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_dir / "faiss.index"))
        chunks_payload = [c.model_dump() for c in self.chunks]
        (index_dir / "chunks.json").write_text(
            json.dumps(chunks_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (index_dir / "manifest.json").write_text(
            json.dumps(self.manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, index_dir: Path) -> HybridStore:
        """Load a persisted HybridStore from disk."""
        faiss_path = index_dir / "faiss.index"
        chunks_path = index_dir / "chunks.json"
        manifest_path = index_dir / "manifest.json"
        if not (faiss_path.exists() and chunks_path.exists() and manifest_path.exists()):
            raise FileNotFoundError(f"Incomplete index directory: {index_dir}")

        index = faiss.read_index(str(faiss_path))
        raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        chunks = [ChunkRecord.model_validate(item) for item in raw_chunks]
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if index.ntotal != len(chunks):
            raise ValueError(
                f"Index count mismatch: faiss={index.ntotal}, chunks={len(chunks)}"
            )
        expected_dim = int(manifest.get("dim", 0))
        if expected_dim and index.d != expected_dim:
            raise ValueError(f"Index dim mismatch: faiss={index.d}, manifest={expected_dim}")
        for idx, chunk in enumerate(chunks):
            if chunk.vector_id != idx:
                raise ValueError(f"Chunk vector_id mismatch at {idx}: {chunk.vector_id}")
        return cls(chunks=chunks, index=index, manifest=manifest)

    def search(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int = 6,
    ) -> list[SearchResult]:
        """Run hybrid FAISS + BM25 Reciprocal Rank Fusion search."""
        if top_k <= 0 or not self.chunks or self._bm25 is None:
            return []
        if len(query_embedding) != self.index.d:
            raise ValueError(
                f"Query embedding dim {len(query_embedding)} != index dim {self.index.d}"
            )

        q_vec = np.asarray([query_embedding], dtype="float32")
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0.0:
            q_vec = q_vec / q_norm

        k_candidates = min(len(self.chunks), max(top_k * 4, 20))
        dense_scores_arr, dense_indices_arr = self.index.search(q_vec, k_candidates)

        dense_scores: dict[int, float] = {}
        dense_ranks: dict[int, int] = {}
        for rank, (idx, score) in enumerate(
            zip(dense_indices_arr[0].tolist(), dense_scores_arr[0].tolist(), strict=False),
            start=1,
        ):
            if idx >= 0:
                dense_scores[idx] = float(score)
                dense_ranks[idx] = rank

        q_tokens = tokenize(query)
        bm25_raw = self._bm25.get_scores(q_tokens) if q_tokens else np.zeros(len(self.chunks))
        bm25_order = np.argsort(-bm25_raw)[:k_candidates].tolist()
        bm25_ranks: dict[int, int] = {}
        for rank, idx in enumerate(bm25_order, start=1):
            if float(bm25_raw[idx]) > 0.0:
                bm25_ranks[idx] = rank

        candidate_ids = set(dense_ranks.keys()) | set(bm25_ranks.keys())
        q_lower = query.lower()
        results: list[SearchResult] = []
        for idx in candidate_ids:
            rrf = 0.0
            if idx in dense_ranks:
                rrf += 1.0 / (RRF_K + dense_ranks[idx])
            if idx in bm25_ranks:
                rrf += 1.0 / (RRF_K + bm25_ranks[idx])
            chunk = self.chunks[idx]
            if chunk.label and chunk.label != "Key Idea" and chunk.label.lower() in q_lower:
                rrf += 0.05
            results.append(
                SearchResult(
                    chunk=chunk,
                    rrf_score=rrf,
                    dense_score=dense_scores.get(idx, 0.0),
                    bm25_score=float(bm25_raw[idx]),
                )
            )

        results.sort(key=lambda r: r.rrf_score, reverse=True)
        return results[:top_k]
