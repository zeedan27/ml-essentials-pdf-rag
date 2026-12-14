"""Google Gemini API client with retries, LRU query embedding cache, and structured JSON output."""

from __future__ import annotations

import json
import random
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import numpy as np
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

T = TypeVar("T", bound=BaseModel)


class MissingAPIKeyError(RuntimeError):
    """Raised when GEMINI_API_KEY is missing or empty."""


class LLMUpstreamError(RuntimeError):
    """Raised when Gemini API calls fail after bounded retries."""


@dataclass
class LLMUsage:
    """Token and call count telemetry for a single request or operation."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_calls: int = 0

    def add(self, other: LLMUsage) -> None:
        """Accumulate usage from another call."""
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.llm_calls += other.llm_calls


class _FigureVisionSchema(BaseModel):
    """Structured schema for Gemini Vision figure transcription."""

    description: str
    extracted_facts: list[str] = Field(default_factory=list)


def _l2_normalize(vec: list[float]) -> list[float]:
    """L2-normalize an embedding vector for inner-product cosine similarity."""
    arr = np.asarray(vec, dtype="float32")
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.tolist()


class GeminiClient:
    """Resilient wrapper around google-genai for text, vision, and embeddings."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        embedding_model: str = "gemini-embedding-001",
        max_retries: int = 3,
        timeout_s: float = 20.0,
    ) -> None:
        cleaned_key = api_key.strip()
        if not cleaned_key:
            raise MissingAPIKeyError("GEMINI_API_KEY is not configured.")
        self.model = model
        self.embedding_model = embedding_model
        self.max_retries = max_retries
        self.timeout_s = timeout_s
        self._client = genai.Client(
            api_key=cleaned_key,
            http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),
        )
        self._query_cache: OrderedDict[str, list[float]] = OrderedDict()
        self._cache_lock = threading.Lock()

    def _call_with_retry(self, fn: Callable[[], object]) -> object:
        """Execute fn with exponential backoff + jitter on transient 429/503/network errors."""
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return fn()
            except errors.APIError as exc:
                last_exc = exc
                status = getattr(exc, "code", None)
                if status not in (429, 500, 502, 503, 504) or attempt >= self.max_retries:
                    raise LLMUpstreamError(
                        f"Gemini API error (status={status}): {type(exc).__name__}"
                    ) from exc
                if status == 429:
                    delay = min(45.0, (12.0 * (attempt + 1)) + random.uniform(0.5, 1.5))
                else:
                    delay = min(8.0, (1.5 * (2**attempt)) + random.uniform(0.05, 0.35))
            except Exception as exc:  # noqa: BLE001 — wrap transient transport/timeout errors
                last_exc = exc
                if attempt >= self.max_retries:
                    raise LLMUpstreamError(
                        f"Gemini transport error: {type(exc).__name__}"
                    ) from exc
                delay = min(8.0, (1.5 * (2**attempt)) + random.uniform(0.05, 0.35))
            time.sleep(delay)
        raise LLMUpstreamError(f"Gemini call failed: {last_exc}")

    def embed_texts(self, texts: list[str], batch_size: int = 50) -> list[list[float]]:
        """Embed a list of texts in batches and return L2-normalized vectors."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            if start > 0:
                # Respect Gemini Free Tier 100 embed-requests/minute ceiling
                time.sleep(32.0)
            batch = texts[start : start + batch_size]
            resp = self._call_with_retry(
                lambda b=batch: self._client.models.embed_content(
                    model=self.embedding_model,
                    contents=b,
                )
            )
            embeddings = getattr(resp, "embeddings", None) or []
            if len(embeddings) != len(batch):
                raise LLMUpstreamError(
                    f"Expected {len(batch)} embeddings, received {len(embeddings)}."
                )
            for emb in embeddings:
                vals = getattr(emb, "values", None)
                if not vals:
                    raise LLMUpstreamError("Gemini returned an empty embedding vector.")
                vectors.append(_l2_normalize(list(vals)))
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query with a thread-safe in-memory LRU cache (max 128 entries)."""
        key = query.strip()
        with self._cache_lock:
            if key in self._query_cache:
                self._query_cache.move_to_end(key)
                return self._query_cache[key]
        vec = self.embed_texts([key], batch_size=1)[0]
        with self._cache_lock:
            self._query_cache[key] = vec
            if len(self._query_cache) > 128:
                self._query_cache.popitem(last=False)
        return vec

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[T],
    ) -> tuple[T, LLMUsage]:
        """Generate structured JSON validated against a Pydantic schema."""
        resp = self._call_with_retry(
            lambda: self._client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    response_schema=response_schema,
                    temperature=0.0,
                ),
            )
        )
        raw_text = (getattr(resp, "text", None) or "").strip()
        if not raw_text:
            raise LLMUpstreamError("Gemini returned an empty response body.")
        try:
            parsed = response_schema.model_validate_json(raw_text)
        except Exception as exc:
            try:
                parsed = response_schema.model_validate(json.loads(raw_text))
            except Exception as inner_exc:
                raise LLMUpstreamError(
                    "Failed to parse structured JSON from Gemini."
                ) from inner_exc
            _ = exc

        meta = getattr(resp, "usage_metadata", None)
        usage = LLMUsage(
            prompt_tokens=int(getattr(meta, "prompt_token_count", 0) or 0),
            completion_tokens=int(getattr(meta, "candidates_token_count", 0) or 0),
            llm_calls=1,
        )
        return parsed, usage

    def describe_figure(
        self,
        image_bytes: bytes,
        label: str,
        caption: str,
        section: str,
        page: int,
    ) -> dict[str, object]:
        """Transcribe all visual labels, nodes, thresholds, and trends from a figure PNG."""
        prompt = (
            f"You are transcribing {label} (Section: {section}, PDF Page {page}) from a machine "
            "learning textbook so a text-only RAG system can answer any question about it.\n"
            f"Caption: {caption}\n\n"
            "Instructions:\n"
            "1. Write a clear, detailed 'description' covering the diagram type, axes/legends, "
            "curves/nodes, and overall takeaway.\n"
            "2. List every specific rule, threshold, branch path, axis range, label, or numerical "
            "value visible in the figure inside 'extracted_facts' (e.g., for a decision tree, "
            "state every root-to-leaf path explicitly)."
        )
        resp = self._call_with_retry(
            lambda: self._client.models.generate_content(
                model=self.model,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=_FigureVisionSchema,
                    temperature=0.0,
                ),
            )
        )
        raw_text = (getattr(resp, "text", None) or "").strip()
        if not raw_text:
            raise LLMUpstreamError(f"Empty vision response for {label}.")
        try:
            parsed = _FigureVisionSchema.model_validate_json(raw_text)
        except Exception as exc:
            raise LLMUpstreamError(f"Invalid vision JSON for {label}.") from exc
        return {
            "label": label,
            "section": section,
            "page": page,
            "caption": caption,
            "description": parsed.description.strip(),
            "extracted_facts": [f.strip() for f in parsed.extracted_facts if f.strip()],
        }
