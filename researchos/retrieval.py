"""Dense semantic retrieval with a local BM25 fallback."""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections import Counter
from typing import Any

_MODEL = None
_MODEL_ATTEMPTED = False
_MODEL_WARNING: str | None = None
_VECTOR_CACHE: dict[str, list[float]] = {}
_STOPWORDS = {
    "a", "about", "after", "all", "also", "an", "and", "are", "as", "at", "be", "because", "been", "before", "between", "by",
    "can", "could", "did", "do", "does", "for", "from", "how", "in", "into", "is", "it", "its", "may", "more", "most", "of",
    "on", "or", "our", "research", "should", "that", "the", "their", "them", "there", "these", "this", "to", "under", "using", "was",
    "were", "what", "when", "which", "with", "would", "why",
}


def _tokens(text: str) -> list[str]:
    return [token for token in re.findall(r"[\w-]{2,}", text.casefold()) if token not in _STOPWORDS]


def _load_model():
    global _MODEL, _MODEL_ATTEMPTED, _MODEL_WARNING
    if _MODEL_ATTEMPTED:
        return _MODEL
    _MODEL_ATTEMPTED = True
    try:
        from sentence_transformers import SentenceTransformer
        model_name = os.environ.get("RESEARCHOS_EMBEDDING_MODEL", "sentence-transformers/multi-qa-MiniLM-L6-cos-v1")
        _MODEL = SentenceTransformer(model_name)
    except Exception:
        _MODEL_WARNING = "Dense embedding model is unavailable; using the local BM25 ranker."
    return _MODEL


def _dense_search(query: str, chunks: list[dict[str, Any]], limit: int) -> list[dict[str, Any]] | None:
    model = _load_model()
    if model is None:
        return None
    uncached = []
    uncached_keys = []
    keys = []
    for chunk in chunks:
        key = hashlib.sha256(chunk["text"].encode("utf-8", "replace")).hexdigest()
        keys.append(key)
        if key not in _VECTOR_CACHE:
            uncached.append(chunk["text"])
            uncached_keys.append(key)
    if uncached:
        encode_docs = getattr(model, "encode_document", model.encode)
        vectors = encode_docs(uncached, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        for key, vector in zip(uncached_keys, vectors):
            _VECTOR_CACHE[key] = vector.tolist() if hasattr(vector, "tolist") else list(vector)
    encode_query = getattr(model, "encode_query", model.encode)
    query_vector = encode_query(query, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    query_values = query_vector.tolist() if hasattr(query_vector, "tolist") else list(query_vector)
    results = []
    for chunk, key in zip(chunks, keys):
        vector = _VECTOR_CACHE[key]
        score = sum(left * right for left, right in zip(query_values, vector))
        if score >= 0.18:
            results.append({"chunk": chunk, "score": float(score)})
    return sorted(results, key=lambda item: item["score"], reverse=True)[:limit]


def _bm25_search(query: str, chunks: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    query_terms = set(_tokens(query))
    if not query_terms or not chunks:
        return []
    tokenized = [_tokens(chunk.get("text", "")) for chunk in chunks]
    lengths = [len(tokens) for tokens in tokenized]
    average_length = sum(lengths) / max(1, len(lengths))
    document_frequency = Counter(term for tokens in tokenized for term in set(tokens))
    count = len(chunks)
    results = []
    for chunk, tokens, length in zip(chunks, tokenized, lengths):
        frequencies = Counter(tokens)
        score = 0.0
        for term in query_terms:
            frequency = frequencies[term]
            if not frequency:
                continue
            inverse = math.log(1 + (count - document_frequency[term] + 0.5) / (document_frequency[term] + 0.5))
            score += inverse * (frequency * 2.2) / (frequency + 1.2 * (0.25 + 0.75 * length / max(1, average_length)))
        if score > 0:
            results.append({"chunk": chunk, "score": score})
    return sorted(results, key=lambda item: item["score"], reverse=True)[:limit]


def search_chunks(query: str, chunks: list[dict[str, Any]], limit: int = 5) -> tuple[list[dict[str, Any]], str]:
    if not query.strip() or not chunks:
        return [], "semantic" if _MODEL is not None else "keyword"
    try:
        results = _dense_search(query, chunks, limit)
    except Exception:
        results = None
    if results is not None:
        return results, "semantic"
    return _bm25_search(query, chunks, limit), "keyword"


def retrieval_note() -> str | None:
    return _MODEL_WARNING
