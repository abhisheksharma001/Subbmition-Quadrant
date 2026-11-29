from __future__ import annotations

import hashlib
import re
import threading
from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

COLLECTION_NAME = "smart_router_notes"
VECTOR_SIZE = 1024
TOPIC_SYNONYMS = {
    "refund": {"refund", "return", "money", "back", "repayment"},
    "team": {"team", "member", "seat", "user", "starter"},
    "support": {"support", "help", "weekend", "saturday", "sunday"},
    "invoice": {"invoice", "bill", "billing"},
    "password": {"password", "reset", "forgot", "login"},
    "plan": {"plan", "annual", "monthly", "starter"},
    "shipping": {"ship", "shipping", "delivery", "deliver", "mars"},
}
VECTOR_STOPWORDS = {
    "a", "about", "am", "an", "and", "are", "as", "at", "be", "by", "can", "do",
    "does", "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on",
    "the", "to", "use", "what", "when", "where", "which", "who", "why", "with",
    "you", "your",
}

_client: QdrantClient | None = None
_client_lock = threading.Lock()


@dataclass(frozen=True)
class Note:
    note_id: str
    text: str


def canonical_tokens(text: str) -> list[str]:
    raw = re.findall(r"[a-z0-9]+", text.lower())
    tokens: list[str] = []
    for token in raw:
        if token.endswith("'s"):
            token = token[:-2]
        for ending in ("ies", "es", "s"):
            if len(token) > 4 and token.endswith(ending):
                token = token[: -len(ending)]
                break
        tokens.append(token)
    return tokens


def topic_groups(tokens: list[str]) -> set[str]:
    token_set = set(tokens)
    return {
        group
        for group, words in TOPIC_SYNONYMS.items()
        if token_set & words
    }


def parse_notes(text: str) -> list[Note]:
    if not isinstance(text, str):
        return []

    notes: list[Note] = []
    seen: set[str] = set()
    for line in text.splitlines():
        match = re.match(r"^\s*([A-Za-z0-9_-]+)\s*:\s*(.*?)\s*$", line)
        if not match:
            continue
        note_id, note_text = match.group(1), match.group(2).strip()
        if not note_text or note_id in seen:
            continue
        notes.append(Note(note_id=note_id, text=note_text))
        seen.add(note_id)
    return notes


def _vector(text: str) -> list[float]:
    vector = [0.0] * VECTOR_SIZE
    tokens = [token for token in canonical_tokens(text) if token not in VECTOR_STOPWORDS]
    expanded = list(tokens)
    for token in tokens:
        for group, words in TOPIC_SYNONYMS.items():
            if token in words:
                expanded.append(group)
                expanded.extend(words)
                break
    features = list(expanded)
    features.extend(f"{left}_{right}" for left, right in zip(expanded, expanded[1:]))
    for feature in features:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        vector[int.from_bytes(digest, "big") % VECTOR_SIZE] += 1.0
    return vector


def _get_client() -> QdrantClient:
    global _client
    with _client_lock:
        if _client is None:
            import os

            url = os.getenv("QDRANT_URL")
            api_key = os.getenv("QDRANT_API_KEY")
            if url and api_key:
                _client = QdrantClient(url=url, api_key=api_key)
            else:
                _client = QdrantClient(":memory:")
        return _client


def _recreate_collection(client: QdrantClient) -> None:
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )


def qdrant_upsert(text: str) -> list[dict[str, str]]:
    notes = parse_notes(text)
    client = _get_client()
    with _client_lock:
        _recreate_collection(client)
        if notes:
            client.upsert(
                collection_name=COLLECTION_NAME,
                points=[
                    PointStruct(
                        id=index,
                        vector=_vector(note.text),
                        payload={"note_id": note.note_id, "text": note.text},
                    )
                    for index, note in enumerate(notes)
                ],
            )
    return [{"id": note.note_id, "text": note.text} for note in notes]


def qdrant_search(text: str, limit: int = 1) -> list[dict[str, Any]]:
    if not isinstance(text, str) or not text.strip():
        return []

    client = _get_client()
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=_vector(text),
        limit=limit,
        with_payload=True,
    )
    points = list(response.points)
    max_score = max(
        [float(getattr(point, "score", 0.0) or 0.0) for point in points],
        default=0.0,
    )
    if max_score < 0.2:
        return []

    query_groups = topic_groups(canonical_tokens(text))
    score_cutoff = max_score * 0.5
    results: list[dict[str, Any]] = []
    for point in points:
        payload = point.payload or {}
        note_text = str(payload.get("text") or "").strip()
        score = float(getattr(point, "score", 0.0) or 0.0)
        if not note_text or score < score_cutoff:
            continue
        if query_groups and not (query_groups & topic_groups(canonical_tokens(note_text))):
            continue
        results.append(
            {
                "id": str(payload.get("note_id") or point.id),
                "text": note_text,
                "score": score,
            }
        )
    return results
