import hashlib
import json
import math
import re
from collections import Counter
from datetime import date
from urllib.parse import urlsplit

from sqlalchemy import and_, delete, or_, select
from sqlalchemy.orm import Session

from models import KnowledgeChunk


EMBEDDING_MODEL = "sparse-word-ngram-v1"
MAX_CHUNK_WORDS = 260
CHUNK_OVERLAP_WORDS = 40
MAX_RETRIEVAL_CANDIDATES = 20000
MIN_RELEVANCE_SCORE = 0.34
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "for",
    "from", "had", "has", "have", "he", "her", "his", "i", "in", "into", "is", "it",
    "its", "may", "might", "must", "of", "on", "or", "our", "shall", "she", "should",
    "that", "the", "their", "them", "there", "they", "this", "to", "was", "we", "were",
    "will", "with", "would", "you", "your",
}
TOKEN_ALIASES = {"labor": "labour"}


class RetrievalIndexError(RuntimeError):
    pass


def _text_vector(text: str) -> dict[str, float]:
    tokens = [
        TOKEN_ALIASES.get(token, token)
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if token not in STOP_WORDS and len(token) > 1
    ]
    features = Counter(f"w:{token}" for token in tokens)
    features.update(
        f"b:{left}_{right}"
        for left, right in zip(tokens, tokens[1:])
    )
    weighted = {feature: 1.0 + math.log(count) for feature, count in features.items()}
    norm = math.sqrt(sum(weight * weight for weight in weighted.values()))
    if norm == 0:
        return {}
    return {feature: weight / norm for feature, weight in weighted.items()}


def embed_texts(texts: list[str]) -> list[dict[str, float]]:
    return [_text_vector(text) for text in texts]


def validate_official_source_url(source_url: str) -> str:
    parsed = urlsplit(source_url.strip())
    hostname = (parsed.hostname or "").lower().rstrip(".")
    is_indian_official_domain = hostname.endswith((".gov.in", ".nic.in")) or hostname == "sci.gov.in"
    if (
        parsed.scheme != "https"
        or not hostname
        or not is_indian_official_domain
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in (None, 443)
    ):
        raise ValueError("Source URL must be HTTPS on an Indian government or NIC domain.")
    return source_url.strip()


def split_pages_into_chunks(pages: list[tuple[str, str]]) -> list[tuple[str, str]]:
    chunks: list[tuple[str, str]] = []
    for locator, page_text in pages:
        words = re.findall(r"\S+", page_text)
        start = 0
        while start < len(words):
            end = min(start + MAX_CHUNK_WORDS, len(words))
            content = " ".join(words[start:end]).strip()
            if content:
                chunks.append((locator, content))
            if end == len(words):
                break
            start = end - CHUNK_OVERLAP_WORDS
    return chunks


def _persist_chunks(
    db: Session,
    *,
    source_key: str,
    source_title: str,
    source_url: str | None,
    jurisdiction: str | None,
    verified_on: str | None,
    owner_user_id: int | None,
    document_id: int | None,
    pages: list[tuple[str, str]],
) -> int:
    chunks = split_pages_into_chunks(pages)
    if not chunks:
        raise ValueError("No readable text was found in the source.")
    vectors = embed_texts([content for _, content in chunks])
    if len(vectors) != len(chunks):
        raise RetrievalIndexError("The text vectorizer returned an incomplete result.")

    db.execute(delete(KnowledgeChunk).where(KnowledgeChunk.source_key == source_key))
    for (locator, content), vector in zip(chunks, vectors):
        db.add(
            KnowledgeChunk(
                owner_user_id=owner_user_id,
                document_id=document_id,
                source_key=source_key,
                source_title=source_title,
                source_url=source_url,
                jurisdiction=jurisdiction,
                source_locator=locator,
                verified_on=verified_on,
                content=content,
                embedding_model=EMBEDDING_MODEL,
                embedding=json.dumps(vector, separators=(",", ":")),
            )
        )
    return len(chunks)


def index_official_source(
    db: Session,
    *,
    title: str,
    source_url: str,
    verified_on: str,
    pages: list[tuple[str, str]],
    jurisdiction: str = "India (central)",
) -> int:
    if len(title.strip()) < 2:
        raise ValueError("Source title must contain at least two characters.")
    if not jurisdiction.strip() or len(jurisdiction) > 100:
        raise ValueError("Jurisdiction must contain between 1 and 100 characters.")
    verified_date = date.fromisoformat(verified_on)
    official_url = validate_official_source_url(source_url)
    source_key = hashlib.sha256(official_url.encode("utf-8")).hexdigest()
    count = _persist_chunks(
        db,
        source_key=source_key,
        source_title=title.strip(),
        source_url=official_url,
        jurisdiction=jurisdiction.strip(),
        verified_on=verified_date.isoformat(),
        owner_user_id=None,
        document_id=None,
        pages=pages,
    )
    db.commit()
    return count


def index_private_document(
    db: Session,
    *,
    user_id: int,
    document_id: int,
    title: str,
    extracted_text: str,
) -> int:
    pages = [("Extracted text", extracted_text)]
    source_key = hashlib.sha256(f"private-document:{document_id}".encode("utf-8")).hexdigest()
    return _persist_chunks(
        db,
        source_key=source_key,
        source_title=title,
        source_url=None,
        jurisdiction=None,
        verified_on=None,
        owner_user_id=user_id,
        document_id=document_id,
        pages=pages,
    )


def _cosine_similarity(left: dict[str, float], right: dict[str, float]) -> float:
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return sum(value * right.get(feature, 0.0) for feature, value in left.items()) / (left_norm * right_norm)


def retrieve_evidence(
    db: Session,
    user_id: int,
    query: str,
    document_id: int | None = None,
) -> tuple[str, str, list[dict[str, object]]]:
    private_scope = KnowledgeChunk.owner_user_id == user_id
    if document_id is not None:
        private_scope = and_(private_scope, KnowledgeChunk.document_id == document_id)
    candidates = db.scalars(
        select(KnowledgeChunk)
        .where(or_(KnowledgeChunk.owner_user_id.is_(None), private_scope))
        .limit(MAX_RETRIEVAL_CANDIDATES)
    ).all()
    if not candidates:
        return "", "", []

    query_vector = embed_texts([query])[0]
    ranked: list[tuple[float, KnowledgeChunk]] = []
    for chunk in candidates:
        if chunk.embedding_model != EMBEDDING_MODEL:
            raise RetrievalIndexError("Stored vectors use a different format. Re-index the legal corpus and documents.")
        stored_vector = json.loads(chunk.embedding)
        score = _cosine_similarity(query_vector, stored_vector)
        if score >= MIN_RELEVANCE_SCORE:
            ranked.append((score, chunk))
    ranked.sort(key=lambda result: result[0], reverse=True)

    legal_chunks = [chunk for _, chunk in ranked if chunk.owner_user_id is None][:6]
    private_chunks = [chunk for _, chunk in ranked if chunk.owner_user_id == user_id][:4]

    source_ids: dict[str, str] = {}
    source_rows: dict[str, dict[str, object]] = {}
    for chunk in legal_chunks:
        if chunk.source_key not in source_ids:
            source_id = f"S{len(source_ids) + 1}"
            source_ids[chunk.source_key] = source_id
            source_rows[chunk.source_key] = {
                "id": source_id,
                "name": chunk.source_title,
                "url": chunk.source_url or "",
                "jurisdiction": chunk.jurisdiction or "India (central)",
                "verified_on": chunk.verified_on,
                "locators": [],
            }
        locators = source_rows[chunk.source_key]["locators"]
        if chunk.source_locator not in locators:
            locators.append(chunk.source_locator)

    legal_context = "\n\n".join(
        f"[{source_ids[chunk.source_key]}] {chunk.source_title} "
        f"({chunk.jurisdiction or 'jurisdiction not recorded'}; {chunk.source_locator}; "
        f"verified on {chunk.verified_on or 'date not recorded'}):\n{chunk.content}"
        for chunk in legal_chunks
    )
    private_context = "\n\n".join(
        f"[D{index}] User-uploaded document '{chunk.source_title}' ({chunk.source_locator}; unverified):\n{chunk.content}"
        for index, chunk in enumerate(private_chunks, start=1)
    )
    sources = list(source_rows.values())
    return legal_context, private_context, sources


def validate_answer_citations(
    answer: str,
    sources: list[dict[str, object]],
    private_context: str = "",
) -> str:
    valid_ids = {str(source["id"]) for source in sources}
    valid_ids.update(re.findall(r"\[(D\d+)\]", private_context))
    return re.sub(
        r"\[((?:S|D)\d+)\]",
        lambda match: match.group(0) if match.group(1) in valid_ids else "",
        answer,
    )
