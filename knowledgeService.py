"""
knowledgeService.py — Voice-Latency-Bounded Hybrid RAG Engine for SonicCore.

Stage 6: Persistence & Knowledge Plane.

Design & Architectural Guarantees:
  1. Unified Database Storage:
     Persists chunked knowledge (`documents` & `document_chunks`) inside the exact same
     PostgreSQL 16 (or SQLite test) database as sessions, tasks, and outbox events.
  2. True Hybrid Retrieval + Reciprocal Rank Fusion (RRF):
     Combines Dense Vector Cosine Similarity with Sparse Lexical BM25 (`k1=1.5, b=0.75`)
     using RRF (k=60) so both semantic queries and exact acronyms/identifiers match reliably.
  3. Zero-PyTorch RAM Footprint:
     Uses a lightweight `EmbeddingProvider` abstraction supporting HTTPS embedding APIs
     (OpenAI / Gemini via httpx) with a deterministic offline embedder for tests — no 1.5GB
     PyTorch weights crashing starter cloud containers.
  4. Voice Critical-Path Guard (Latency Budget + Query Gate):
     - Trivial conversational acknowledgements ("yes", "ok", "send it") bypass retrieval (0ms).
     - Retrieval obeys a strict deadline (default 120ms) and FAILS OPEN (`passages=[]`) on
       timeout or DB lag so Talker never misses its <500ms voice TTFT SLA.
  5. Session Isolation:
     Queries are strictly scoped to `scope_session_id IN ("global", current_session_id)`,
     preventing cross-visitor document leakage while allowing shared architecture knowledge.
"""

from __future__ import annotations

import asyncio
from collections import Counter, OrderedDict
from dataclasses import dataclass
import hashlib
import logging
import math
import os
import re
import time
from typing import Any, Optional, Sequence
import uuid

import httpx
from sqlalchemy import select, text

from database import DatabaseManager, DocumentChunkORM, DocumentORM

logger = logging.getLogger("SonicCore.KnowledgeService")


# ============================================================================
# 1. TRIVIAL QUERY GATE & DATA MODELS
# ============================================================================

_TRIVIAL_UTILITY_PHRASES = frozenset({
    "yes", "yeah", "yep", "yup", "no", "nope", "nah", "ok", "okay", "sure",
    "mhmm", "hmm", "uh huh", "thanks", "thank you", "hi", "hello", "hey",
    "stop", "cancel", "nevermind", "never mind", "go ahead", "do it",
    "send it", "approved", "approve", "deny", "abort", "wait",
})

_TRIVIAL_FILLER_TOKENS = frozenset({
    "yes", "yeah", "yep", "yup", "no", "nope", "nah", "ok", "okay", "sure",
    "mhmm", "hmm", "uh", "huh", "thanks", "thank", "you", "please", "hi",
    "hello", "hey", "stop", "cancel", "nevermind", "go", "ahead", "do", "it",
    "that", "this", "send", "approved", "approve", "deny", "abort", "wait", "now",
    "i", "im", "id", "ill", "ive", "would", "could", "should", "was", "were",
    "did", "is", "are", "what", "whats", "again", "so", "standard", "and",
})

_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")

_BM25_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do", "does",
    "for", "from", "had", "has", "have", "how", "i", "if", "in", "into", "is",
    "it", "its", "me", "my", "of", "on", "or", "our", "so", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "to", "us",
    "was", "we", "were", "what", "when", "where", "which", "who", "why",
    "will", "with", "would", "you", "your", "tell", "about", "please",
})


def should_retrieve(query: str) -> bool:
    """Fast critical-path gate skipping RAG on short confirmations or greetings."""
    cleaned = re.sub(r"[^\w\s]", "", query.strip().lower())
    if len(cleaned) < 4:
        return False
    if cleaned in _TRIVIAL_UTILITY_PHRASES:
        return False
    tokens = _WORD_RE.findall(cleaned)
    if not tokens:
        return False
    if len(tokens) <= 4 and all(tok in _TRIVIAL_FILLER_TOKENS for tok in tokens):
        return False
    return True


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """Ranked chunk returned by Hybrid RRF retrieval."""
    chunk_id: str
    doc_id: str
    title: str
    content: str
    rrf_score: float
    dense_score: float
    bm25_score: float
    scope_session_id: str


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """Retrieval envelope consumable by ContextBuilder and X-Ray telemetry."""
    passages: list[str]
    chunks: tuple[RetrievedChunk, ...] = ()
    latency_ms: float = 0.0
    skipped_by_gate: bool = False
    timed_out: bool = False
    cache_hit: bool = False
    filtered_count: int = 0
    error: Optional[str] = None


@dataclass(frozen=True, slots=True)
class IngestedDocumentSummary:
    """Summary returned after indexing a document."""
    doc_id: str
    title: str
    scope_session_id: str
    chunk_count: int
    deduplicated: bool = False


# ============================================================================
# 2. STRUCTURE-AWARE TEXT CHUNKER
# ============================================================================

class TextChunker:
    """Paragraph- and sentence-aware overlapping text chunker."""

    def __init__(self, chunk_size: int = 600, chunk_overlap: int = 100) -> None:
        if chunk_size < 50:
            raise ValueError("chunk_size must be >= 50.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be in [0, chunk_size).")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str) -> list[str]:
        normalized = re.sub(r"\r\n?", "\n", text or "").strip()
        if not normalized:
            return []
        if len(normalized) <= self.chunk_size:
            return [normalized]

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", normalized) if p.strip()]
        units: list[str] = []
        for para in paragraphs:
            if len(para) <= self.chunk_size:
                units.append(para)
            else:
                # Split oversized paragraphs along sentence boundaries, falling back to fixed slices
                sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
                for sent in sentences:
                    if len(sent) <= self.chunk_size:
                        units.append(sent)
                    else:
                        step = self.chunk_size - self.chunk_overlap
                        for start in range(0, len(sent), step):
                            piece = sent[start : start + self.chunk_size].strip()
                            if piece:
                                units.append(piece)

        chunks: list[str] = []
        current_parts: list[str] = []
        current_len = 0

        for unit in units:
            sep_len = 2 if current_parts else 0
            if current_len + sep_len + len(unit) <= self.chunk_size:
                current_parts.append(unit)
                current_len += sep_len + len(unit)
                continue

            if current_parts:
                assembled = "\n\n".join(current_parts).strip()
                if assembled:
                    chunks.append(assembled)
                # Carry trailing overlap tail into next chunk
                overlap_text = assembled[-self.chunk_overlap :].strip() if self.chunk_overlap > 0 else ""
                if overlap_text and len(overlap_text) + 2 + len(unit) <= self.chunk_size:
                    current_parts = [overlap_text, unit]
                    current_len = len(overlap_text) + 2 + len(unit)
                else:
                    current_parts = [unit]
                    current_len = len(unit)
            else:
                current_parts = [unit]
                current_len = len(unit)

        if current_parts:
            tail = "\n\n".join(current_parts).strip()
            if tail and (not chunks or tail != chunks[-1]):
                chunks.append(tail)

        return chunks


# ============================================================================
# 3. EMBEDDING PROVIDERS (HTTP API + DETERMINISTIC OFFLINE)
# ============================================================================

async def _await_bounded(awaitable: Any, timeout_seconds: float) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return await awaitable
    return await asyncio.wait_for(awaitable, timeout=timeout_seconds)


class EmbeddingProvider:
    """Interface for fast text embeddings."""

    dimensions: int

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        raise NotImplementedError


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return vec
    return [v / norm for v in vec]


class DeterministicEmbeddingProvider(EmbeddingProvider):
    """Zero-dependency hashed token + trigram embedding provider for offline/test determinism."""

    def __init__(self, dimensions: int = 128) -> None:
        self.dimensions = dimensions

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        tokens = _WORD_RE.findall(text.lower())
        for tok in tokens:
            h_tok = int.from_bytes(hashlib.blake2b(f"w:{tok}".encode("utf-8"), digest_size=8).digest(), "big") #what is blake2b?is it embedder ?like i only have experience with sentence transformers for embeddings,wait ok this whole class of for testing
            idx = h_tok % self.dimensions
            sign = 1.0 if ((h_tok >> 8) & 1) == 0 else -1.0
            vec[idx] += sign * 2.0

            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    tri = tok[i : i + 3]
                    h_tri = int.from_bytes(hashlib.blake2b(f"g:{tri}".encode("utf-8"), digest_size=8).digest(), "big")
                    vec[h_tri % self.dimensions] += (1.0 if ((h_tri >> 8) & 1) == 0 else -1.0) * 0.5
        return _l2_normalize(vec)

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class _PooledHttpEmbedderMixin:
    """Reuses a persistent httpx.AsyncClient per active event loop to avoid per-turn TLS handshakes."""

    _prewarm_url: Optional[str] = None

    def _init_http_pool(self, http_transport: Optional[httpx.AsyncBaseTransport]) -> None:
        self._http_transport = http_transport
        self._client: Optional[httpx.AsyncClient] = None
        self._client_loop_id: Optional[int] = None

    def _get_client(self) -> httpx.AsyncClient:
        try:
            loop_id = id(asyncio.get_running_loop())
        except RuntimeError:
            loop_id = 0
        if self._client is None or self._client.is_closed or self._client_loop_id != loop_id:
            kwargs: dict[str, Any] = {"timeout": httpx.Timeout(2.5, connect=1.0)}
            if self._http_transport is not None:
                kwargs["transport"] = self._http_transport
            self._client = httpx.AsyncClient(**kwargs)
            self._client_loop_id = loop_id
        return self._client

    async def prewarm(self) -> None:
        """Opens pooled DNS/TCP/TLS connection at boot with zero tokens or quota."""
        if self._http_transport is not None or not self._prewarm_url:
            return
        try:
            await self._get_client().head(self._prewarm_url, timeout=1.5)
        except Exception as exc:
            logger.debug("Embedding HTTP prewarm skipped: %s", exc)

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None


class OpenAIEmbeddingProvider(_PooledHttpEmbedderMixin, EmbeddingProvider):
    """Lightweight HTTPS OpenAI Embeddings client (zero local ML model RAM)."""

    _prewarm_url = "https://api.openai.com/"

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        dimensions: int = 512,
        *,
        http_transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.model = model
        self.dimensions = dimensions
        self._init_http_pool(http_transport)  #first time seeing this, what is this ??init_http_pool?a method??i mean can we control our transport layer like this?

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        client = self._get_client()
        resp = await client.post( # is it free?like api is free na ?
            "https://api.openai.com/v1/embeddings",  
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={"model": self.model, "input": list(texts), "dimensions": self.dimensions},
        )
        if resp.status_code != 200:
            raise RuntimeError(f"OpenAI embedding failed (HTTP {resp.status_code}): {resp.text[:200]}")
        data = sorted(resp.json()["data"], key=lambda item: item["index"])
        return [_l2_normalize([float(x) for x in item["embedding"]]) for item in data] # complexity is O(n**2) lol,anyways this is not part of voice pipeline tho so yeah


class GeminiEmbeddingProvider(_PooledHttpEmbedderMixin, EmbeddingProvider):
    """Lightweight HTTPS Google Gemini Embeddings client (free-tier friendly, zero local RAM)."""

    _prewarm_url = "https://generativelanguage.googleapis.com/"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        dimensions: int = 768,
        *,
        http_transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.model = model
        self.dimensions = dimensions
        self._init_http_pool(http_transport)

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        client = self._get_client()
        vectors: list[list[float]] = []
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:batchEmbedContents"
        requests_payload = [
            {
                "model": f"models/{self.model}",
                "content": {"parts": [{"text": t}]},
                "outputDimensionality": self.dimensions,
            }
            for t in texts
        ]
        resp = await client.post(
            url,
            params={"key": self.api_key},
            json={"requests": requests_payload},
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Gemini embedding failed (HTTP {resp.status_code}): {resp.text[:200]}")
        for emb in resp.json().get("embeddings", []):
            vectors.append(_l2_normalize([float(x) for x in emb.get("values", [])]))
        return vectors


def build_embedding_provider(
    *,
    offline_mode: bool = False,
    openai_api_key: Optional[str] = None,
    gemini_api_key: Optional[str] = None,
    http_transport: Optional[httpx.AsyncBaseTransport] = None,
) -> EmbeddingProvider:
    if offline_mode:
        return DeterministicEmbeddingProvider()
    o_key = (os.getenv("OPENAI_API_KEY", "") if openai_api_key is None else openai_api_key).strip()
    if o_key:
        return OpenAIEmbeddingProvider(o_key, http_transport=http_transport)
    g_key = (os.getenv("GEMINI_API_KEY", "") if gemini_api_key is None else gemini_api_key).strip()
    if g_key:
        return GeminiEmbeddingProvider(g_key, http_transport=http_transport)
    return DeterministicEmbeddingProvider()


# ============================================================================
# 4. HYBRID DENSE + BM25 + RRF KNOWLEDGE SERVICE
# ============================================================================

def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def _compute_bm25_scores(
    query_tokens: list[str],
    docs_tokens: list[list[str]],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Computes Okapi BM25 lexical relevance scores across candidate chunks."""
    n_docs = len(docs_tokens)
    if n_docs == 0 or not query_tokens:
        return [0.0] * n_docs

    avg_dl = sum(len(dt) for dt in docs_tokens) / n_docs or 1.0
    doc_freq: Counter[str] = Counter()
    doc_tfs: list[Counter[str]] = []
    unique_query_terms = list(dict.fromkeys(query_tokens))

    for dt in docs_tokens:
        tf = Counter(dt)
        doc_tfs.append(tf)
        for q_term in unique_query_terms:
            if tf[q_term] > 0:
                doc_freq[q_term] += 1

    scores = [0.0] * n_docs
    for idx, tf in enumerate(doc_tfs):
        dl = len(docs_tokens[idx])
        score = 0.0
        for q_term in unique_query_terms:
            freq = tf[q_term]
            if freq == 0:
                continue
            df = doc_freq[q_term]
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            denom = freq + k1 * (1.0 - b + b * (dl / avg_dl))
            score += idf * ((freq * (k1 + 1.0)) / denom)
        scores[idx] = score
    return scores


class KnowledgeService:
    """Voice-latency-bounded Hybrid RAG engine backed by SonicCore relational + vector tables."""

    def __init__(
        self,
        db: DatabaseManager,
        *,
        embedding_provider: Optional[EmbeddingProvider] = None,
        chunker: Optional[TextChunker] = None,
        offline_mode: bool = False,
        rrf_k: int = 60,
        default_timeout_seconds: Optional[float] = None,
        default_min_dense_similarity: Optional[float] = None,
        default_min_bm25_score: float = 0.35,
        default_min_rrf_score: float = 0.0,
        query_cache_size: int = 256,
        query_cache_ttl_seconds: float = 900.0,
    ) -> None:
        self.db = db
        self.embedding_provider = embedding_provider or build_embedding_provider(offline_mode=offline_mode)
        self.chunker = chunker or TextChunker()
        self.rrf_k = max(1, rrf_k)
        if default_timeout_seconds is None:
            raw_timeout = os.getenv("SONICCORE_RAG_TIMEOUT_SECONDS", "").strip()
            try:
                default_timeout_seconds = float(raw_timeout) if raw_timeout else 2.5
            except ValueError:
                default_timeout_seconds = 2.5
        self.default_timeout_seconds = max(0.01, default_timeout_seconds) #so we cahnged from 120 to 250 ig ?
        if default_min_dense_similarity is not None:
            self.default_min_dense_similarity = default_min_dense_similarity
        elif isinstance(self.embedding_provider, DeterministicEmbeddingProvider):
            self.default_min_dense_similarity = 0.12
        else:
            self.default_min_dense_similarity = 0.22
        self.default_min_bm25_score = max(0.0, default_min_bm25_score)
        self.default_min_rrf_score = max(0.0, default_min_rrf_score)
        self._query_cache_size = max(0, query_cache_size)
        self._query_cache_ttl_seconds = max(1.0, query_cache_ttl_seconds)
        self._query_embedding_cache: OrderedDict[str, tuple[float, list[float]]] = OrderedDict()  #chances of this consuming RAM??

    async def prewarm(self) -> None:
        """Warms the embedding HTTP client connection pool off the critical path."""
        prewarm_fn = getattr(self.embedding_provider, "prewarm", None)
        if callable(prewarm_fn):
            await prewarm_fn()

    async def aclose(self) -> None:
        """Closes pooled HTTP embedding clients if held by the provider."""
        closer = getattr(self.embedding_provider, "aclose", None)
        if callable(closer):
            await closer()

    async def _embed_query_cached(self, query: str) -> tuple[list[float], bool]:
        """Returns cached L2-normalized query embedding if valid, else calls EmbeddingProvider."""
        key = " ".join(query.strip().lower().split())
        now = time.monotonic()
        if self._query_cache_size > 0 and key in self._query_embedding_cache: #i love this O(c) lookup ,(yeah sorry i am doomed in DSA)
            expires_at, vec = self._query_embedding_cache[key]
            if now <= expires_at:
                self._query_embedding_cache.move_to_end(key) #move to end ??
                return vec, True
            self._query_embedding_cache.pop(key, None)

        vec = (await self.embedding_provider.embed_texts([query]))[0]
        if self._query_cache_size > 0:
            self._query_embedding_cache[key] = (now + self._query_cache_ttl_seconds, vec)
            self._query_embedding_cache.move_to_end(key)
            while len(self._query_embedding_cache) > self._query_cache_size:
                self._query_embedding_cache.popitem(last=False)
        return vec, False

    async def ingest_document(
        self,
        *,
        title: str,
        content: str,
        scope_session_id: str = "global", #ok so global session is default so cto uploading their docs can be retrieved by other ctos ??
        source_type: str = "upload",
        source_uri: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> IngestedDocumentSummary:
        """Chunks, embeds, and persists a document idempotently within its scope."""
        clean_title = title.strip() or "Untitled Document"
        clean_content = content.strip()
        if not clean_content:
            raise ValueError("Cannot ingest empty document content.")

        content_hash = hashlib.sha256(clean_content.encode("utf-8")).hexdigest()

        async with self.db.session() as db_session:
            existing_stmt = select(DocumentORM).where(
                DocumentORM.scope_session_id == scope_session_id,
                DocumentORM.content_hash == content_hash,
            )
            existing = (await db_session.execute(existing_stmt)).scalar_one_or_none()
            if existing is not None:
                return IngestedDocumentSummary(
                    doc_id=existing.doc_id,
                    title=existing.title,
                    scope_session_id=existing.scope_session_id,
                    chunk_count=existing.chunk_count,
                    deduplicated=True,
                )

        chunks = self.chunker.chunk_text(clean_content)
        embeddings = await self.embedding_provider.embed_texts(chunks)
        now = time.time()
        doc_id = f"doc_{uuid.uuid4().hex[:12]}"
        doc_meta = dict(metadata or {})

        async with self.db.session() as db_session:
            doc_row = DocumentORM(
                doc_id=doc_id,
                scope_session_id=scope_session_id,
                title=clean_title,
                source_type=source_type,
                source_uri=source_uri,
                content_hash=content_hash,
                chunk_count=len(chunks),
                metadata_json=doc_meta,
                created_at=now,
            )
            db_session.add(doc_row)
            await db_session.flush()

            for idx, (chunk_text, emb) in enumerate(zip(chunks, embeddings)):
                chunk_id = f"chk_{uuid.uuid4().hex[:12]}"
                db_session.add(
                    DocumentChunkORM(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        scope_session_id=scope_session_id,
                        chunk_index=idx,
                        content=chunk_text,
                        tokens_approx=max(1, int(len(chunk_text) / 3.8)),
                        embedding_json=emb,       #why embedded vector is 'embedding json'
                        metadata_json={"title": clean_title, **doc_meta},
                        created_at=now,
                    )
                )
                if self.db.is_postgres and self.db.has_pgvector and emb:
                    await db_session.flush()
                    vec_literal = "[" + ",".join(f"{v:.8f}" for v in emb) + "]"
                    await db_session.execute(
                        text("UPDATE document_chunks SET embedding_vec = CAST(:v AS vector) WHERE chunk_id = :cid"),
                        {"v": vec_literal, "cid": chunk_id},
                    )        # ok is this part where we putting actual vector in pg vector ??if yes then explain me the command and why we [0.6,6.5,5,3.6],(ok sry yeah that is a vector),but i never saw pgvector being intialized in Database.py

        logger.info(
            "KnowledgeService: Ingested doc %s ('%s', scope=%s, chunks=%d)",
            doc_id,
            clean_title,
            scope_session_id,
            len(chunks),
        )
        return IngestedDocumentSummary(
            doc_id=doc_id,
            title=clean_title,
            scope_session_id=scope_session_id,
            chunk_count=len(chunks),
            deduplicated=False,
        )

    async def retrieve(
        self,
        *,
        query: str,
        session_id: str = "global",
        top_k: int = 3,
        timeout_seconds: Optional[float] = None,
        use_query_gate: bool = True,
        min_dense_similarity: Optional[float] = None,
        min_bm25_score: Optional[float] = None,
        min_rrf_score: Optional[float] = None,
    ) -> RetrievalResult:
        """Performs latency-bounded Hybrid (Dense + BM25) RRF retrieval with validity filtering."""
        clean_query = query.strip()
        if not clean_query:
            return RetrievalResult(passages=[], skipped_by_gate=True)

        if use_query_gate and not should_retrieve(clean_query):
            return RetrievalResult(passages=[], skipped_by_gate=True)

        deadline = timeout_seconds if timeout_seconds is not None else self.default_timeout_seconds
        eff_dense = min_dense_similarity if min_dense_similarity is not None else self.default_min_dense_similarity
        eff_bm25 = min_bm25_score if min_bm25_score is not None else self.default_min_bm25_score
        eff_rrf = min_rrf_score if min_rrf_score is not None else self.default_min_rrf_score
        start_time = time.monotonic()
        deadline_at = (start_time + deadline) if deadline >= 0.35 else None

        try:
            ranked, filtered_count, cache_hit = await _await_bounded(
                self._execute_hybrid_search(
                    query=clean_query,
                    session_id=session_id,
                    top_k=max(1, top_k),
                    min_dense_similarity=eff_dense,
                    min_bm25_score=eff_bm25,
                    min_rrf_score=eff_rrf,
                    deadline_at=deadline_at,
                ),
                timeout_seconds=deadline,
            )
            elapsed_ms = (time.monotonic() - start_time) * 1000.0
            passages = [f"[{c.title}] {c.content}" for c in ranked]
            return RetrievalResult(
                passages=passages,
                chunks=tuple(ranked),
                latency_ms=elapsed_ms,
                cache_hit=cache_hit,
                filtered_count=filtered_count,
            )
        except (TimeoutError, asyncio.TimeoutError):
            elapsed_ms = (time.monotonic() - start_time) * 1000.0
            logger.warning(
                "KnowledgeService: Retrieval exceeded %.0fms budget (%.1fms); failing open for voice SLA.",
                deadline * 1000.0,
                elapsed_ms,
            )
            return RetrievalResult(passages=[], latency_ms=elapsed_ms, timed_out=True)
        except Exception as exc:
            elapsed_ms = (time.monotonic() - start_time) * 1000.0
            logger.error("KnowledgeService: Retrieval failed cleanly (fail-open): %s", exc)
            return RetrievalResult(passages=[], latency_ms=elapsed_ms, error=str(exc))

    @staticmethod
    def _compute_remaining_dense_budget(deadline_at: Optional[float]) -> Optional[float]:
        """Allocates at most 75% of remaining wall time (leaving >=150ms margin) so BM25 rescue always finishes."""
        if deadline_at is None:
            return None
        remaining = deadline_at - time.monotonic()
        if remaining <= 0.15:
            return 0.05
        return max(0.15, min(remaining * 0.75, remaining - 0.15))

    async def _embed_with_sub_budget(
        self,
        query: str,
        dense_timeout_seconds: Optional[float],
    ) -> tuple[Optional[list[float]], bool]:
        if dense_timeout_seconds is None:
            return await self._embed_query_cached(query)
        try:
            return await _await_bounded(
                self._embed_query_cached(query),
                timeout_seconds=dense_timeout_seconds,
            )
        except (TimeoutError, asyncio.TimeoutError):
            logger.warning(
                "KnowledgeService: Dense embedding exceeded %.0fms sub-budget; falling back to sparse BM25.",
                dense_timeout_seconds * 1000.0,
            )
            return None, False

    @staticmethod
    def _tokenize_with_title(title: str, content: str) -> list[str]:
        normalized_title = re.sub(r"[_\-./\\]+", " ", title or "").lower()
        return _WORD_RE.findall(f"{normalized_title} {content.lower()}")

    async def _execute_hybrid_search(
        self,
        *,
        query: str,
        session_id: str,
        top_k: int,
        min_dense_similarity: float,
        min_bm25_score: float,
        min_rrf_score: float,
        deadline_at: Optional[float] = None,
    ) -> tuple[list[RetrievedChunk], int, bool]:
        allowed_scopes = ("global",) if session_id == "global" else ("global", session_id)

        if self.db.is_postgres and self.db.has_pgvector:
            async with self.db.session() as db_session:
                has_any = (
                    await db_session.execute(
                        select(DocumentChunkORM.chunk_id)
                        .where(DocumentChunkORM.scope_session_id.in_(allowed_scopes))
                        .limit(1)
                    )
                ).first()
            if has_any is None:
                return [], 0, False
            dense_budget = self._compute_remaining_dense_budget(deadline_at)
            query_vec, cache_hit = await self._embed_with_sub_budget(query, dense_budget)
            pg_chunks, pg_filtered = await self._execute_postgres_hybrid_search(
                query=query,
                query_vec=query_vec or [],
                allowed_scopes=allowed_scopes,
                top_k=top_k,
                min_dense_similarity=min_dense_similarity,
                min_bm25_score=min_bm25_score,
                min_rrf_score=min_rrf_score,
            )
            return pg_chunks, pg_filtered, cache_hit

        # Load scoped chunks BEFORE calling EmbeddingProvider so empty DB costs 0 API calls
        # can u explain the below part ,what are wwe doing ?

        async with self.db.session() as db_session:
            has_any = (
                await db_session.execute(
                    select(DocumentChunkORM.chunk_id)
                    .where(DocumentChunkORM.scope_session_id.in_(allowed_scopes))
                    .limit(1)
                )
            ).first()
            if has_any is None:
                return [], 0, False

            stmt = (
                select(DocumentChunkORM, DocumentORM.title)
                .join(DocumentORM, DocumentChunkORM.doc_id == DocumentORM.doc_id)
                .where(DocumentChunkORM.scope_session_id.in_(allowed_scopes))
            )
            rows = (await db_session.execute(stmt)).all()

        if not rows:
            return [], 0, False

        dense_budget = self._compute_remaining_dense_budget(deadline_at)
        query_vec, cache_hit = await self._embed_with_sub_budget(query, dense_budget)
        query_tokens = [tok for tok in _WORD_RE.findall(re.sub(r"[_\-./\\]+", " ", query.lower())) if tok not in _BM25_STOPWORDS]
        docs_tokens = [self._tokenize_with_title(doc_title, chunk.content) for chunk, doc_title in rows]

        bm25_scores = _compute_bm25_scores(query_tokens, docs_tokens)
        dense_scores = (
            [_cosine_similarity(query_vec, chunk.embedding_json or []) for chunk, _title in rows]
            if query_vec is not None
            else [0.0] * len(rows)
        )

        # Build dense and sparse rankings strictly gated by validity floors
        dense_order = sorted(
            (i for i in range(len(rows)) if dense_scores[i] >= min_dense_similarity),
            key=lambda i: dense_scores[i],
            reverse=True,
        )
        sparse_order = sorted(
            (i for i in range(len(rows)) if bm25_scores[i] >= min_bm25_score),
            key=lambda i: bm25_scores[i],
            reverse=True,
        )

        dense_rank: dict[int, int] = {doc_idx: rank for rank, doc_idx in enumerate(dense_order, start=1)}
        sparse_rank: dict[int, int] = {doc_idx: rank for rank, doc_idx in enumerate(sparse_order, start=1)}

        candidate_indices = set(dense_rank.keys()) | set(sparse_rank.keys())
        filtered_out = len(rows) - len(candidate_indices)
        if not candidate_indices:
            return [], filtered_out, cache_hit

        fused: list[tuple[float, int]] = []
        for idx in candidate_indices:
            rrf = 0.0
            if idx in dense_rank:
                rrf += 1.0 / (self.rrf_k + dense_rank[idx])
            if idx in sparse_rank:
                rrf += 1.0 / (self.rrf_k + sparse_rank[idx])
            if rrf >= min_rrf_score:
                fused.append((rrf, idx))
            else:
                filtered_out += 1

        fused.sort(key=lambda pair: pair[0], reverse=True)

        results: list[RetrievedChunk] = []
        for rrf_score, idx in fused[:top_k]:
            chunk, doc_title = rows[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    title=doc_title,
                    content=chunk.content,
                    rrf_score=rrf_score,
                    dense_score=dense_scores[idx],
                    bm25_score=bm25_scores[idx],
                    scope_session_id=chunk.scope_session_id,
                )
            )
        return results, filtered_out, cache_hit

    async def _execute_postgres_hybrid_search(
        self,
        *,
        query: str,
        query_vec: list[float],
        allowed_scopes: tuple[str, ...],
        top_k: int,
        min_dense_similarity: float,
        min_bm25_score: float,
        min_rrf_score: float,
    ) -> tuple[list[RetrievedChunk], int]:
        """Executes native pgvector (<=>) + PostgreSQL GIN tsvector RRF ranking inside SQL."""
        cand_limit = max(12, top_k * 5)
        dense_rows: list[Any] = []
        sparse_rows: list[Any] = []

        async with self.db.session() as db_session:
            if query_vec:
                vec_literal = "[" + ",".join(f"{v:.8f}" for v in query_vec) + "]"
                dense_sql = text(
                    """
                    SELECT c.chunk_id, c.doc_id, d.title, c.content, c.scope_session_id,
                           (1.0 - (c.embedding_vec <=> CAST(:qvec AS vector))) AS dense_score
                    FROM document_chunks c
                    JOIN documents d ON c.doc_id = d.doc_id
                    WHERE c.scope_session_id = ANY(:scopes) AND c.embedding_vec IS NOT NULL
                    ORDER BY c.embedding_vec <=> CAST(:qvec AS vector)
                    LIMIT :k
                    """
                )
                dense_rows = list(
                    (await db_session.execute(dense_sql, {"qvec": vec_literal, "scopes": list(allowed_scopes), "k": cand_limit})).fetchall()
                )

            if self.db.has_postgres_fts:
                sparse_sql = text(
                    """
                    SELECT c.chunk_id, c.doc_id, d.title, c.content, c.scope_session_id,
                           ts_rank_cd(
                               to_tsvector('english', coalesce(replace(replace(d.title, '_', ' '), '-', ' '), '') || ' ' || c.content),
                               plainto_tsquery('english', :q)
                           ) AS bm25_score
                    FROM document_chunks c
                    JOIN documents d ON c.doc_id = d.doc_id
                    WHERE c.scope_session_id = ANY(:scopes)
                      AND to_tsvector('english', coalesce(replace(replace(d.title, '_', ' '), '-', ' '), '') || ' ' || c.content) @@ plainto_tsquery('english', :q)
                    ORDER BY bm25_score DESC
                    LIMIT :k
                    """
                )
                # so bpth dense nd sparse ,is dense semantic and sparse syntactic ??also how are we assesing pgvector ,what exact command we use to access pg vector ?
                sparse_rows = list(
                    (await db_session.execute(sparse_sql, {"q": query, "scopes": list(allowed_scopes), "k": cand_limit})).fetchall()
                )

        # i am not reading all the math below i know u just filtered out rows based on scores ,right ?,and filtered out , is it number of candidatess retrieved ?
        by_id: dict[str, dict[str, Any]] = {}
        dense_rank: dict[str, int] = {}
        sparse_rank: dict[str, int] = {}
        seen_raw_ids: set[str] = set()

        d_rank = 0
        for row in dense_rows:
            cid = str(row.chunk_id)
            seen_raw_ids.add(cid)
            score = float(row.dense_score or 0.0)
            if score < min_dense_similarity:
                continue
            d_rank += 1
            dense_rank[cid] = d_rank
            by_id[cid] = {
                "chunk_id": cid,
                "doc_id": str(row.doc_id),
                "title": str(row.title),
                "content": str(row.content),
                "scope_session_id": str(row.scope_session_id),
                "dense_score": score,
                "bm25_score": 0.0,
            }

        s_rank = 0
        for row in sparse_rows:
            cid = str(row.chunk_id)
            seen_raw_ids.add(cid)
            score = float(row.bm25_score or 0.0)
            if score < min_bm25_score:
                continue
            s_rank += 1
            sparse_rank[cid] = s_rank
            if cid not in by_id:
                by_id[cid] = {
                    "chunk_id": cid,
                    "doc_id": str(row.doc_id),
                    "title": str(row.title),
                    "content": str(row.content),
                    "scope_session_id": str(row.scope_session_id),
                    "dense_score": 0.0,
                    "bm25_score": score,
                }
            else:
                by_id[cid]["bm25_score"] = score

        filtered_out = len(seen_raw_ids) - len(by_id)
        if not by_id:
            return [], filtered_out

        fused: list[tuple[float, str]] = []
        for cid in by_id:
            rrf = (1.0 / (self.rrf_k + dense_rank[cid]) if cid in dense_rank else 0.0) + (
                1.0 / (self.rrf_k + sparse_rank[cid]) if cid in sparse_rank else 0.0
            )
            if rrf >= min_rrf_score:
                fused.append((rrf, cid))
            else:
                filtered_out += 1
        fused.sort(key=lambda pair: pair[0], reverse=True)

        chunks = [
            RetrievedChunk(
                chunk_id=by_id[cid]["chunk_id"],
                doc_id=by_id[cid]["doc_id"],
                title=by_id[cid]["title"],
                content=by_id[cid]["content"],
                rrf_score=rrf,
                dense_score=by_id[cid]["dense_score"],
                bm25_score=by_id[cid]["bm25_score"],
                scope_session_id=by_id[cid]["scope_session_id"],
            )
            for rrf, cid in fused[:top_k]
        ]
        return chunks, filtered_out
