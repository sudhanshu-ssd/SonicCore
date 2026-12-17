"""
test_knowledge_service.py — Stage 6 Tests for Voice-Bounded Hybrid RAG Engine.

Verifies:
  1. Overlapping paragraph/sentence TextChunker.
  2. Idempotent document ingestion (`content_hash` deduplication within scope).
  3. Hybrid Dense Vector + BM25 Lexical + RRF (k=60) retrieval ranking.
  4. Strict session scope isolation (private session uploads never leak across sessions).
  5. Voice critical-path Query Gate + strict timeout fail-open safety (<120ms budget).
  6. ContextBuilder prompt-injection isolation via `<external_reference_data>`.
  7. Offline `httpx.MockTransport` tests for OpenAI & Gemini HTTP embedding providers.
"""

from __future__ import annotations

import asyncio
import json
from typing import Sequence
import unittest

import httpx

from contextBuilder import ContextBuilder
from contracts import SessionState
from database import DatabaseManager
from knowledgeService import (
    DeterministicEmbeddingProvider,
    EmbeddingProvider,
    GeminiEmbeddingProvider,
    KnowledgeService,
    OpenAIEmbeddingProvider,
    TextChunker,
    should_retrieve,
)


class CountingSlowEmbedder(EmbeddingProvider):
    """Test helper measuring query-gate skips and simulated timeout fail-open behavior."""

    def __init__(self, delay_seconds: float = 0.0) -> None:
        self.dimensions = 128
        self.delay_seconds = delay_seconds
        self.calls = 0
        self._inner = DeterministicEmbeddingProvider(dimensions=128)

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        return await self._inner.embed_texts(texts)


class TestTextChunkerAndQueryGate(unittest.TestCase):
    def test_chunker_splits_paragraphs_with_overlap(self) -> None:
        chunker = TextChunker(chunk_size=120, chunk_overlap=25)
        text = (
            "Paragraph one describes SonicCore's sub-500ms WebRTC audio pipeline.\n\n"
            "Paragraph two explains how ApprovalManager enforces cryptographic SHA-256 binding.\n\n"
            "Paragraph three details how ToolRunner blocks blind retries on OUTCOME_UNKNOWN."
        )
        chunks = chunker.chunk_text(text)
        self.assertGreaterEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 140)

    def test_query_gate_skips_fillers_and_allows_knowledge_queries(self) -> None:
        for filler in ("yes", "Okay.", "send it", "mhmm", "no", "hi", "cancel", "What's that again?", "I would"):
            self.assertFalse(should_retrieve(filler), msg=f"Should skip trivial filler: {filler}")
        for real_query in (
            "How does SonicCore prevent duplicate emails?",
            "Explain ResultGate revision check",
            "Tell me about Acme Q3 pricing",
        ):
            self.assertTrue(should_retrieve(real_query), msg=f"Should retrieve for: {real_query}")


class TestHybridRAGKnowledgeService(unittest.TestCase):
    def test_hybrid_rrf_ingestion_retrieval_and_context_builder_integration(self) -> None:
        async def _run() -> None:
            db = DatabaseManager("sqlite+aiosqlite:///:memory:")
            try:
                await db.init_models()
                ks = KnowledgeService(db, offline_mode=True)

                # Ingest shared architecture docs ("global")
                s1 = await ks.ingest_document(
                    title="SonicCore Durability Architecture",
                    content=(
                        "SonicCore protects external side effects using a persistent tool_executions ledger.\n\n"
                        "When email_send hits a network timeout, ToolRunner raises SideEffectTimeoutError and "
                        "marks the status OUTCOME_UNKNOWN so the LLM never blindly double-emails a visitor."
                    ),
                    scope_session_id="global",
                    source_type="architecture",
                )
                self.assertFalse(s1.deduplicated)
                self.assertGreaterEqual(s1.chunk_count, 1)

                # Re-ingesting identical document in same scope deduplicates
                s1_dup = await ks.ingest_document(
                    title="SonicCore Durability Architecture",
                    content=(
                        "SonicCore protects external side effects using a persistent tool_executions ledger.\n\n"
                        "When email_send hits a network timeout, ToolRunner raises SideEffectTimeoutError and "
                        "marks the status OUTCOME_UNKNOWN so the LLM never blindly double-emails a visitor."
                    ),
                    scope_session_id="global",
                    source_type="architecture",
                )
                self.assertTrue(s1_dup.deduplicated)
                self.assertEqual(s1_dup.doc_id, s1.doc_id)

                # Ingest unrelated noise doc
                await ks.ingest_document(
                    title="Cafeteria Lunch Schedule",
                    content="Tuesday serves pasta primavera and seasonal fruit salad in building B.",
                    scope_session_id="global",
                )

                # Exact technical term + semantic phrasing should rank Architecture #1 via Hybrid RRF
                res = await ks.retrieve(
                    query="What happens on SideEffectTimeoutError and OUTCOME_UNKNOWN?",
                    session_id="sess_cto_1",
                    top_k=2,
                )
                self.assertFalse(res.skipped_by_gate)
                self.assertFalse(res.timed_out)
                self.assertGreaterEqual(len(res.passages), 1)
                self.assertIn("SonicCore Durability Architecture", res.passages[0])
                self.assertGreater(res.chunks[0].bm25_score, 0.0)

                # Verify ContextBuilder safely quarantines retrieved passages outside system prompt
                cb = ContextBuilder()
                state = SessionState(session_id="sess_cto_1")
                snap = cb.build_snapshot(state, role="talker", retrieved_passages=res.passages)
                msgs = cb.to_provider_messages(snap)
                self.assertNotIn("OUTCOME_UNKNOWN", msgs[0]["content"])  # Not in system prompt!
                self.assertIn("<external_reference_data>", msgs[-1]["content"])
                self.assertIn("OUTCOME_UNKNOWN", msgs[-1]["content"])
            finally:
                await db.close()

        asyncio.run(_run())

    def test_strict_session_scope_isolation_prevents_cross_visitor_leaks(self) -> None:
        async def _run() -> None:
            db = DatabaseManager("sqlite+aiosqlite:///:memory:")
            try:
                await db.init_models()
                ks = KnowledgeService(db, offline_mode=True)

                await ks.ingest_document(
                    title="Visitor A Confidential Merger Brief",
                    content="Project Orion confidential acquisition budget is 420 million dollars.",
                    scope_session_id="sess_visitor_A",
                )
                await ks.ingest_document(
                    title="Visitor B Public Roadmap",
                    content="Project Horizon roadmap launches developer SDK in Q2.",
                    scope_session_id="sess_visitor_B",
                )

                # Visitor B searching for Visitor A's confidential term gets ZERO results from Visitor A
                leak_check = await ks.retrieve(
                    query="Project Orion acquisition budget million dollars",
                    session_id="sess_visitor_B",
                    top_k=3,
                )
                for p in leak_check.passages:
                    self.assertNotIn("Orion", p)
                    self.assertNotIn("420 million", p)

                # Visitor A searching sees their own uploaded brief
                own_check = await ks.retrieve(
                    query="Project Orion acquisition budget million dollars",
                    session_id="sess_visitor_A",
                    top_k=3,
                )
                self.assertGreaterEqual(len(own_check.passages), 1)
                self.assertIn("420 million", own_check.passages[0])
            finally:
                await db.close()

        asyncio.run(_run())

    def test_critical_path_query_gate_and_timeout_fail_open(self) -> None:
        async def _run() -> None:
            db = DatabaseManager("sqlite+aiosqlite:///:memory:")
            try:
                await db.init_models()

                # 1. Trivial turn never even triggers embedding API
                counting = CountingSlowEmbedder(delay_seconds=0.0)
                ks_fast = KnowledgeService(db, embedding_provider=counting)
                await ks_fast.ingest_document(title="Doc", content="Voice runtime facts.", scope_session_id="global")
                calls_after_ingest = counting.calls

                gated = await ks_fast.retrieve(query="yes send it", session_id="s1")
                self.assertTrue(gated.skipped_by_gate)
                self.assertEqual(gated.passages, [])
                self.assertEqual(counting.calls, calls_after_ingest)

                # 2. Slow embedder exceeds strict 30ms voice deadline -> fails open gracefully
                slow = CountingSlowEmbedder(delay_seconds=0.20)
                ks_slow = KnowledgeService(db, embedding_provider=slow, default_timeout_seconds=0.03)
                timed_out = await ks_slow.retrieve(
                    query="Explain latency invariants in SonicCore",
                    session_id="s1",
                )
                self.assertTrue(timed_out.timed_out)
                self.assertEqual(timed_out.passages, [])
                self.assertIsNone(timed_out.error)
            finally:
                await db.close()

        asyncio.run(_run())

    def test_http_embedding_providers_openai_and_gemini_mocked_offline(self) -> None:
        async def _run() -> None:
            def handler(request: httpx.Request) -> httpx.Response:
                if request.url.host == "api.openai.com":
                    return httpx.Response(200, json={"data": [{"index": 0, "embedding": [3.0, 4.0]}]})
                if request.url.host == "generativelanguage.googleapis.com":
                    return httpx.Response(200, json={"embeddings": [{"values": [0.0, 5.0]}]})
                return httpx.Response(404)

            transport = httpx.MockTransport(handler)
            oa = OpenAIEmbeddingProvider("sk-test", dimensions=2, http_transport=transport)
            gm = GeminiEmbeddingProvider("AIza-test", dimensions=2, http_transport=transport)

            try:
                oa_vecs = await oa.embed_texts(["hello"])
                gm_vecs = await gm.embed_texts(["world"])

                self.assertAlmostEqual(oa_vecs[0][0], 0.6, places=4)
                self.assertAlmostEqual(oa_vecs[0][1], 0.8, places=4)
                self.assertAlmostEqual(gm_vecs[0][1], 1.0, places=4)
            finally:
                await oa.aclose()
                await gm.aclose()

        asyncio.run(_run())

    def test_validity_threshold_rejects_irrelevant_queries_and_caches_embeddings(self) -> None:
        async def _run() -> None:
            db = DatabaseManager("sqlite+aiosqlite:///:memory:")
            try:
                await db.init_models()
                counting = CountingSlowEmbedder(delay_seconds=0.0)
                ks = KnowledgeService(
                    db,
                    embedding_provider=counting,
                    default_min_dense_similarity=0.30,
                    default_min_bm25_score=0.45,
                )

                # Empty corpus short-circuits BEFORE calling embedding API
                empty_res = await ks.retrieve(query="What is SonicCore latency?", session_id="empty_s")
                self.assertEqual(empty_res.passages, [])
                self.assertEqual(counting.calls, 0)

                await ks.ingest_document(
                    title="Postgres Outbox Guide",
                    content="TransactionalOutbox processes claim tokens and dead-letters poison pills cleanly.",
                    scope_session_id="global",
                )
                calls_after_ingest = counting.calls

                # Stopword/unrelated query must NOT leak noisy chunks into Talker
                irrelevant = await ks.retrieve(
                    query="What is the weather in Mars today?",
                    session_id="global",
                )
                self.assertEqual(irrelevant.passages, [])
                self.assertGreaterEqual(irrelevant.filtered_count, 1)
                self.assertFalse(irrelevant.cache_hit)
                self.assertEqual(counting.calls, calls_after_ingest + 1)

                # Repeating query hits LRU embedding cache (zero extra embed_texts call)
                repeated = await ks.retrieve(
                    query="what is the weather in mars today?",
                    session_id="global",
                )
                self.assertTrue(repeated.cache_hit)
                self.assertEqual(counting.calls, calls_after_ingest + 1)

                # Slow dense embedder within >=350ms deadline falls back cleanly to local BM25 sparse hits
                slow_for_hybrid = CountingSlowEmbedder(delay_seconds=0.8)
                ks_rescue = KnowledgeService(
                    db,
                    embedding_provider=slow_for_hybrid,
                    default_timeout_seconds=0.5,
                )
                rescued = await ks_rescue.retrieve(
                    query="How does TransactionalOutbox handle poison pills?",
                    session_id="global",
                )
                self.assertFalse(rescued.timed_out)
                self.assertTrue(any("TransactionalOutbox" in p for p in rescued.passages))

                # Underscored document title tokens match even when sparse query names the filename
                await ks_rescue.ingest_document(
                    title="future_goals_updated.md",
                    content="Target role: build real-time agentic systems and ship in production.",
                    scope_session_id="sess_titles",
                )
                titled = await ks_rescue.retrieve(
                    query="What is in my future goals updated file?",
                    session_id="sess_titles",
                )
                self.assertFalse(titled.timed_out)
                self.assertTrue(any("Target role" in p for p in titled.passages))
            finally:
                await db.close()

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
