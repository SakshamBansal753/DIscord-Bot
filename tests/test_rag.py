"""Unit tests for Discord Lab Web RAG retriever and tools."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import httpx

from discord_lab.orchestrator import ToolContext, ToolRegistry
from discord_lab.rag.retriever import (
    RAGError,
    SearchHit,
    WebRAGRetriever,
    chunk_text,
    extract_readable_text,
    rank_chunks,
    validate_public_url,
)
from discord_lab.rag.tools import register_rag_tools


class TestRAGHelpersAndSSRF(unittest.TestCase):
    """Tests SSRF URL validation, HTML extraction, chunking, and ranking."""

    def test_ssrf_blocks_local_and_private_targets(self) -> None:
        for bad_url in (
            "file:///etc/passwd",
            "ftp://example.com/file",
            "http://localhost:8080/admin",
            "http://127.0.0.1:11434/api",
        ):
            with self.assertRaises(RAGError):
                validate_public_url(bad_url)

        with patch(
            "discord_lab.rag.retriever.socket.getaddrinfo",
            return_value=[(2, 1, 6, "", ("192.168.1.50", 0))],
        ):
            with self.assertRaises(RAGError):
                validate_public_url("https://internal.example.com")

        with patch(
            "discord_lab.rag.retriever.socket.getaddrinfo",
            return_value=[(2, 1, 6, "", ("93.184.216.34", 0))],
        ):
            self.assertEqual(
                validate_public_url("https://example.com/guide"),
                "https://example.com/guide",
            )

    def test_html_extraction_chunking_and_ranking(self) -> None:
        html = (
            "<html><head><title>Elden Ring Patch Guide</title>"
            "<script>var secret = 1;</script></head>"
            "<body><nav>Menu Home</nav>"
            "<p>Latest patch buffed Greatsword poise damage and bleed scaling.</p>"
            "<p>Unrelated weather forecast for tomorrow.</p></body></html>"
        )
        title, text = extract_readable_text(html)
        self.assertEqual(title, "Elden Ring Patch Guide")
        self.assertNotIn("var secret", text)
        self.assertNotIn("Menu Home", text)

        chunks = chunk_text("word " * 220, chunk_size=300, overlap=50)
        self.assertGreater(len(chunks), 2)

        ranked = rank_chunks(
            [
                "General server tips and audio setup.",
                "Best Elden Ring bleed greatsword build after the latest patch update.",
                "Cooking pasta instructions.",
            ],
            "Elden Ring patch bleed build",
            top_k=2,
        )
        self.assertIn("bleed greatsword", ranked[0][0])


class TestWebRAGRetrieverAndTools(unittest.IsolatedAsyncioTestCase):
    """Tests WebRAGRetriever search+fetch pipeline, caching, and ToolRegistry integration."""

    async def test_search_and_retrieve_with_cache_and_tools(self) -> None:
        search_calls = 0

        def fake_search(query: str, max_results: int, topic: str) -> list[SearchHit]:
            nonlocal search_calls
            search_calls += 1
            return [
                SearchHit(
                    title="Hades 2 Patch Notes",
                    url="https://example.com/hades2-patch",
                    snippet="Weapon aspect balance changes.",
                ),
                SearchHit(
                    title="Another Guide",
                    url="https://example.com/hades2-build",
                    snippet="Top keepsakes and arcana cards.",
                ),
            ]

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text=(
                    "<html><head><title>Hades 2 Guide</title></head><body>"
                    "<p>The latest Hades 2 patch buffed Melinoe staff aspect and Boons.</p>"
                    "</body></html>"
                ),
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        retriever = WebRAGRetriever(
            search_backend=fake_search,
            http_client=client,
            validate_url_fn=lambda u: u,
        )
        registry = ToolRegistry()
        register_rag_tools(registry, retriever)
        ctx = ToolContext(guild_id=1, channel_id=2, user_id=3, username="Tester")

        try:
            res = await registry.execute(
                "rag_web_search",
                {"query": "Hades 2 latest patch build", "deep_fetch": True},
                ctx,
            )
            self.assertTrue(res.success)
            self.assertEqual(len(res.data["search_results"]), 2)
            self.assertGreater(len(res.data["retrieved_passages"]), 0)
            self.assertIn("Melinoe", res.data["retrieved_passages"][0]["excerpt"])

            # Second identical search hits TTL cache.
            await retriever.search("Hades 2 latest patch build")
            self.assertEqual(search_calls, 1)

            page_res = await registry.execute(
                "rag_read_webpage",
                {"url": "https://example.com/hades2-patch", "query": "staff aspect"},
                ctx,
            )
            self.assertTrue(page_res.success)
            self.assertGreater(page_res.data["count"], 0)
        finally:
            await client.aclose()


if __name__ == "__main__":
    unittest.main()
