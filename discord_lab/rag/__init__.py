"""Live web search and webpage RAG retrieval module."""

from discord_lab.rag.retriever import RAGError, RetrievedPassage, SearchHit, WebRAGRetriever
from discord_lab.rag.tools import register_rag_tools

__all__ = [
    "RAGError",
    "RetrievedPassage",
    "SearchHit",
    "WebRAGRetriever",
    "register_rag_tools",
]
