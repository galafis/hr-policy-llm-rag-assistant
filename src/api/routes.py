from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from loguru import logger

from src.api.schemas import (
    CitationSchema,
    FeedbackRequest,
    HealthResponse,
    IndexResponse,
    QueryRequest,
    QueryResponse,
)
from src.config.settings import get_settings

router = APIRouter(prefix="/api/v1")


# ------------------------------------------------------------------
# GET /health
# ------------------------------------------------------------------
@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Return current application health status."""

    settings = get_settings()
    state = request.app.state

    vectorstore_loaded: bool = getattr(state, "vectorstore", None) is not None
    llm_available: bool = getattr(state, "llm", None) is not None
    documents_indexed: int = getattr(state, "documents_indexed", 0)

    return HealthResponse(
        status="ok" if vectorstore_loaded and llm_available else "degraded",
        version=settings.version,
        vectorstore_loaded=vectorstore_loaded,
        llm_available=llm_available,
        documents_indexed=documents_indexed,
    )


# ------------------------------------------------------------------
# POST /query
# ------------------------------------------------------------------
@router.post("/query", response_model=QueryResponse)
async def query(body: QueryRequest, request: Request) -> QueryResponse:
    """Execute a RAG query against the HR policy knowledge base."""

    start = time.perf_counter()
    rag_chain = getattr(request.app.state, "rag_chain", None)

    if rag_chain is None:
        return QueryResponse(
            answer="The RAG pipeline is not initialised. Please index documents first.",
            citations=[],
            confidence=0.0,
            sources_used=0,
            fallback_triggered=True,
            guardrail_flags=["rag_chain_unavailable"],
            latency_ms=_elapsed_ms(start),
        )

    try:
        result: dict[str, Any] = rag_chain.query(
            question=body.question,
            top_k=body.top_k,
        )
    except Exception:
        logger.exception("RAG query failed for question: {}", body.question)
        return QueryResponse(
            answer="An internal error occurred while processing your question.",
            citations=[],
            confidence=0.0,
            sources_used=0,
            fallback_triggered=True,
            guardrail_flags=["internal_error"],
            latency_ms=_elapsed_ms(start),
        )

    citations: list[CitationSchema] = []
    if body.include_sources:
        for src in result.get("sources", []):
            citations.append(
                CitationSchema(
                    policy_number=src.get("policy_number", "N/A"),
                    policy_title=src.get("policy_title", "N/A"),
                    section=src.get("section", "N/A"),
                    relevance_score=round(float(src.get("relevance_score", 0.0)), 4),
                )
            )

    return QueryResponse(
        answer=result.get("answer", ""),
        citations=citations,
        confidence=round(float(result.get("confidence", 0.0)), 4),
        sources_used=len(citations),
        fallback_triggered=result.get("fallback_triggered", False),
        guardrail_flags=result.get("guardrail_flags", []),
        latency_ms=_elapsed_ms(start),
    )


# ------------------------------------------------------------------
# POST /index
# ------------------------------------------------------------------
@router.post("/index", response_model=IndexResponse)
async def index_documents(request: Request) -> IndexResponse:
    """Trigger (re-)indexing of policy documents into the vector store."""

    settings = get_settings()
    policies_dir = Path(settings.vectorstore.path).parent.parent / "docs" / "policies"

    try:
        from src.rag.document_loader import PolicyDocumentLoader

        loader = PolicyDocumentLoader(
            policies_dir=policies_dir,
            chunk_size=settings.vectorstore.chunk_size,
            chunk_overlap=settings.vectorstore.chunk_overlap,
        )
        documents = loader.load_documents()
        chunks = loader.chunk_documents(documents)

        embedding_manager = getattr(request.app.state, "embedding_manager", None)
        if embedding_manager is not None:
            embedding_manager.index(chunks)
            request.app.state.documents_indexed = len(documents)

        logger.info(
            "Indexed {} documents ({} chunks) into '{}'",
            len(documents),
            len(chunks),
            settings.vectorstore.collection,
        )

        return IndexResponse(
            status="ok",
            documents_loaded=len(documents),
            chunks_created=len(chunks),
            collection_name=settings.vectorstore.collection,
        )

    except Exception:
        logger.exception("Document indexing failed")
        return IndexResponse(
            status="error",
            documents_loaded=0,
            chunks_created=0,
            collection_name=settings.vectorstore.collection,
        )


# ------------------------------------------------------------------
# POST /feedback
# ------------------------------------------------------------------
@router.post("/feedback")
async def submit_feedback(body: FeedbackRequest) -> dict[str, str]:
    """Record user feedback for a given question-answer pair."""

    logger.info(
        "Feedback received — rating={} question='{}'",
        body.rating,
        body.question[:80],
    )
    # In production this would persist to a database or analytics service.
    return {"status": "recorded"}


# ------------------------------------------------------------------
# GET /policies
# ------------------------------------------------------------------
@router.get("/policies")
async def list_policies() -> list[dict[str, str]]:
    """Return metadata for every policy document on disk."""

    settings = get_settings()
    policies_dir = Path(settings.vectorstore.path).parent.parent / "docs" / "policies"

    if not policies_dir.exists():
        return []

    from src.rag.document_loader import PolicyDocumentLoader

    loader = PolicyDocumentLoader(policies_dir=policies_dir)
    documents = loader.load_documents()

    policies: list[dict[str, str]] = []
    for doc in documents:
        meta = doc.metadata
        policies.append(
            {
                "policy_number": meta.get("policy_number", "N/A"),
                "title": meta.get("title", "N/A"),
                "version": meta.get("version", "N/A"),
            }
        )
    return policies


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def _elapsed_ms(start: float) -> float:
    """Return elapsed milliseconds since *start*."""
    return round((time.perf_counter() - start) * 1000, 2)
