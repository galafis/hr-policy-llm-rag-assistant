from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from src.config.settings import get_settings


# ------------------------------------------------------------------
# Lifespan (startup / shutdown)
# ------------------------------------------------------------------
@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialise shared resources on startup and tear them down on shutdown."""

    settings = get_settings()
    logger.info("Starting {} v{}", settings.app_name, settings.version)

    # -- Vector store ------------------------------------------------
    vectorstore = None
    try:
        from src.rag.document_loader import PolicyDocumentLoader

        policies_dir = Path(settings.vectorstore.path).parent.parent / "docs" / "policies"
        loader = PolicyDocumentLoader(
            policies_dir=policies_dir,
            chunk_size=settings.vectorstore.chunk_size,
            chunk_overlap=settings.vectorstore.chunk_overlap,
        )
        documents = loader.load_documents()
        chunks = loader.chunk_documents(documents) if documents else []

        app.state.documents_indexed = len(documents)
        logger.info(
            "Loaded {} policy documents ({} chunks)", len(documents), len(chunks)
        )

        # Placeholder: in a full implementation an EmbeddingManager would
        # build or open a persistent Chroma / FAISS collection here.
        vectorstore = chunks  # kept as a simple reference for now
    except Exception:
        logger.exception("Failed to initialise vector store")

    app.state.vectorstore = vectorstore
    app.state.embedding_manager = None

    # -- LLM provider ------------------------------------------------
    llm = None
    api_key = settings.llm.openai_api_key
    if api_key:
        try:
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(  # type: ignore[assignment]
                model=settings.llm.openai_model,
                api_key=api_key,  # type: ignore[arg-type]
                temperature=settings.llm.temperature,
            )
            logger.info("LLM initialised: {}", settings.llm.openai_model)
        except Exception:
            logger.exception("Failed to initialise LLM provider")
    else:
        logger.warning(
            "No API key configured — running in degraded mode (FakeLLM)"
        )
        try:
            from langchain_community.llms.fake import FakeListLLM

            llm = FakeListLLM(  # type: ignore[assignment]
                responses=[
                    "This is a placeholder response. Configure an API key for real answers."
                ]
            )
        except Exception:
            logger.exception("Failed to initialise FakeLLM")

    app.state.llm = llm

    # -- RAG chain ---------------------------------------------------
    app.state.rag_chain = None
    if vectorstore is not None and llm is not None:
        try:
            # Future: instantiate HRPolicyRAGChain here once implemented.
            logger.info("RAG chain placeholder ready")
        except Exception:
            logger.exception("Failed to build RAG chain")

    logger.info("Startup complete")
    yield

    # -- Shutdown ----------------------------------------------------
    logger.info("Shutting down {}", settings.app_name)


# ------------------------------------------------------------------
# App factory
# ------------------------------------------------------------------
def create_app() -> FastAPI:
    """Build and return the configured :class:`FastAPI` application."""

    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.version,
        lifespan=_lifespan,
    )

    # -- CORS --------------------------------------------------------
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # -- Routes ------------------------------------------------------
    from src.api.routes import router

    app.include_router(router)

    # -- Error handlers ----------------------------------------------
    @app.exception_handler(ValueError)
    async def _value_error_handler(
        _request: Request, exc: ValueError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": str(exc)},
        )

    @app.exception_handler(FileNotFoundError)
    async def _file_not_found_handler(
        _request: Request, exc: FileNotFoundError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={"detail": str(exc)},
        )

    @app.exception_handler(Exception)
    async def _generic_error_handler(
        _request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("Unhandled exception")
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
        )

    return app
