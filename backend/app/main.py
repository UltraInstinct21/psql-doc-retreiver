from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from psycopg_pool import AsyncConnectionPool

from backend.app.api.v1.router import api_router
from backend.app.core.config import settings
from backend.app.services.memory import SessionMemory
from backend.app.services.rag_service import RAGService


@asynccontextmanager
async def lifespan(app: FastAPI):
    pg_pool = AsyncConnectionPool(settings.pg_connection_string, open=False)
    await pg_pool.open()
    await SessionMemory.create_tables(pg_pool)

    app.state.pg_pool = pg_pool
    app.state.memory = SessionMemory(pg_pool)
    app.state.rag_service = RAGService()
    await app.state.rag_service.initialize()
    yield
    try:
        await app.state.rag_service.close()
    except Exception:
        pass
    try:
        await pg_pool.close(timeout=5.0)
    except Exception:
        pass


app = FastAPI(title=settings.app_name, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.frontend_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix=settings.api_v1_prefix)
