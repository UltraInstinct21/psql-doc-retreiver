import argparse
import asyncio
import asyncpg
import hashlib
import json
import logging
import time
from pathlib import Path

from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_postgres import PGEngine, PGVectorStore
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_CHUNKS_DIR = Path("chunks")
POSTGRES_USER = "sarthi"
POSTGRES_PASSWORD = "2106"
POSTGRES_HOST = "localhost"
POSTGRES_PORT = "5432"
POSTGRES_DB = "rag_db_qwen3"
TABLE_NAME = "pg_docs_topicwise"
VECTOR_SIZE = 1024
BATCH_SIZE = 64

CONNECTION_STRING = (
    f"postgresql+asyncpg://{POSTGRES_USER}:{POSTGRES_PASSWORD}"
    f"@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
)


def _build_chunk_identity(heading: str, content_sha1: str) -> str:
    clean_heading = heading.strip()
    digest = content_sha1[:16]
    return f"{clean_heading}#{digest}" if clean_heading else digest


def load_documents(chunks_dir: Path = DEFAULT_CHUNKS_DIR) -> list[Document]:
    if not chunks_dir.exists() or not chunks_dir.is_dir():
        raise FileNotFoundError(
            f"Chunks directory does not exist: {chunks_dir}. "
            "Pass --chunks-dir <path> explicitly (no silent fallback to chunks_final/)."
        )

    json_paths = sorted(chunks_dir.glob("*.json"))
    if not json_paths:
        raise ValueError(
            f"Chunks directory '{chunks_dir}' contains no .json files. "
            "Aborting ingestion."
        )

    docs = []
    for path in json_paths:
        with path.open() as f:
            chunk = json.load(f)

        content = chunk.get("content", "").strip()
        if not content:
            continue

        heading = str(chunk.get("heading", ""))
        content_sha1 = hashlib.sha1(content.encode("utf-8")).hexdigest()
        chunk_id = _build_chunk_identity(heading, content_sha1)

        docs.append(
            Document(
                page_content=content,
                metadata={
                    "heading": heading,
                    "level": chunk.get("level", -1),
                    "source": path.name,
                    "chunk_id": chunk_id,
                    "content_sha1": content_sha1,
                },
            )
        )

    if not docs:
        raise ValueError(
            f"Chunks directory '{chunks_dir}' contained only empty chunks. Aborting ingestion."
        )

    return docs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Embed JSON documentation chunks into PostgreSQL pgvector."
    )
    parser.add_argument(
        "--chunks-dir",
        type=Path,
        default=DEFAULT_CHUNKS_DIR,
        help="Explicit directory containing chunk JSON files (default: chunks/).",
    )
    parser.add_argument(
        "--table-name",
        type=str,
        default=TABLE_NAME,
        help=f"Target PostgreSQL table name (default: {TABLE_NAME}).",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Allow appending/resuming into an already-populated table.",
    )
    return parser.parse_args(argv)


async def main(
    chunks_dir: Path = DEFAULT_CHUNKS_DIR,
    table_name: str = TABLE_NAME,
    append: bool = False,
):
    docs = load_documents(chunks_dir)
    logger.info("Loaded %s documents from %s", len(docs), chunks_dir)

    embedding_model = OllamaEmbeddings(
        model="qwen3-embedding:8b",
        dimensions=1024,
    )

    pg_engine = PGEngine.from_connection_string(CONNECTION_STRING)
    try:
        await pg_engine.ainit_vectorstore_table(
            table_name=table_name,
            vector_size=VECTOR_SIZE,
        )
    except Exception as e:
        logger.info("Table already exists or initialization skipped: %s", e)

    db_url = CONNECTION_STRING.replace("postgresql+asyncpg://", "postgresql://")
    conn = None
    try:
        conn = await asyncpg.connect(db_url)
        await conn.execute(
            f"CREATE INDEX IF NOT EXISTS pg_docs_hnsw_idx ON {table_name} USING hnsw (embedding vector_cosine_ops);"
        )
        await conn.execute(
            f"CREATE INDEX IF NOT EXISTS pg_docs_fts_idx ON {table_name} USING gin(to_tsvector('english', content));"
        )
        logger.info("Database vector and FTS indexes initialized.")
    except Exception as e:
        logger.warning("Database index creation skipped/failed: %s", e)
    finally:
        if conn is not None:
            await conn.close()

    store = await PGVectorStore.create(
        engine=pg_engine,
        table_name=table_name,
        embedding_service=embedding_model,
    )

    # Check current count and guard against accidental mixing into a populated table
    conn = None
    try:
        conn = await asyncpg.connect(db_url)
        current_count = await conn.fetchval(f"SELECT count(*) FROM {table_name}")
    except Exception:
        current_count = 0
    finally:
        if conn is not None:
            await conn.close()

    if current_count > 0:
        if not append:
            logger.warning(
                "Target table '%s' already contains %s rows! Refusing to append without --append.",
                table_name,
                current_count,
            )
            raise RuntimeError(
                f"Table '{table_name}' already has {current_count} rows. "
                "Pass --append to resume/append or use --table-name for a new table."
            )
        logger.warning(
            "Appending/resuming into populated table '%s' (%s existing rows).",
            table_name,
            current_count,
        )
        if current_count >= len(docs):
            logger.info("All %s documents are already embedded in the database.", len(docs))
            return
        logger.info("Resuming from index %s", current_count)
        docs = docs[current_count:]

    start_time = time.time()
    for i in tqdm(range(0, len(docs), BATCH_SIZE), desc="Embedding"):
        await store.aadd_documents(docs[i : i + BATCH_SIZE])

    logger.info("Done in %.2fs", time.time() - start_time)


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(main(chunks_dir=args.chunks_dir, table_name=args.table_name, append=args.append))
