import asyncio
import sys
from backend.app.services.rag_service import RAGService
from backend.app.core.config import settings

async def main():
    # Initialize RAGService directly from backend app
    rag = RAGService()
    await rag.initialize()

    print("\n🔍 Retriever Ready (type 'exit' or 'quit' to quit)")
    if not settings.gemini_api_key:
        print("⚠️  GEMINI_API_KEY is missing. Answer generation is disabled.")

    while True:
        try:
            query = input("\n🔍 Enter your query: ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break

        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue

        response = await rag.chat(query, retrieval_enabled=True)
        print(f"🔁 Rewrite: {response.rewrite.rewritten_query}")

        print("\n📄 Top Results:\n" + "-" * 50)
        for i, chunk in enumerate(response.chunks, 1):
            print(f"\nResult {i} (rank #{chunk.rank or i} | {chunk.scoring_method})")
            print(f"Source: {chunk.source} | Score: {chunk.score:.4f} [0-1 min-max per query]")
            print(f"Heading: {chunk.title}")
            vec = f"{chunk.vector_score:.4f}" if chunk.vector_score is not None else "-"
            fts = f"{chunk.fts_score:.4f}" if chunk.fts_score is not None else "-"
            fus = f"{chunk.fusion_score:.4f}" if chunk.fusion_score is not None else "-"
            rr = f"{chunk.rerank_raw:.2f}" if chunk.rerank_raw is not None else "-"
            rn = f"{chunk.rerank_norm:.4f}" if chunk.rerank_norm is not None else "-"
            print(f"Breakdown: vector={vec} fts={fts} fusion={fus} rerank_raw={rr} rerank_norm={rn}")
            # Print first 500 chars of content (similar to original)
            print("Content:\n", chunk.content[:500])

        if settings.gemini_api_key:
            print("\n🧠 Gemini Answer:\n")
            if response.answer.sql:
                print(f"SQL:\n{response.answer.sql}\n")
            print(response.answer.explanation)
            if response.answer.optimization_notes:
                print(f"\nOptimization Notes:\n{response.answer.optimization_notes}")
            if response.answer.assumptions:
                print(f"\nAssumptions:\n{response.answer.assumptions}")

        print("\n" + "=" * 60)

if __name__ == "__main__":
    asyncio.run(main())