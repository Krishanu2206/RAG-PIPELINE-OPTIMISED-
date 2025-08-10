import os
from rag_openai import RAGOpenAI

_engine: RAGOpenAI | None = None


def _get_engine() -> RAGOpenAI:
    global _engine
    if _engine is None:
        llm_model = os.getenv("LLM_MODEL", "gpt-5-mini")
        embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
        _engine = RAGOpenAI(
            llm_model=llm_model,
            embedding_model=embedding_model,
            backend="local",
            top_k=int(os.getenv("TOP_K", "6")),
            embed_batch_size=int(os.getenv("EMBED_BATCH", "64")),
            chunk_size=int(os.getenv("CHUNK_SIZE", "1200")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "200")),
            concurrency=int(os.getenv("CONCURRENCY", "8")),
            api_key=os.getenv("OPENAI_API_KEY"),
        )
    return _engine


async def run_rag(documents_url: str, questions: list[str]) -> list[str]:
    engine = _get_engine()
    await engine.process_and_index(documents_url)
    return await engine.answer_questions(questions, scope_url=documents_url)

async def store_known(documents_url: str, pairs: list[tuple[str, str]]) -> int:
    engine = _get_engine()
    await engine.store_known_answers(documents_url, pairs)
    return len(pairs)
