"""Embedding client backed by the official Google Gemini SDK (google-genai)."""

import logging
from functools import lru_cache

from google import genai
from google.genai import types

from app.config import get_settings

logger = logging.getLogger(__name__)


@lru_cache
def get_genai_client() -> genai.Client:
    settings = get_settings()
    return genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(
                attempts=settings.retry_attempts,
                initial_delay=settings.retry_initial_delay,
                max_delay=settings.retry_max_delay,
            )
        ),
    )


async def embed_texts(
    texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT"
) -> list[list[float]]:
    """Batch-embed texts, respecting the configured batch size.

    The Gemini embedding endpoint accepts at most 100 inputs per request, and
    caps a request at roughly 20k tokens, so `embedding_batch_size` must stay
    below both. Rate-limit backoff is handled by the client's retry options.
    """
    settings = get_settings()
    client = get_genai_client()
    batch_size = settings.embedding_batch_size
    total_batches = (len(texts) + batch_size - 1) // batch_size
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        response = await client.aio.models.embed_content(
            model=settings.embedding_model,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=settings.embedding_dimensions,
            ),
        )
        vectors.extend(list(embedding.values) for embedding in response.embeddings)
        if total_batches > 1:
            logger.info(
                "Embedded batch %d/%d (%d/%d texts)",
                start // batch_size + 1,
                total_batches,
                len(vectors),
                len(texts),
            )
    return vectors


async def embed_query(text: str) -> list[float]:
    return (await embed_texts([text], task_type="RETRIEVAL_QUERY"))[0]
