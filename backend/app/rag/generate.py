"""Grounded answer generation with token streaming."""

from collections.abc import AsyncGenerator

from google.genai import types

from app.config import get_settings
from app.rag.embeddings import get_genai_client
from app.rag.prompts import SYSTEM_PROMPT, format_context
from app.rag.retriever import RetrievedChunk


async def stream_answer(
    question: str,
    chunks: list[RetrievedChunk],
    history: list[dict],
) -> AsyncGenerator[str, None]:
    """Stream the LLM answer grounded in the retrieved chunks.

    `history` is a list of {"role", "content"} dicts for prior turns
    (most recent turns only; the current question is passed separately).
    """
    settings = get_settings()
    client = get_genai_client()

    # Gemini only accepts the "user" and "model" roles; the grounding prompt is
    # passed separately as a system instruction rather than as a turn.
    contents = [
        types.Content(
            role="model" if turn["role"] == "assistant" else "user",
            parts=[types.Part.from_text(text=turn["content"])],
        )
        for turn in history
    ]
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=question)]))

    thinking = (
        types.ThinkingConfig(thinking_level=settings.thinking_level)
        if settings.thinking_level
        else None
    )
    stream = await client.aio.models.generate_content_stream(
        model=settings.chat_model,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT.format(context=format_context(chunks)),
            temperature=0,
            thinking_config=thinking,
        ),
    )
    async for event in stream:
        if event.text:
            yield event.text
