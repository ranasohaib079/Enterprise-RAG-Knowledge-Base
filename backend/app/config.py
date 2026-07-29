from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Database
    database_url: str = "postgresql+asyncpg://rag:rag@localhost:5432/rag"

    # LLM provider: Google Gemini via the official google-genai SDK
    gemini_api_key: str = ""
    chat_model: str = "gemini-3.6-flash"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768
    # "low" keeps latency to the first streamed token down, which suits grounded
    # extraction. Set empty to send no thinking config at all: Gemini 2.x models
    # reject thinking_level and expect a token budget instead.
    thinking_level: str = "low"
    # google-genai does not retry at all unless retry options are supplied. The
    # free tier meters embeddings per text (not per request) over a 60s window,
    # so the backoff has to be able to outlast a full window.
    retry_attempts: int = 6
    retry_initial_delay: float = 8.0
    retry_max_delay: float = 90.0

    # Ingestion
    upload_dir: str = "data/uploads"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    embedding_batch_size: int = 64
    max_upload_mb: int = 50

    # Retrieval
    top_k: int = 6
    # Cosine similarity below this on every retrieved chunk => "not found" answer
    score_threshold: float = 0.15

    # API
    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def sync_database_url(self) -> str:
        return self.database_url.replace("+asyncpg", "+psycopg")


@lru_cache
def get_settings() -> Settings:
    return Settings()
