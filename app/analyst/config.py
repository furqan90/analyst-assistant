"""All settings come from the environment (.env in Docker Compose)."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # OpenSearch
    opensearch_url: str = "https://localhost:9200"
    opensearch_user: str = "admin"
    opensearch_password: str = ""
    opensearch_verify_certs: bool = False  # the dev image ships a self-signed certificate
    filings_index: str = "filings"
    search_pipeline: str = "filings-hybrid"

    # OpenAI
    openai_api_key: str = ""
    openai_model: str = "gpt-6-luna"
    embedding_model: str = "text-embedding-3-small"
    embedding_dims: int = 1536
    # "openai" for real use; "hash" is an offline stand-in for tests (no meaning, just stable vectors)
    embedding_provider: str = "openai"

    # SEC EDGAR: the SEC asks every client to identify itself with a name and an email
    sec_user_agent: str = ""
    seed_file: str = "/seed/companies.csv"
    cache_dir: str = "/cache"
    eightk_days: int = 365
    eightk_max: int = 10
    tenk_items: str = "1,1A,1C,3,7,7A"

    # Search
    hybrid_weights: tuple[float, float] = (0.3, 0.7)  # keyword, vector
    top_k: int = 8


@lru_cache
def settings() -> Settings:
    return Settings()
