"""All settings come from the environment (.env in Docker Compose)."""
from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # OpenSearch
    opensearch_url: str = "https://localhost:9200"
    opensearch_user: str = "admin"
    opensearch_password: str = ""
    opensearch_verify_certs: bool = False  # the dev image ships a self-signed certificate
    filings_index: str = "filings-v2"    # where ingestion writes
    filings_alias: str = "filings-live"  # what the agent searches; `analyst.ingest --switch` points it at filings_index
    ingest_pipeline: str = "filings-fingerprint"
    search_pipeline: str = "filings-v2"  # prefix: filings-v2-blend and filings-v2-rrf

    # OpenAI
    openai_api_key: str = ""
    openai_model: str = "gpt-6-luna"
    embedding_model: str = "text-embedding-3-small"
    embedding_dims: int = 1536
    embeddings_url: str = "https://api.openai.com/v1/embeddings"  # called by OpenSearch, not by this code

    # SEC EDGAR: the SEC asks every client to identify itself with a name and an email
    sec_user_agent: str = ""
    seed_file: str = "/seed/companies.csv"
    cache_dir: str = "/cache"
    eightk_days: int = 365
    eightk_max: int = 10
    tenk_items: str = "1,1A,1C,3,7,7A"

    # Search
    ranking: Literal["blend", "rrf"] = "blend"  # blend scores by weight, or reciprocal rank fusion
    hybrid_weights: tuple[float, float] = (0.3, 0.7)  # keyword, vector (blend only)
    top_k: int = 8


@lru_cache
def settings() -> Settings:
    return Settings()
