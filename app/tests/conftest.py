import os

os.environ.setdefault("EMBEDDING_DIMS", "256")
os.environ.setdefault("OPENAI_API_KEY", "not-a-real-key")
os.environ.setdefault("EMBEDDING_MODEL", "test-hash")
os.environ.setdefault("FILINGS_INDEX", "test-filings")
os.environ.setdefault("FILINGS_ALIAS", "test-filings-live")
os.environ.setdefault("INGEST_PIPELINE", "test-filings-fingerprint")
os.environ.setdefault("SEARCH_PIPELINE", "test-filings")
