import os

os.environ.setdefault("EMBEDDING_PROVIDER", "hash")
os.environ.setdefault("EMBEDDING_DIMS", "256")
os.environ.setdefault("FILINGS_INDEX", "test-filings")
os.environ.setdefault("SEARCH_PIPELINE", "test-filings-hybrid")
