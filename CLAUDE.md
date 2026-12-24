# Analyst assistant: notes for Claude Code

Read README.md first. The design doc is linked there.

## Running on this machine (Windows, Docker Desktop)
- Everything runs in Docker Compose from the repo root: `docker compose up -d --build`.
- `.env` holds secrets (OpenAI key, OpenSearch password, SEC user agent). Never print, commit or echo its values.
  If it's missing, copy `.env.example` and ask the person to fill in the secrets themselves.
- Load data: `docker compose run --rm ingest python -m analyst.ingest --tickers MSFT AAPL` (a few tickers first,
  then `docker compose run --rm ingest` for all 50).
- Ask: `docker compose run --rm agent ask "question"`, or POST to http://localhost:8040/ask.
- OpenSearch: https://localhost:9200 (self-signed cert, user `admin`). Check chunks per Item with
  `_search` aggregations on `ticker` and `item` when ingestion looks wrong.
- Tracing: add `-f compose.observability.yml` once the observability platform is up (see README).

## Working on the code
- Python package in `app/analyst`; tests in `app/tests` (`cd app && pip install -e ".[dev]" && pytest`).
- OpenSearch does the fingerprints, embeddings and ranking; see `docs/ingestion-pipeline-d2.md` before changing `store.py`.
- Item splitting (`items.py`) is the most fragile part on real 10-Ks: add a fixture to `tests/fixtures` for any
  filing it gets wrong before changing the regex.
- Keep LEI as the shared key when later steps add AGE (ownership), Jena (ontology) and Mem0 (memory).
