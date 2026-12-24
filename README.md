# Analyst assistant

An agent that answers questions about corporate ownership and SEC filings, with a citation for every claim.
It is a test bed for the open source knowledge stack, one layer per component:

| Layer | Tool | Status |
| --- | --- | --- |
| Search and RAG | OpenSearch | **Step 1 (this)**: EDGAR filings, hybrid search, `search_filings` |
| Knowledge graph | Apache AGE | Step 2: GLEIF ownership, `resolve_entity`, `query_ownership` |
| Semantic | Apache Jena | Step 3: GLEIF ontologies, FIBO, risk taxonomy, `query_ontology` |
| Memory | Mem0 | Step 4: recall before and save after each turn |

Design doc: [Analyst assistant: agent design](https://claude.ai/artifact/R88Wu3p5C5sqbL3BQRkEHd).

## Step 1: what's here

- `docker-compose.yml`: OpenSearch 3.10.1 (security on), the `agent` API, an `ingest` job, and OpenSearch Dashboards
  (optional, `--profile dashboards`).
- `app/analyst/ingest.py`: for each company in `seed/companies.csv` (50 US filers), fetches the latest 10-K and the
  last year's 8-Ks from EDGAR, splits them into Items, chunks them, and sends one document per chunk to OpenSearch.
  10-K Items kept by default: 1, 1A, 1C, 3, 7, 7A (`TENK_ITEMS`). Downloads are cached in a Docker volume.
- `app/analyst/model.py`: registers the OpenAI embedding model inside OpenSearch, which then calls it by itself.
- `app/analyst/store.py`: the `filings-v2` index. OpenSearch fingerprints each chunk, embeds it, and keeps a keyword and
  a vector index on the same `semantic` field. Results are combined by weighted scores (`RANKING=blend`, 0.3 keyword /
  0.7 vector, the default) or by reciprocal rank fusion (`RANKING=rrf`). The agent searches through the alias
  `filings-live`. Design and reasons: [docs/ingestion-pipeline-d2.md](docs/ingestion-pipeline-d2.md).
- `app/analyst/agent.py`: an OpenAI model in a LangGraph tool loop, with one tool, `search_filings`.
  Passages come back tagged `[S1]`, `[S2]`... and the evidence composer (`evidence.py`) keeps only citations to
  real sources. Each source comes back with its exact text, its position in the Item, its EDGAR link, and fingerprints
  of the text and of the original filing.
- Every chunk carries `sensitivity: public`, and searches filter on the analyst's allowed levels. Step 5 adds the
  roles and document-level security on top.

## Run it

Needs Docker Desktop with at least 8 GB of memory, an OpenAI API key, and a name and email for the SEC.

```powershell
copy .env.example .env          # then fill in OPENSEARCH_PASSWORD, OPENAI_API_KEY, SEC_USER_AGENT
docker compose up -d --build    # OpenSearch + agent API on http://localhost:8040
docker compose run --rm ingest                         # all 50 companies (roughly 15-30 minutes)
docker compose run --rm ingest python -m analyst.ingest --tickers MSFT AAPL   # or just a few
docker compose run --rm agent ask "What cybersecurity incidents has Microsoft disclosed in the last year?"
```

Or over HTTP:

```powershell
curl -X POST http://localhost:8040/ask -H "Content-Type: application/json" `
  -d '{"question": "Which banks mention sanctions risk in their 10-K risk factors?", "analyst_id": "furqan"}'
```

The answer comes back with `sources` (company, form, date, Item, EDGAR link, exact passage) and `warnings` (citations that
pointed at nothing, or an answer with no citations).

Housekeeping (run each with `docker compose run --rm ingest python -m analyst.ingest ...`):

- `--update-key`: after changing `OPENAI_API_KEY`, give OpenSearch the new one. It keeps its own encrypted copy.
- `--switch`: after loading a new index (set `FILINGS_INDEX`), make the agent search it.

Reloading a filing embeds only the chunks whose text changed.

Cost guide: embedding the seed set is a few million tokens with `text-embedding-3-small`, well under a dollar.

## Tracing (agentic-observability-platform)

With the platform running:

1. Add an `analyst-assistant` project to the platform's `projects.yaml` and redeploy it.
2. In `.env`, set `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` to that project's keys, and `OBS_NETWORK` to the
   platform's Docker network (`docker network ls`).
3. Start with both compose files:

```powershell
docker compose -f docker-compose.yml -f compose.observability.yml up -d
```

Each question becomes one `analyst-assistant` trace, with every LLM call and `search_filings` call inside it, tagged
with the analyst id. With `LANGFUSE_PUBLIC_KEY` empty, the agent runs untraced.

## Tests

```powershell
cd app
pip install -e ".[dev]"
pytest              # the OpenSearch tests run when OPENSEARCH_URL / OPENSEARCH_PASSWORD reach a live node
```

The tests use a stand-in for OpenAI and a scripted model, so they need no API key. OpenSearch must be able to call the
stand-in on your machine; set `TEST_HOST` if `host.docker.internal` is not its name inside the container. The tests
briefly change two OpenSearch settings to allow that call, and put them back.
