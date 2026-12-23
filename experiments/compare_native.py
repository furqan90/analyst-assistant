"""Compare two ways of putting one 10-K into OpenSearch, side by side with the real index untouched.

B (native): the filing's raw HTML goes in as one JSON document. OpenSearch strips the tags (html_strip) and
            blank lines (gsub), and a `semantic` field chunks and embeds it.
C (custom): our code cleans the HTML, splits it into Items, chunks and embeds, as `analyst.ingest` does.

Both use the same embedding model, the same 4,000-character chunks with 10% overlap, and the same questions.
Run from the repo root (uses the image that `docker compose build` made):

    docker compose run --rm -v "${PWD}/experiments:/experiments" ingest python /experiments/compare_native.py
    ... compare_native.py --cleanup      # delete the two cmp-* indexes, the pipeline, the model and its connector

Writes experiments/out/results.json and touches only things named cmp-*.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

from analyst.config import settings
from analyst.edgar import EdgarClient
from analyst.embeddings import get_embedder
from analyst.ingest import filing_docs, filing_sections
from analyst.store import SearchFilters, client, hybrid_query, index_body, pipeline_body

NATIVE, CUSTOM, PIPE, HYBRID, MODEL = "cmp-native", "cmp-custom", "cmp-html-strip", "cmp-hybrid", "cmp-openai-embedding"
OUT = Path(__file__).parent / "out"
TOP = 5
VEC = "text_semantic_info.chunks"
QUESTIONS = [
    "What was total revenue for the fiscal year and how much did it grow?",
    "How much did Azure and other cloud services revenue grow, and what drove it?",
    "What was Intelligent Cloud operating income and how did it change?",
    "Which nation-state cyberattack does the company disclose in its risk factors?",
    "What risks does the company describe from its use of artificial intelligence?",
    "Who oversees cybersecurity risk and what is their role?",
    "How is the company exposed to foreign currency movements?",
    "How many people does the company employ?",
    "How much did the company spend on share repurchases and dividends?",
    "What does the company say about the IRS transfer pricing dispute?",
]


def req(c, method, path, body=None, **params):
    return c.transport.perform_request(method, path, body=body, params=params or None)


def find_model(c) -> str | None:
    try:
        hits = req(c, "POST", "/_plugins/_ml/models/_search",
                   {"size": 1, "query": {"term": {"name.keyword": MODEL}}})["hits"]["hits"]
    except Exception:  # no model has ever been registered
        return None
    return hits[0]["_id"] if hits else None


def register_model(c, dims: int) -> str:
    s = settings()
    connector = req(c, "POST", "/_plugins/_ml/connectors/_create", {
        "name": MODEL, "description": "OpenAI embeddings for the B/C comparison", "version": 1, "protocol": "http",
        "parameters": {"model": s.embedding_model},
        "credential": {"openAI_key": s.openai_api_key},
        "actions": [{
            "action_type": "predict", "method": "POST",
            "url": os.environ.get("CMP_EMBEDDINGS_URL", "https://api.openai.com/v1/embeddings"),
            "headers": {"Authorization": "Bearer ${credential.openAI_key}"},
            "request_body": '{ "input": ${parameters.input}, "model": "${parameters.model}" }',
            "pre_process_function": "connector.pre_process.openai.embedding",
            "post_process_function": "connector.post_process.openai.embedding"}]})["connector_id"]
    resp = req(c, "POST", "/_plugins/_ml/models/_register", {
        "name": MODEL, "function_name": "remote", "description": "B/C comparison", "connector_id": connector,
        "model_config": {"model_type": "TEXT_EMBEDDING", "embedding_dimension": dims,
                         "framework_type": "SENTENCE_TRANSFORMERS",
                         "additional_config": {"space_type": "cosinesimil"}}}, deploy="true")
    for _ in range(30):
        model = resp.get("model_id") or req(c, "GET", f"/_plugins/_ml/tasks/{resp['task_id']}").get("model_id")
        if model and req(c, "GET", f"/_plugins/_ml/models/{model}").get("model_state") == "DEPLOYED":
            return model
        time.sleep(1)
    raise RuntimeError("the embedding model did not deploy")


def cleanup(c) -> None:
    for index in (NATIVE, CUSTOM):
        c.indices.delete(index=index, ignore=[404])
    model = find_model(c)
    while model:
        connector = req(c, "GET", f"/_plugins/_ml/models/{model}").get("connector_id")
        req(c, "POST", f"/_plugins/_ml/models/{model}/_undeploy")
        req(c, "DELETE", f"/_plugins/_ml/models/{model}")
        if connector:
            req(c, "DELETE", f"/_plugins/_ml/connectors/{connector}")
        time.sleep(1)
        model = find_model(c)
    for path in (f"/_ingest/pipeline/{PIPE}", f"/_search/pipeline/{HYBRID}"):
        c.transport.perform_request("DELETE", path, params={"ignore": 404})


def load_native(c, filing, html: str, model: str) -> None:
    req(c, "PUT", f"/_ingest/pipeline/{PIPE}", {"processors": [
        {"html_strip": {"field": "text"}},
        # html_strip leaves a blank line per tag; a chunk that is only blank lines gets no vector and fails the load
        {"gsub": {"field": "text", "pattern": "\\s*\\n\\s*", "replacement": "\n"}}]})
    keyword = {"type": "keyword"}
    c.indices.create(index=NATIVE, body={
        "settings": {"index": {"knn": True, "number_of_shards": 1, "number_of_replicas": 0, "default_pipeline": PIPE}},
        "mappings": {"properties": {
            "ticker": keyword, "form": keyword, "accession": keyword, "filing_date": {"type": "date"},
            "text": {"type": "semantic", "model_id": model, "chunking": [{
                "algorithm": "fixed_char_length",
                "parameters": {"char_limit": 4000, "overlap_rate": 0.1, "max_chunk_limit": -1}}]}}}})
    c.index(index=NATIVE, id=filing.accession, refresh=True, request_timeout=600, body={
        "ticker": filing.ticker, "form": filing.form, "accession": filing.accession,
        "filing_date": filing.filing_date, "text": html})


def load_custom(c, embedder, edgar, filing, html: str) -> list[dict]:
    items = {i.strip().upper() for i in settings().tenk_items.split(",")}
    docs = filing_docs(filing, None, items, filing_sections(edgar, filing, html))
    for doc, vec in zip(docs, embedder.embed([d["text"] for d in docs])):
        doc["embedding"] = vec
    c.indices.create(index=CUSTOM, body=index_body(embedder.dims))
    c.bulk(body=[x for d in docs for x in ({"index": {"_index": CUSTOM, "_id": d["chunk_id"]}}, d)],
           refresh=True, request_timeout=120)
    return docs


def search_native(c, question: str, model: str) -> list[dict]:
    hits = c.search(index=NATIVE, body={
        "size": 1, "_source": ["accession"],
        "query": {"nested": {
            "path": VEC, "score_mode": "max",
            "inner_hits": {"size": TOP, "_source": [f"{VEC}.text"]},
            "query": {"neural": {f"{VEC}.embedding": {"query_text": question, "model_id": model, "k": 50,
                                                      "expand_nested_docs": True}}}}}})["hits"]["hits"]
    if not hits:
        return []
    return [{"chunk": i["_nested"]["_nested"]["offset"] if "_nested" in i["_nested"] else i["_nested"]["offset"],
             "score": i["_score"], "text": i["_source"].get("text")}
            for i in hits[0]["inner_hits"][VEC]["hits"]["hits"]]


def search_custom(c, embedder, question: str, vector_only: bool = False) -> list[dict]:
    vector = embedder.embed([question])[0]
    body = hybrid_query(question, vector, SearchFilters(), TOP)
    params = {"search_pipeline": HYBRID}
    if vector_only:
        body["query"], params = body["query"]["hybrid"]["queries"][1], {}
    hits = c.search(index=CUSTOM, body=body, params=params)["hits"]["hits"]
    return [{"chunk": h["_id"], "item": h["_source"]["item"], "score": h["_score"], "text": h["_source"]["text"]}
            for h in hits]


def answer(llm, question: str, passages: list[dict]) -> str:
    if llm is None:
        return ""
    context = "\n\n---\n\n".join(f"[{n}] {p['text']}" for n, p in enumerate(passages, 1))
    return llm.invoke("Answer the question from these 10-K passages only, in at most 3 sentences, citing passage "
                      "numbers like [2]. If they don't contain the answer, say exactly 'Not in the passages.'\n\n"
                      f"Question: {question}\n\nPassages:\n{context}").content


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ticker", default="MSFT")
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()
    s, c = settings(), client()
    cleanup(c)
    if args.cleanup:
        print("Removed everything named cmp-*")
        return
    edgar, embedder = EdgarClient(s.sec_user_agent, s.cache_dir), get_embedder()
    cik = edgar.ticker_map()[args.ticker][0]
    filing = next(f for f in edgar.filings(cik, args.ticker, {"10-K"}))
    html = edgar.document(filing)

    t = time.time()
    docs = load_custom(c, embedder, edgar, filing, html)
    custom_s = time.time() - t
    model = register_model(c, embedder.dims)
    t = time.time()
    load_native(c, filing, html, model)
    native_s = time.time() - t
    req(c, "PUT", f"/_search/pipeline/{HYBRID}", pipeline_body(s.hybrid_weights))

    source = c.get(index=NATIVE, id=filing.accession)["_source"]
    chunks = [x["text"] for x in source["text_semantic_info"]["chunks"]]
    xbrl = [i for i, x in enumerate(chunks) if len(re.findall(r"us-gaap:|xbrli|http://fasb\.org|\d{10}", x)) >= 5]
    result = {
        "filing": {"company": filing.company, "form": filing.form, "filed": filing.filing_date, "url": filing.url,
                   "html_chars": len(html)},
        "native": {"documents": 1, "chunks": len(chunks), "text_chars": len(source["text"]), "seconds": round(native_s, 1),
                   "chunks_mostly_hidden_xbrl": len(xbrl), "first_chunk": chunks[0][:600]},
        "custom": {"documents": len(docs), "chunks": len(docs), "text_chars": sum(len(d["text"]) for d in docs),
                   "seconds": round(custom_s, 1), "items": sorted({d["item"] for d in docs})},
        "questions": [],
    }
    llm = None
    if s.embedding_provider != "hash":
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model=s.openai_model, api_key=s.openai_api_key)
    for q in QUESTIONS:
        row = {"question": q}
        for name, hits in (("native", search_native(c, q, model)), ("custom", search_custom(c, embedder, q)),
                           ("custom_vector_only", search_custom(c, embedder, q, vector_only=True))):
            row[name] = {"answer": answer(llm, q, hits), "passages": hits}
        result["questions"].append(row)
        print("done:", q, flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("filing", "native", "custom")}, indent=1, ensure_ascii=False))
    print("Wrote", OUT / "results.json")


if __name__ == "__main__":
    main()
