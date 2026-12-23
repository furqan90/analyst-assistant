"""Option D2: our code splits a 10-K into Items and chunks; OpenSearch fingerprints, embeds, searches and ranks.

Every chunk is its own document, so OpenSearch's combined ranking works on chunks. Compares meaning-only search, score
blending (today's 0.3 keyword / 0.7 meaning) and reciprocal rank fusion (RRF) on the questions of compare_native.py.
Needs compare_native.py to have run first: it reuses that run's embedding model, search pipeline and cmp-custom index.

    docker compose run --rm -v "${PWD}/experiments:/experiments" ingest python /experiments/chunk_native.py
    ... chunk_native.py --cleanup     # delete cmp-chunks and its pipelines

Writes experiments/out/chunks.json and touches only cmp-chunks, cmp-chunk-fingerprint and cmp-rrf.
"""
from __future__ import annotations

import argparse
import json
import re
import time

from compare_native import CUSTOM, HYBRID, OUT, QUESTIONS, TOP, answer, find_model, req

from analyst.config import settings
from analyst.edgar import EdgarClient
from analyst.embeddings import get_embedder
from analyst.ingest import filing_docs, filing_sections
from analyst.store import SearchFilters, client, hybrid_query, index_body

INDEX, PIPE, RRF = "cmp-chunks", "cmp-chunk-fingerprint", "cmp-rrf"
DEPTH = 20
# What the chunk holding the answer should contain: a rough check, from the answers of the earlier runs
EVIDENCE = [r"331[.,]8", r"Azure and other cloud services revenue (?:growth|grew|increased)[^.]{0,60}41\s*%|41\s*%[^.]{0,80}Azure",
            r"56[.,]9[67]", r"password.?spray", r"(?:flawed|biased)", r"Board of Directors oversees|oversees cybersecurity",
            r"Japanese yen", r"223,000", r"16\.7 billion|27\.0 billion|\b16,[67]\d\d\b|\b27,0\d\d\b|\b26,9\d\d\b", r"28\.9 billion"]


def cleanup(c) -> None:
    c.indices.delete(index=INDEX, ignore=[404])
    for path in (f"/_ingest/pipeline/{PIPE}", f"/_search/pipeline/{RRF}"):
        c.transport.perform_request("DELETE", path, params={"ignore": 404})


def load(c, docs: list[dict], model: str) -> None:
    req(c, "PUT", f"/_ingest/pipeline/{PIPE}", {"processors": [
        {"fingerprint": {"fields": ["text"], "target_field": "fingerprint", "hash_method": "SHA-256@2.16.0"}}]})
    req(c, "PUT", f"/_search/pipeline/{RRF}", {"phase_results_processors": [
        {"score-ranker-processor": {"combination": {"technique": "rrf"}}}]})
    body = index_body(1)  # the real index's fields, with the vector field replaced by a semantic field
    body["settings"]["index"]["default_pipeline"] = PIPE
    fields = body["mappings"]["properties"]
    del fields["embedding"]
    fields["fingerprint"] = {"type": "keyword"}
    fields["text"] = {"type": "semantic", "model_id": model, "analyzer": "english"}
    c.indices.create(index=INDEX, body=body)
    resp = c.bulk(body=[x for d in docs for x in ({"index": {"_index": INDEX, "_id": d["chunk_id"]}}, d)],
                  refresh=True, request_timeout=300)
    if resp["errors"]:
        raise RuntimeError(next(i["index"]["error"] for i in resp["items"] if i["index"].get("error")))


def search(c, question: str, way: str, items: list[str] | None = None) -> list[dict]:
    filters = {"bool": {"filter": SearchFilters(items=items or []).clauses()}}
    meaning = {"neural": {"text": {"query_text": question, "k": 50}}}
    body = {"size": DEPTH, "_source": {"excludes": ["text_semantic_info"]}}
    params = {}
    if way == "meaning":
        body["query"] = {"bool": {"must": meaning, **filters["bool"]}}
    else:
        keyword = {"multi_match": {"query": question, "fields": ["text", "item_title^2", "company"]}}
        body["query"] = {"hybrid": {"queries": [keyword, meaning], "filter": filters}}
        params = {"search_pipeline": RRF if way == "rrf" else HYBRID}
    hits = c.search(index=INDEX, body=body, params=params)["hits"]["hits"]
    return [{"chunk": h["_id"], "score": h["_score"], **h["_source"]} for h in hits]


def search_today(c, embedder, question: str) -> list[dict]:
    """The assistant's current search (option C), for reference."""
    hits = c.search(index=CUSTOM, params={"search_pipeline": HYBRID},
                    body=hybrid_query(question, embedder.embed([question])[0], SearchFilters(), DEPTH))["hits"]["hits"]
    return [{"chunk": h["_id"], "score": h["_score"], **h["_source"]} for h in hits]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ticker", default="MSFT")
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()
    s, c = settings(), client()
    cleanup(c)
    if args.cleanup:
        print("Removed cmp-chunks and its pipelines")
        return
    model, embedder = find_model(c), get_embedder()
    if not model:
        raise SystemExit("Run compare_native.py first: its embedding model is missing")
    edgar = EdgarClient(s.sec_user_agent, s.cache_dir)
    filing = next(f for f in edgar.filings(edgar.ticker_map()[args.ticker][0], args.ticker, {"10-K"}))
    wanted = {i.strip().upper() for i in s.tenk_items.split(",")}
    docs = filing_docs(filing, None, wanted, filing_sections(edgar, filing, edgar.document(filing)))
    start = time.time()
    load(c, docs, model)
    seconds = round(time.time() - start, 1)
    stored = [h["_source"] for h in c.search(index=INDEX, body={
        "size": 1000, "_source": ["text", "fingerprint"]})["hits"]["hits"]]
    sent = {d["text"] for d in docs}
    llm = None
    if s.embedding_provider != "hash":
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model=s.openai_model, api_key=s.openai_api_key)

    rows, ways = [], ("today", "meaning", "blend", "rrf")
    summary = {w: {"evidence_first": 0, "evidence_in_top_5": 0, "mean_reciprocal_rank": 0.0, "answered": 0} for w in ways}
    for q, evidence in zip(QUESTIONS, EVIDENCE):
        row = {"question": q}
        for way in ways:
            hits = search_today(c, embedder, q) if way == "today" else search(c, q, way)
            rank = next((n for n, h in enumerate(hits, 1) if re.search(evidence, h["text"], re.I)), None)
            match = re.search(evidence, hits[rank - 1]["text"], re.I) if rank else None
            context = hits[rank - 1]["text"][max(0, match.start() - 80):match.end() + 80] if match else None
            reply = answer(llm, q, hits[:TOP])
            row[way] = {"evidence_rank": rank, "evidence": context, "answer": reply, "passages": hits[:TOP]}
            summary[way]["evidence_first"] += rank == 1
            summary[way]["evidence_in_top_5"] += bool(rank and rank <= TOP)
            summary[way]["mean_reciprocal_rank"] = round(summary[way]["mean_reciprocal_rank"]
                                                         + (1 / rank if rank else 0) / len(QUESTIONS), 3)
            summary[way]["answered"] += "not in the passages" not in reply.lower()
        rows.append(row)
        print("done:", q, flush=True)
    filtered = {way: sorted({h["item"] for h in search(c, QUESTIONS[4], way, items=["1C"])})
                for way in ("meaning", "blend", "rrf")}
    result = {"filing": {"company": filing.company, "filed": filing.filing_date, "url": filing.url},
              "chunks": len(stored), "seconds": seconds,
              "chunks_stored_word_for_word": sum(d["text"] in sent for d in stored),
              "chunks_with_fingerprint": sum(bool(d.get("fingerprint")) for d in stored),
              "items_returned_when_filtering_to_1C": filtered, "summary": summary, "questions": rows}
    OUT.mkdir(exist_ok=True)
    (OUT / "chunks.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "questions"}, indent=1, ensure_ascii=False))
    for row in rows:
        print("\nQ:", row["question"])
        for way in ways:
            print(f"  {way}: evidence rank {row[way]['evidence_rank']}",
                  [(p["chunk"].split(":", 1)[-1], round(p["score"], 4)) for p in row[way]["passages"]])
            print("      evidence:", repr(row[way]["evidence"]))
            print("      answer:", row[way]["answer"])


if __name__ == "__main__":
    main()
