"""Option D: our code splits a 10-K into Items; OpenSearch does the rest.

One document per Item goes in, with its filing details. OpenSearch fingerprints it (ingest pipeline), then chunks and
embeds it (`semantic` field). The same 10 questions as compare_native.py are asked by meaning only, and by keyword
and meaning combined. Needs compare_native.py to have run first: it reuses that run's embedding model.

    docker compose run --rm -v "${PWD}/experiments:/experiments" ingest python /experiments/mixed_native.py
    ... mixed_native.py --cleanup     # delete cmp-mixed and its pipeline

Writes experiments/out/mixed.json and touches only cmp-mixed.
"""
from __future__ import annotations

import argparse
import json
import time

from compare_native import HYBRID, OUT, QUESTIONS, TOP, VEC, answer, find_model, req

from analyst.config import settings
from analyst.edgar import EdgarClient
from analyst.ingest import filing_sections
from analyst.store import client

INDEX, PIPE = "cmp-mixed", "cmp-fingerprint"
META = ["ticker", "company", "form", "accession", "filing_date", "item", "item_title", "url", "item_fingerprint"]


def cleanup(c) -> None:
    c.indices.delete(index=INDEX, ignore=[404])
    c.transport.perform_request("DELETE", f"/_ingest/pipeline/{PIPE}", params={"ignore": 404})


def load(c, filing, sections, model: str) -> None:
    req(c, "PUT", f"/_ingest/pipeline/{PIPE}", {"processors": [
        {"fingerprint": {"fields": ["text"], "target_field": "item_fingerprint", "hash_method": "SHA-256@2.16.0"}}]})
    keyword = {"type": "keyword"}
    c.indices.create(index=INDEX, body={
        "settings": {"index": {"knn": True, "number_of_shards": 1, "number_of_replicas": 0, "default_pipeline": PIPE}},
        "mappings": {"properties": {
            **{f: keyword for f in META}, "filing_date": {"type": "date"}, "item_title": {"type": "text"},
            "text": {"type": "semantic", "model_id": model, "chunking": [{
                "algorithm": "fixed_char_length",
                "parameters": {"char_limit": 4000, "overlap_rate": 0.1, "max_chunk_limit": -1}}]}}}})
    for s in sections:
        c.index(index=INDEX, id=f"{filing.accession}:{s.item}", request_timeout=600, body={
            "ticker": filing.ticker, "company": filing.company, "form": filing.form, "accession": filing.accession,
            "filing_date": filing.filing_date, "item": s.item, "item_title": s.title, "url": s.url or filing.url,
            "text": s.text})
    c.indices.refresh(index=INDEX)


def nested(name: str, query: dict) -> dict:
    return {"nested": {"path": VEC, "score_mode": "max", "query": query,
                       "inner_hits": {"name": name, "size": 20, "_source": [f"{VEC}.text"]}}}


def chunk_hits(resp: dict, name: str) -> dict[tuple[str, int], dict]:
    """(document, chunk number) -> chunk, from every Item's inner hits."""
    out = {}
    for doc in resp["hits"]["hits"]:
        for h in doc.get("inner_hits", {}).get(name, {}).get("hits", {}).get("hits", []):
            n = h["_nested"].get("_nested", h["_nested"])["offset"]
            out[doc["_id"], n] = {"chunk": f"{doc['_id']}:{n}", "score": h["_score"], "text": h["_source"]["text"],
                                  **{k: doc["_source"].get(k) for k in META}}
    return out


def search(c, question: str, model: str, combined: bool) -> list[dict]:
    meaning = nested("meaning", {"neural": {f"{VEC}.embedding": {
        "query_text": question, "model_id": model, "k": 50, "expand_nested_docs": True}}})
    body = {"size": 20, "_source": META}
    if not combined:
        hits = chunk_hits(c.search(index=INDEX, body={**body, "query": meaning}), "meaning")
        return sorted(hits.values(), key=lambda h: -h["score"])[:TOP]
    # OpenSearch ranks the Items by combined score but not the chunks inside them, so the last step is ours:
    # the same min-max scaling and weights as the filings-hybrid pipeline, applied to chunks.
    resp = c.search(index=INDEX, params={"search_pipeline": HYBRID}, body={**body, "query": {"hybrid": {"queries": [
        nested("keyword", {"match": {f"{VEC}.text": question}}), meaning]}}})
    merged: dict = {}
    for name, weight in zip(("keyword", "meaning"), settings().hybrid_weights):
        hits = chunk_hits(resp, name)
        scores = [h["score"] for h in hits.values()] or [0]
        low, span = min(scores), (max(scores) - min(scores)) or 1
        for key, h in hits.items():
            merged.setdefault(key, {**h, "score": 0.0})["score"] += weight * (h["score"] - low) / span
    return sorted(merged.values(), key=lambda h: -h["score"])[:TOP]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ticker", default="MSFT")
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()
    s, c = settings(), client()
    cleanup(c)
    if args.cleanup:
        print("Removed cmp-mixed and its pipeline")
        return
    model = find_model(c)
    if not model:
        raise SystemExit("Run compare_native.py first: its embedding model is missing")
    edgar = EdgarClient(s.sec_user_agent, s.cache_dir)
    filing = next(f for f in edgar.filings(edgar.ticker_map()[args.ticker][0], args.ticker, {"10-K"}))
    wanted = {i.strip().upper() for i in s.tenk_items.split(",")}
    sections = [x for x in filing_sections(edgar, filing, edgar.document(filing)) if x.item in wanted]
    start = time.time()
    load(c, filing, sections, model)
    seconds = round(time.time() - start, 1)

    docs = [d["_source"] for d in c.search(index=INDEX, body={"size": 50})["hits"]["hits"]]
    items = {d["item"]: {"chunks": len(d["text_semantic_info"]["chunks"]), "chars": len(d["text"]),
                         "fingerprint": d.get("item_fingerprint"),
                         "chunks_found_word_for_word": sum(x["text"] in d["text"] for x in d["text_semantic_info"]["chunks"])}
             for d in docs}
    result = {"filing": {"company": filing.company, "filed": filing.filing_date, "url": filing.url},
              "documents": len(docs), "chunks": sum(i["chunks"] for i in items.values()), "seconds": seconds,
              "items": items, "questions": []}
    llm = None
    if s.embedding_provider != "hash":
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model=s.openai_model, api_key=s.openai_api_key)
    for q in QUESTIONS:
        row = {"question": q}
        for name, combined in (("meaning", False), ("combined", True)):
            hits = search(c, q, model, combined)
            row[name] = {"answer": answer(llm, q, hits), "passages": hits}
        result["questions"].append(row)
        print("done:", q, flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / "mixed.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "questions"}, indent=1, ensure_ascii=False))
    for row in result["questions"]:
        print("\nQ:", row["question"])
        for name in ("meaning", "combined"):
            print(f"  {name}:", row[name]["answer"])
            print("   ", [(p["chunk"].split(":", 1)[-1], round(p["score"], 3)) for p in row[name]["passages"]])


if __name__ == "__main__":
    main()
