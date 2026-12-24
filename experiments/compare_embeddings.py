"""Compare OpenAI and Hugging Face embeddings on one 10-K, using the assistant's own D2 loading and search code.

Two models x two chunk sizes, so the effect of the model isn't confused with the effect of the chunk size:
  OpenAI text-embedding-3-small            called by OpenSearch over the internet
  multi-qa-mpnet-base-dot-v1 (HF)          run by OpenSearch itself; reads at most 512 tokens, so it cuts long chunks

    docker compose run --rm -v "${PWD}/experiments:/experiments" ingest python /experiments/compare_embeddings.py
    ... compare_embeddings.py --cleanup    # delete everything named cmp-emb-* and the Hugging Face model

Writes experiments/out/embeddings.json. Touches only cmp-emb-* and the two models. Running the Hugging Face model needs
the cluster setting plugins.ml_commons.only_run_on_ml_node=false, which this script sets and --cleanup resets.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import time
from pathlib import Path

from analyst import chunking, ingest
from analyst.config import settings
from analyst.edgar import EdgarClient
from analyst.model import _call, ensure_model, find_model, remove_model
from analyst.store import SearchFilters, client, ensure_index, hybrid_query, hybrid_search, index_filing

OUT = Path(__file__).parent / "out"
HF = "huggingface/sentence-transformers/multi-qa-mpnet-base-dot-v1"
SETTING = "plugins.ml_commons.only_run_on_ml_node"
SIZES = {"4000": (4000, 400), "1000": (1000, 100)}  # characters per chunk, overlap
BUDGET = 20_000  # characters of passages given to the chat model: five 4,000-character chunks, or twenty small ones
WAYS = ("meaning", "blend", "rrf")
# Question, and a rough check for the passage that answers it
QUESTIONS = [
    ("What was total revenue for the fiscal year and how much did it grow?", r"331[.,]8"),
    ("How much did Azure and other cloud services revenue grow, and what drove it?",
     r"Azure and other cloud services revenue (?:growth|grew|increased)[^.]{0,60}41\s*%|41\s*%[^.]{0,80}Azure"),
    ("What was Intelligent Cloud operating income and how did it change?", r"56[.,]9[67]"),
    ("Which nation-state cyberattack does the company disclose in its risk factors?", r"password.?spray"),
    ("What risks does the company describe from its use of artificial intelligence?", r"(?:flawed|biased)"),
    ("Who oversees cybersecurity risk and what is their role?", r"Board of Directors oversees|oversees cybersecurity"),
    ("How is the company exposed to foreign currency movements?", r"Japanese yen"),
    ("How many people does the company employ?", r"223,000"),
    ("How much did the company spend on share repurchases and dividends?",
     r"16\.7 billion|27\.0 billion|\b16,[67]\d\d\b|\b27,0\d\d\b|\b26,9\d\d\b"),
    ("What does the company say about the IRS transfer pricing dispute?", r"28\.9 billion"),
]


def use(name: str) -> None:
    """Point the assistant's settings at this arm's own index, alias and pipelines."""
    s = settings()
    s.filings_index, s.filings_alias = f"cmp-emb-{name}", f"cmp-emb-{name}-live"
    s.ingest_pipeline, s.search_pipeline = "cmp-emb-fingerprint", "cmp-emb"


def cleanup(c, models: bool) -> None:
    for model in ("openai", "hf"):
        for size in SIZES:
            c.indices.delete(index=f"cmp-emb-{model}-{size}", ignore=[404])
    if not models:
        return
    for path in ("/_ingest/pipeline/cmp-emb-fingerprint", "/_search/pipeline/cmp-emb-blend", "/_search/pipeline/cmp-emb-rrf"):
        c.transport.perform_request("DELETE", path, params={"ignore": 404})
    remove_model(c, HF)
    c.cluster.put_settings(body={"persistent": {SETTING: None}})


def ensure_hf_model(c) -> str:
    """OpenSearch downloads the model once (about 400 MB) and runs it inside its own process."""
    c.cluster.put_settings(body={"persistent": {SETTING: False}})
    found = find_model(c, HF)
    if found and found.get("model_state") == "DEPLOYED":
        return found["model_id"]
    if found:
        task = _call(c, "POST", f"/models/{found['model_id']}/_deploy")["task_id"]
    else:
        task = _call(c, "POST", "/models/_register",
                     {"name": HF, "version": "1.0.2", "model_format": "TORCH_SCRIPT"}, deploy="true")["task_id"]
    for _ in range(450):
        status = _call(c, "GET", f"/tasks/{task}")
        if status["state"] in ("FAILED", "COMPLETED_WITH_ERROR"):
            raise RuntimeError(f"Hugging Face model: {status.get('error')}")
        model_id = status.get("model_id")
        if model_id and _call(c, "GET", f"/models/{model_id}").get("model_state") == "DEPLOYED":
            return model_id
        time.sleep(2)
    raise RuntimeError("the Hugging Face model did not deploy in 15 minutes")


def search(c, question: str, way: str, k: int) -> list[dict]:
    if way != "meaning":
        return hybrid_search(c, question, SearchFilters(), k, ranking=way)
    body = hybrid_query(question, SearchFilters(), k)
    hybrid = body["query"]["hybrid"]
    neural = hybrid["queries"][1]
    neural["neural"]["text"]["filter"] = hybrid["filter"]
    body["query"] = neural
    return [{**h["_source"], "score": h["_score"]}
            for h in c.search(index=settings().filings_alias, body=body)["hits"]["hits"]]


def within_budget(hits: list[dict]) -> list[dict]:
    out, used = [], 0
    for hit in hits:
        used += len(hit["text"])
        if out and used > BUDGET + 500:  # chunks can run slightly over their size
            break
        out.append(hit)
    return out


def answer(llm, question: str, passages: list[dict]) -> str:
    if llm is None:
        return ""
    context = "\n\n---\n\n".join(f"[{n}] {p['text']}" for n, p in enumerate(passages, 1))
    return llm.invoke("Answer the question from these 10-K passages only, in at most 3 sentences, citing passage "
                      "numbers like [2]. If they answer only part of it, give that part and say what is missing. "
                      "If they contain none of it, say exactly 'Not in the passages.'\n\n"
                      f"Question: {question}\n\nPassages:\n{context}").content


def summarize(rows: list[dict], way: str, answered: bool) -> dict:
    got = [q[way] for q in rows]
    return {
        "evidence_first": sum(g["rank"] == 1 for g in got),
        "evidence_in_top_5": sum(bool(g["rank"] and g["rank"] <= 5) for g in got),
        "evidence_in_same_amount_of_text": sum(g["in_context"] for g in got),
        "mean_reciprocal_rank": round(sum(1 / g["rank"] if g["rank"] else 0 for g in got) / len(got), 3),
        "answered": sum("not in the passages" not in g["answer"].lower() for g in got) if answered else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ticker", default="MSFT")
    parser.add_argument("--no-answers", action="store_true", help="skip the chat model")
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()
    s, c = settings(), client()
    cleanup(c, models=args.cleanup)
    if args.cleanup:
        print("Removed cmp-emb-* and the Hugging Face model")
        return
    edgar = EdgarClient(s.sec_user_agent, s.cache_dir)
    filing = next(f for f in edgar.filings(edgar.ticker_map()[args.ticker][0], args.ticker, {"10-K"}))
    html = edgar.document(filing)
    sections = ingest.filing_sections(edgar, filing, html)
    texts = {sec.item: sec.text for sec in sections}
    wanted = {i.strip().upper() for i in s.tenk_items.split(",")}
    t = time.time()
    # CMP_HF_MODEL_ID: use a model that is already registered (lets the script be tested without the download)
    models = {"openai": ensure_model(c), "hf": os.environ.get("CMP_HF_MODEL_ID") or ensure_hf_model(c)}
    print(f"models ready in {time.time() - t:.0f}s", flush=True)
    llm = None
    if not args.no_answers:
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model=s.openai_model, api_key=s.openai_api_key)

    result = {"filing": {"company": filing.company, "filed": filing.filing_date, "url": filing.url}, "arms": {}}
    for model, model_id in models.items():
        for size, (limit, overlap) in SIZES.items():
            arm = f"{model}-{size}"
            use(arm)
            ingest.chunk_spans = lambda text, a=limit, b=overlap: chunking.chunk_spans(text, a, b)
            docs = ingest.filing_docs(filing, html, wanted, sections)
            ensure_index(c, model_id)
            t = time.time()
            index_filing(c, docs)
            row = {"chunks": len(docs), "load_seconds": round(time.time() - t, 1), "summary": {}, "questions": []}
            stored = [h["_source"] for h in c.search(index=s.filings_index, body={
                "size": 1000, "_source": {"excludes": ["text_semantic_info"]}})["hits"]["hits"]]
            row["positions_match_text"] = sum(texts[d["item"]][d["char_start"]:d["char_end"]] == d["text"] for d in stored)
            row["fingerprinted"] = sum(bool(d.get("fingerprint")) for d in stored)
            search(c, "warm up", "meaning", 1)
            times = []
            for question, evidence in QUESTIONS:
                entry = {"question": question}
                for way in WAYS:
                    t = time.time()
                    hits = search(c, question, way, 25)
                    if way == "meaning":
                        times.append(time.time() - t)
                    rank = next((n for n, h in enumerate(hits, 1) if re.search(evidence, h["text"], re.I)), None)
                    given = within_budget(hits)
                    entry[way] = {"rank": rank, "in_context": bool(rank and rank <= len(given)), "passages": len(given),
                                  "top": [h["chunk_id"].split(":", 1)[1] for h in hits[:5]],
                                  "answer": answer(llm, question, given)}
                row["questions"].append(entry)
            row["summary"] = {way: summarize(row["questions"], way, llm is not None) for way in WAYS}
            row["median_search_ms"] = round(statistics.median(times) * 1000)
            result["arms"][arm] = row
            OUT.mkdir(exist_ok=True)
            (OUT / "embeddings.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
            print(arm, json.dumps({k: v for k, v in row.items() if k != "questions"}), flush=True)
    for n, (question, _) in enumerate(QUESTIONS):
        print("\nQ:", question)
        for arm, row in result["arms"].items():
            q = row["questions"][n]
            print(f"  {arm:12}", {w: q[w]["rank"] for w in WAYS}, "|", q["blend"]["answer"].replace("\n", " "))


if __name__ == "__main__":
    main()
