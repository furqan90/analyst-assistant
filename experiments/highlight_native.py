"""Try OpenSearch's highlighters on the native index made by compare_native.py (cmp-native).

keyword:  the built-in highlighter, marking the question's words inside each chunk.
semantic: a small model, run inside OpenSearch, marking the sentences that answer the question.

    docker compose run --rm -v "${PWD}/experiments:/experiments" ingest python /experiments/highlight_native.py
    ... highlight_native.py --cleanup     # remove the highlighting model and put the cluster setting back

Reads cmp-native only. Writes experiments/out/highlights.json.
"""
from __future__ import annotations

import argparse
import json
import re
import time

from compare_native import NATIVE, OUT, QUESTIONS, TOP, VEC, find_model, req

from analyst.store import client

HIGHLIGHTER = "amazon/sentence-highlighting/opensearch-semantic-highlighter-v1"
SETTING = "plugins.ml_commons.only_run_on_ml_node"
# What a highlight has to contain to show the evidence, taken from the answers of the first comparison
EVIDENCE = [r"331[.,]8", r"41\s*%", r"56[.,]9", r"password.?spray", r"biased|harmful|misuse", r"Board of Directors|CISO",
            r"foreign (?:currency|exchange)", r"223,000", r"16[.,]7|27[.,]0|dividends", r"28\.9 billion"]


def models(c) -> list[str]:
    try:
        hits = req(c, "POST", "/_plugins/_ml/models/_search",
                   {"size": 100, "_source": ["name"], "query": {"match_all": {}}})["hits"]["hits"]
    except Exception:
        return []
    return [h["_id"] for h in hits if h["_source"].get("name") == HIGHLIGHTER and not re.search(r"_\d+$", h["_id"])]


def deploy_highlighter(c) -> str:
    # The model runs inside OpenSearch, and this single node is not a dedicated machine learning node
    req(c, "PUT", "/_cluster/settings", {"persistent": {SETTING: False}})
    found = models(c)
    if found:
        model = found[0]
        if req(c, "GET", f"/_plugins/_ml/models/{model}").get("model_state") == "DEPLOYED":
            return model
        task = req(c, "POST", f"/_plugins/_ml/models/{model}/_deploy")["task_id"]
    else:
        task = req(c, "POST", "/_plugins/_ml/models/_register", {
            "name": HIGHLIGHTER, "version": "1.0.0", "model_format": "TORCH_SCRIPT",
            "function_name": "QUESTION_ANSWERING"}, deploy="true")["task_id"]
    for _ in range(300):  # the first run downloads the model
        status = req(c, "GET", f"/_plugins/_ml/tasks/{task}")
        if status["state"] in ("FAILED", "COMPLETED_WITH_ERROR"):
            raise RuntimeError(f"highlighting model: {status.get('error')}")
        model = status.get("model_id")
        if model and req(c, "GET", f"/_plugins/_ml/models/{model}").get("model_state") == "DEPLOYED":
            return model
        time.sleep(2)
    raise RuntimeError("the highlighting model did not deploy in 10 minutes")


def cleanup(c) -> None:
    for model in models(c):
        req(c, "POST", f"/_plugins/_ml/models/{model}/_undeploy")
        time.sleep(1)
        req(c, "DELETE", f"/_plugins/_ml/models/{model}")
    req(c, "PUT", "/_cluster/settings", {"persistent": {SETTING: None}})


def search(c, question: str, embed_model: str, highlight: dict | None) -> tuple[list[dict], float]:
    inner = {"size": TOP, "_source": [f"{VEC}.text"]}
    if highlight:
        inner["highlight"] = highlight
    start = time.time()
    hits = c.search(index=NATIVE, request_timeout=300, body={
        "size": 1, "_source": ["accession"],
        "query": {"nested": {"path": VEC, "score_mode": "max", "inner_hits": inner, "query": {
            "neural": {f"{VEC}.embedding": {"query_text": question, "model_id": embed_model, "k": 50,
                                            "expand_nested_docs": True}}}}}})["hits"]["hits"]
    seconds = time.time() - start
    out = []
    for h in (hits[0]["inner_hits"][VEC]["hits"]["hits"] if hits else []):
        nested = h["_nested"].get("_nested", h["_nested"])
        out.append({"chunk": nested["offset"], "chunk_chars": len(h["_source"].get("text") or ""),
                    "highlights": h.get("highlight", {}).get(f"{VEC}.text", [])})
    return out, seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cleanup", action="store_true")
    parser.add_argument("--keyword-only", action="store_true")
    args = parser.parse_args()
    c = client()
    if args.cleanup:
        cleanup(c)
        print("Removed the highlighting model and reset", SETTING)
        return
    embed_model = find_model(c)
    if not embed_model:
        raise SystemExit("Run compare_native.py first: its embedding model is missing")
    semantic_model = None if args.keyword_only else deploy_highlighter(c)
    marked = re.compile(r"<em>(.*?)</em>", re.S)
    rows, summary = [], {}
    for question, evidence in zip(QUESTIONS, EVIDENCE):
        row = {"question": question}
        ways = {"none": None, "keyword": {"fields": {f"{VEC}.text": {
            "fragment_size": 300, "number_of_fragments": 2,
            "highlight_query": {"match": {f"{VEC}.text": question}}}}}}
        if semantic_model:
            ways["semantic"] = {"fields": {f"{VEC}.text": {"type": "semantic"}},
                                "options": {"model_id": semantic_model}}
        for name, highlight in ways.items():
            hits, seconds = search(c, question, embed_model, highlight)
            row[name] = {"seconds": round(seconds, 2), "passages": hits}
            if highlight:
                # keyword returns short fragments; semantic returns the chunk with whole sentences marked
                shown = [" ".join(h["highlights"] if name == "keyword" else marked.findall(" ".join(h["highlights"])))
                         for h in hits]
                row[name]["shown"] = shown
                row[name]["evidence_shown"] = [bool(re.search(evidence, s.replace("<em>", "").replace("</em>", ""), re.I))
                                               for s in shown]
                row[name]["chars_shown"] = sum(map(len, shown))
                stats = summary.setdefault(name, {"evidence_in_top_passage": 0, "evidence_in_top_5": 0, "chars": 0,
                                                  "passages": 0, "passages_without_highlight": 0, "seconds": 0.0})
                stats["evidence_in_top_passage"] += any(row[name]["evidence_shown"][:1])
                stats["evidence_in_top_5"] += any(row[name]["evidence_shown"])
                stats["chars"] += row[name]["chars_shown"]
                stats["passages"] += len(hits)
                stats["passages_without_highlight"] += sum(not s for s in shown)
                stats["seconds"] = round(stats["seconds"] + seconds, 2)
        rows.append(row)
        print("done:", question, {k: v["seconds"] for k, v in row.items() if isinstance(v, dict)}, flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / "highlights.json").write_text(json.dumps({"summary": summary, "questions": rows}, indent=1,
                                                    ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
