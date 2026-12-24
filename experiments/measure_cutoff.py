"""How much of each chunk does the Hugging Face model in OpenSearch really read? Run after compare_embeddings.py.

    docker compose run --rm -v "${PWD}/experiments:/experiments" ingest python /experiments/measure_cutoff.py

A model that cuts text gives the same vector whatever follows the cut. So for each chunk, this finds the shortest
beginning whose vector equals the vector of the whole chunk. Reads the cmp-emb-hf-* indexes; changes nothing.
"""
from __future__ import annotations

import json
import statistics

from compare_embeddings import HF, OUT, SIZES

from analyst.model import _call, find_model
from analyst.store import client

BATCH = 4  # small, because a 1 GB heap refused bigger batches


def embed(c, model_id: str, texts: list[str]) -> list[list[float]]:
    out = []
    for i in range(0, len(texts), BATCH):
        reply = c.transport.perform_request(
            "POST", f"/_plugins/_ml/_predict/text_embedding/{model_id}", params={"request_timeout": 300},
            body={"text_docs": texts[i:i + BATCH], "return_number": True, "target_response": ["sentence_embedding"]})
        out.extend(r["output"][0]["data"] for r in reply["inference_results"])
    return out


def same(a: list[float], b: list[float]) -> bool:
    """Equal but for the rounding that comes from running texts in different batches."""
    return max(abs(x - y) for x, y in zip(a, b)) < 1e-4


def main() -> None:
    c = client()
    found = find_model(c, HF)
    if not found:
        raise SystemExit("Run compare_embeddings.py first: its Hugging Face model is missing")
    model = _call(c, "GET", f"/models/{found['model_id']}")
    print("model:", json.dumps({k: model.get(k) for k in ("name", "model_version", "model_format", "algorithm",
                                                         "model_content_size_in_bytes", "model_config")}, indent=1))
    result = {}
    for size in SIZES:
        docs = [h["_source"] for h in c.search(index=f"cmp-emb-hf-{size}", body={
            "size": 1000, "_source": ["chunk_id", "text"]})["hits"]["hits"]]
        texts = [d["text"].rstrip() for d in docs]
        full = embed(c, found["model_id"], texts)
        low, high = [0] * len(texts), [len(t) for t in texts]  # low: vector differs, high: vector is the same
        while any(h - l > 1 for l, h in zip(low, high)):
            todo = [i for i in range(len(texts)) if high[i] - low[i] > 1]
            mid = {i: (low[i] + high[i]) // 2 for i in todo}
            for i, vector in zip(todo, embed(c, found["model_id"], [texts[i][:mid[i]] for i in todo])):
                if same(vector, full[i]):
                    high[i] = mid[i]
                else:
                    low[i] = mid[i]
        # a few characters can go missing at the end of an uncut chunk without changing its tokens
        cut = [(d["chunk_id"], h, len(t)) for d, t, h in zip(docs, texts, high) if len(t) - h > 5]
        row = {"chunks": len(texts), "cut": len(cut),
               "share_of_all_text_read": round(sum(high) / sum(map(len, texts)), 3)}
        if cut:
            read = [h for _, h, _ in cut]
            row |= {"characters_read_when_cut": {"min": min(read), "median": statistics.median(read), "max": max(read)}}
        result[size] = {**row, "cut_chunks": cut}
        print(size, json.dumps(row), flush=True)
        where = [x for x in cut if ":1:" in x[0]]
        print("  Item 1 chunks cut (id, characters read, length):", where[:20], flush=True)
        for d, h in zip(docs, high):
            at = d["text"].find("223,000")
            if at >= 0:
                print(f"  '223,000' is at character {at} of {d['chunk_id']}; the model read up to {h}", flush=True)
    (OUT / "cutoff.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
