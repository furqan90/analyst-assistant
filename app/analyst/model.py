"""The embedding model, registered inside OpenSearch: OpenSearch calls OpenAI itself, for filings and for questions."""
from __future__ import annotations

import time
from typing import Any

from opensearchpy import OpenSearch

from .config import settings

ML = "/_plugins/_ml"


def _call(c: OpenSearch, method: str, path: str, body: dict | None = None, **params) -> dict[str, Any]:
    return c.transport.perform_request(method, ML + path, body=body, params=params or None)


def model_name() -> str:
    s = settings()
    return f"filings-{s.embedding_model}-{s.embedding_dims}"


def find_model(c: OpenSearch, name: str) -> dict[str, Any] | None:
    """The registered model with this name (id included), or None."""
    if not c.indices.exists(index=".plugins-ml-model"):
        return None
    hits = _call(c, "POST", "/models/_search", {"size": 1, "query": {"bool": {
        "filter": [{"term": {"name.keyword": name}}], "must_not": [{"exists": {"field": "chunk_number"}}]}}})["hits"]["hits"]
    return {"model_id": hits[0]["_id"], **hits[0]["_source"]} if hits else None


def wait_deployed(c: OpenSearch, model_id: str, seconds: int = 60) -> str:
    for _ in range(seconds):
        if _call(c, "GET", f"/models/{model_id}").get("model_state") == "DEPLOYED":
            return model_id
        time.sleep(1)
    raise RuntimeError(f"The embedding model {model_id} did not deploy in {seconds} seconds")


def ensure_model(c: OpenSearch) -> str:
    """The id of the OpenAI embedding model in OpenSearch; registers it, and its connector, the first time."""
    s, name = settings(), model_name()
    found = find_model(c, name)
    if found:
        if found.get("model_state") != "DEPLOYED":
            _call(c, "POST", f"/models/{found['model_id']}/_deploy")
        return wait_deployed(c, found["model_id"])
    if not s.openai_api_key:
        raise ValueError("OPENAI_API_KEY is empty: OpenSearch needs it to create embeddings")
    connector = _call(c, "POST", "/connectors/_create", {
        "name": name, "description": "OpenAI embeddings for filings", "version": 1, "protocol": "http",
        "parameters": {"model": s.embedding_model, "dimensions": s.embedding_dims},
        "credential": {"openAI_key": s.openai_api_key},  # OpenSearch stores it encrypted
        "client_config": {"max_retry_times": 5, "retry_backoff_policy": "exponential_full_jitter"},
        "actions": [{
            "action_type": "predict", "method": "POST", "url": s.embeddings_url,
            "headers": {"Authorization": "Bearer ${credential.openAI_key}"},
            "request_body": '{ "input": ${parameters.input}, "model": "${parameters.model}", '
                            '"dimensions": ${parameters.dimensions} }',
            "pre_process_function": "connector.pre_process.openai.embedding",
            "post_process_function": "connector.post_process.openai.embedding"}]})["connector_id"]
    model_id = _call(c, "POST", "/models/_register", {
        "name": name, "function_name": "remote", "description": "OpenAI embeddings for filings",
        "connector_id": connector,
        "model_config": {"model_type": "TEXT_EMBEDDING", "embedding_dimension": s.embedding_dims,
                         "framework_type": "SENTENCE_TRANSFORMERS",
                         "additional_config": {"space_type": "cosinesimil"}}}, deploy="true")["model_id"]
    return wait_deployed(c, model_id)


def remove_model(c: OpenSearch, name: str) -> None:
    """Delete the model and, if it has one, its connector. An index that uses the model stops working."""
    found = find_model(c, name)
    if not found:
        return
    _call(c, "POST", f"/models/{found['model_id']}/_undeploy")
    _call(c, "DELETE", f"/models/{found['model_id']}")
    if found.get("connector_id"):
        _call(c, "DELETE", f"/connectors/{found['connector_id']}")


def update_key(c: OpenSearch) -> str:
    """Give OpenSearch the current OPENAI_API_KEY. The model keeps its id, so the index stays valid."""
    found = find_model(c, model_name())
    if not found:
        return ensure_model(c)
    _call(c, "POST", f"/models/{found['model_id']}/_undeploy")
    _call(c, "PUT", f"/connectors/{found['connector_id']}", {"credential": {"openAI_key": settings().openai_api_key}})
    _call(c, "POST", f"/models/{found['model_id']}/_deploy")
    return wait_deployed(c, found["model_id"])
