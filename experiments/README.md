# Experiments

- `compare_embeddings.py`: OpenAI against a Hugging Face model that runs inside OpenSearch, on one 10-K.

The scripts that led to the D2 design (`compare_native.py`, `highlight_native.py`, `mixed_native.py`,
`chunk_native.py`) were written for the pipeline before D2 and don't run with the current code. They are in the git
history at commit `0537774`.
