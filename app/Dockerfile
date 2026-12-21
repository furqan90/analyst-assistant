FROM python:3.12-slim
WORKDIR /app
# Dependencies first, in their own layer: code changes then rebuild in seconds instead of re-downloading
# every package (pyproject.toml is all this layer depends on).
COPY pyproject.toml ./
RUN mkdir analyst && touch analyst/__init__.py \
    && pip install --no-cache-dir . \
    && pip uninstall -y analyst-assistant
COPY analyst ./analyst
RUN pip install --no-cache-dir --no-deps .
ENTRYPOINT []
CMD ["uvicorn", "analyst.server:app", "--host", "0.0.0.0", "--port", "8040"]
