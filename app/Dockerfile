FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY analyst ./analyst
RUN pip install --no-cache-dir .
ENTRYPOINT []
CMD ["uvicorn", "analyst.server:app", "--host", "0.0.0.0", "--port", "8040"]
