# One image for every DriveSense service; docker-compose / Helm pick the command.
#   docker build -f infra/Dockerfile -t drivesense:latest .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VLM_ENABLED=0 \
    OTEL_INSTRUMENTATION_A2A_SDK_ENABLED=false \
    FASTEMBED_CACHE_PATH=/opt/fastembed

WORKDIR /app
COPY requirements.txt requirements-memory.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-memory.txt

# bake the embedding model into the image so a container doesn't download ~220 MB on start
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')"

COPY . .
RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8080 8101 8102 8103
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8080"]
