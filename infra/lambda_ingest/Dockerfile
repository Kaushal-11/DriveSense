# Lambda container image for the S3 ingest function. Build from the repo root:
#   docker build -f infra/lambda_ingest/Dockerfile -t drivesense-ingest .
FROM public.ecr.aws/lambda/python:3.12

ENV FASTEMBED_CACHE_PATH=/opt/fastembed

RUN pip install --no-cache-dir "numpy>=1.26" "psycopg[binary]>=3.2" "pgvector>=0.3" "fastembed>=0.4"

# the model goes into the image: a Lambda can't write outside /tmp and shouldn't download on cold start.
# Lambda runs the code as a non-root user, so the files must be readable by everyone (same layer, or
# chmod would copy the whole model into a second layer)
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')" \
    && chmod -R a+rX /opt/fastembed
ENV HF_HUB_OFFLINE=1

COPY memory/ ${LAMBDA_TASK_ROOT}/memory/
COPY infra/lambda_ingest/handler.py ${LAMBDA_TASK_ROOT}/

CMD ["handler.handler"]
