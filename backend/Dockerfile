# syntax=docker/dockerfile:1.7
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080 \
    COSMOSIGHT_ORT_THREADS=2 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    COSMOSIGHT_DUCKDB_MEM_MB=128 \
    COSMOSIGHT_RSS_LIMIT_MB=512 \
    COSMOSIGHT_ARTIFACTS_DIR=/app/data_artifacts \
    COSMOSIGHT_VERIFY_MANIFEST=false \
    HF_HOME=/tmp/hf_cache

RUN useradd -m -u 1000 user
WORKDIR /app

# Inverted cache order: install pure-CPU serving deps before copying code/artifacts
COPY requirements-local.txt /app/requirements-local.txt
RUN pip install --no-cache-dir -r /app/requirements-local.txt

COPY scripts/hydrate_artifacts.py /app/scripts/hydrate_artifacts.py
COPY data_artifacts/ /app/data_artifacts/

# ARTIFACT_SOURCE:
#   local -> verify local artifacts copied into image (default for Cloud Build from laptop)
#   gcs   -> hydrate missing binary artifacts from Google Cloud Storage (Git CI builds)
#   hf    -> hydrate missing binary artifacts from Hugging Face Dataset Hub
#   empty -> skip verification (for local bind-mount smoke tests)
ARG ARTIFACT_SOURCE="local"
ARG COSMOSIGHT_GCS_BUCKET=""
ARG COSMOSIGHT_GCS_PREFIX="cosmosight-artifacts/v1.0.0"
ARG COSMOSIGHT_HF_DATASET_REPO=""
ARG COSMOSIGHT_ARTIFACT_REV="v1.0.0"

RUN set -eu; \
    case "$ARTIFACT_SOURCE" in \
      local) \
        python /app/scripts/hydrate_artifacts.py --target-dir /app/data_artifacts --verify-only ;; \
      gcs) \
        test -n "$COSMOSIGHT_GCS_BUCKET" && \
        python /app/scripts/hydrate_artifacts.py --target-dir /app/data_artifacts \
          --gcs-bucket "$COSMOSIGHT_GCS_BUCKET" --gcs-prefix "$COSMOSIGHT_GCS_PREFIX" ;; \
      hf) \
        test -n "$COSMOSIGHT_HF_DATASET_REPO" && \
        python /app/scripts/hydrate_artifacts.py --target-dir /app/data_artifacts \
          --repo-id "$COSMOSIGHT_HF_DATASET_REPO" --revision "$COSMOSIGHT_ARTIFACT_REV" ;; \
      empty) \
        echo "Skipping build-time artifact verification (ARTIFACT_SOURCE=empty)." ;; \
      *) \
        echo "Unsupported ARTIFACT_SOURCE=$ARTIFACT_SOURCE" >&2; exit 1 ;; \
    esac

COPY backend/ /app/backend/
RUN chown -R user:user /app
USER user

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import os, urllib.request; p = os.environ.get('PORT', '8080'); r = urllib.request.urlopen(f'http://127.0.0.1:{p}/health?strict=true', timeout=3); assert r.status == 200"

CMD ["sh", "-c", "exec uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1 --timeout-keep-alive 30"]
