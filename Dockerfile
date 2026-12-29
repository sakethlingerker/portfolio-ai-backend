# Multi-stage production Dockerfile for NEXUS Portfolio RAG API
# Evidence for Python 3.12: local venv and verified wheels (fastapi==0.168.1,
# fastembed==0.10.0, onnxruntime==1.32.0, numpy==2.5.5) target Python 3.12.

FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy only modules, knowledge, data artifacts, and index verifier needed for build-time baking
COPY main.py conversation.py retrieval.py prompts.py verifier.py ./
COPY knowledge/ ./knowledge/
COPY data/ ./data/
COPY scripts/build_index.py ./scripts/build_index.py

# Bake BAAI/bge-small-en-v1.5 ONNX cache under retrieval.MODELS_DIR (/app/models).
# Note: fastembed 0.10.0 does not expose a HuggingFace revision pin on TextEmbedding;
# if upstream Qdrant/bge-small-en-v1.5-onnx-Q changes after the snapshot recorded in
# data/index_manifest.json, index vectors should be rebuilt alongside the image.
RUN python -c "from fastembed import TextEmbedding; from retrieval import EMBEDDING_MODEL_NAME, MODELS_DIR; MODELS_DIR.mkdir(parents=True, exist_ok=True); TextEmbedding(model_name=EMBEDDING_MODEL_NAME, cache_dir=str(MODELS_DIR)); TextEmbedding(model_name=EMBEDDING_MODEL_NAME, cache_dir=str(MODELS_DIR), local_files_only=True)" \
    && python scripts/build_index.py --check --require-model-cache


FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PORT=8000 \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

RUN groupadd --system appuser && useradd --system --gid appuser --create-home appuser

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder --chown=appuser:appuser /app/models /app/models
COPY --chown=appuser:appuser main.py conversation.py retrieval.py prompts.py verifier.py ./
COPY --chown=appuser:appuser knowledge/ ./knowledge/
COPY --chown=appuser:appuser data/ ./data/

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; port = os.getenv('PORT', '8000'); resp = urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3); assert resp.status == 200"]

# Single worker (--workers 1) is required while SessionManager stores sessions in process memory.
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port \"${PORT:-8000}\" --workers 1 --no-proxy-headers"]
