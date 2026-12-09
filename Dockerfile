FROM python:3.10-slim

# libgomp1 is required by LightGBM on Linux
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"
ENV DB_BACKEND=duckdb
ENV HF_HOME=/tmp/hf_cache

WORKDIR /app

COPY --chown=user requirements.cloud.txt .
RUN pip install --no-cache-dir --user -r requirements.cloud.txt

# Pre-cache embedding model during build so first user query is instant
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

COPY --chown=user app ./app
COPY --chown=user src ./src
COPY --chown=user models ./models
COPY --chown=user evals/eval_results.json ./evals/eval_results.json
COPY --chown=user data/cloud ./data/cloud
COPY --chown=user data/processed/rag ./data/processed/rag

EXPOSE 7860
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "7860"]