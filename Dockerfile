# Stage 1: build the static frontend.
FROM node:20-alpine AS web
WORKDIR /app/web
COPY web/package*.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# Stage 2: single API + UI container on port 8000.
FROM python:3.11-slim AS api
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY data/ ./data/
COPY --from=web /app/web/dist ./web/dist

# Bake the MiniLM embedding model into the image (no network at boot).
# Settings requires GROQ_API_KEY at import time; use a build-only placeholder.
ARG BUILD_GROQ_API_KEY=build-placeholder
RUN GROQ_API_KEY=${BUILD_GROQ_API_KEY} python -m src.ingest.warm_cache

EXPOSE 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
