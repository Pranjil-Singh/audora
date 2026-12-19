FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AUDORA_MODELS_DIR=/app/models \
    AUDORA_PROJECTS_DIR=/app/projects \
    AUDORA_AUDIO_CACHE_DIR=/app/cache/audio \
    AUDORA_SFX_CACHE_DIR=/app/cache/sfx

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    espeak-ng \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ARCHITECTURE.md ./
COPY src/ ./src/
COPY data/samples/ ./data/samples/

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir .

RUN mkdir -p /app/models /app/projects /app/cache/audio /app/cache/sfx

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health', timeout=3)"

CMD ["uvicorn", "audora.web.app:app", "--host", "0.0.0.0", "--port", "8000"]
