FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    KBO_DB_PATH=/app/outputs/kbo_cv.db \
    KBO_STORAGE_DIR=/app/outputs/web_storage \
    KBO_TEMPLATES_DIR=/app/templates \
    KBO_SAMPLES_DIR=/app/samples

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /usr/sbin/nologin appuser

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY configs/ ./configs/
COPY templates/ ./templates/

RUN pip install --no-cache-dir ".[app]" \
    && mkdir -p /app/outputs/web_storage /app/samples \
    && chown -R appuser:appuser /app/outputs

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "kbo_cv.app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
