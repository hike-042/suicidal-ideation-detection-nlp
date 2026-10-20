# Inference server: local rules engine, CPU only, no cloud AI calls.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    WEB_CONCURRENCY=1

WORKDIR /srv
RUN useradd --create-home --uid 10001 app

COPY requirements-runtime.txt .
RUN pip install -r requirements-runtime.txt

# Only what the server imports. Datasets, outputs, tests and training code stay out.
COPY app ./app
COPY src/data/generation_lexicon.py ./src/data/generation_lexicon.py

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=2).status == 200 else 1)"

# Single worker by design (app/main.py refuses WEB_CONCURRENCY > 1). One worker
# handles about 1,400 posts/s with the rules engine; scale by adding containers
# only after moving rate limits and feedback to shared storage.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--timeout-keep-alive", "5"]
